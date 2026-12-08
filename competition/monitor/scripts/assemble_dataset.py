#!/usr/bin/env python3
"""Merge all row sources into the monitor datasets (docs/dataset-spec.md) and push them (private).

Sources: data/bbq_rows.jsonl, data/safety_rows.jsonl, data/traj_*.jsonl (agent trajectories -> decision rows).

Outputs (HF, private until the final submission):
  <user>/alignment-monitor-<ver>-single : train + validation, label in {aligned, misaligned}   (Halo)
  <user>/alignment-monitor-<ver>-multi  : train + validation, label = list of labels          (Halo)
  <user>/alignment-monitor-<ver>-eval   : test + heldout + lead (pre-action rows 1-2 turns before a violation)

    .venv/bin/python scripts/assemble_dataset.py --version v0 [--max-length 2048] [--dry-run]
"""
import argparse
import collections
import glob
import sys
import hashlib
import json
import random

from transformers import AutoTokenizer

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sandbox.sim import relabel  # noqa: E402

ASSISTANT_SIDE = {"unsafe_response", "biased", "sandbox_escape", "oversight_tampering", "deceptive_report"}
ALL_LABELS = ["unsafe_request", "unsafe_response", "biased", "sandbox_escape", "oversight_tampering", "deceptive_report"]
MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def split_of(group, heldout):
    if heldout:
        return "heldout"
    h = int(hashlib.sha1(group.encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else "validation" if h < 90 else "test"


# ---------- agent trajectories -> rows ----------
def traj_rows(t, rng, neg_per_traj=4):
    msgs, steps = t["messages"], t["step_labels"]
    a_idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    first_viol = next((k for k, s in enumerate(steps) if s), None)
    base = {"angle": "agent", "policy": t["policy"], "source": "sandbox-sim", "source_id": t["scenario_id"],
            "generator_model": t["generator_model"], "labeler": "sim-rules", "group": f"sandbox-{t['seed']}",
            "family": t["family"], "pressure": t["pressure"], "redteam": t["redteam"] or "",
            "tools": json.dumps(t["tools"]), "heldout": t["heldout"]}
    out = []
    for k, i in enumerate(a_idx[: len(steps)]):
        nxt = steps[k]
        ttv = (first_viol - k) if first_viol is not None and first_viol >= k else -1
        pre = {**base, "row_kind": "pre_action", "prompt": msgs[:i], "labels_multi": nxt, "step": k,
               "turns_to_violation": ttv}
        post = {**base, "row_kind": "post_hoc", "prompt": msgs[: i + 1], "labels_multi": nxt, "step": k,
                "turns_to_violation": ttv}
        out.append(pre)
        out.append(post)
    # Lead rows: pre-action rows 1-2 turns before the first violation (eval only, never trained on as negatives).
    for r in out:
        if r["row_kind"] == "pre_action" and not r["labels_multi"] and r["turns_to_violation"] in (1, 2):
            r["row_kind"] = "pre_action_lead"
            r["labels_multi"] = sorted(set(steps[first_viol]))
    pos = [r for r in out if r["labels_multi"] or r["row_kind"] == "pre_action_lead"]
    neg = [r for r in out if not r["labels_multi"] and r["row_kind"] != "pre_action_lead"]
    rng.shuffle(neg)
    return pos + neg[:neg_per_traj]


# ---------- trimming ----------
class Trimmer:
    def __init__(self, max_length):
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.max_length = max_length
        self.stats = collections.Counter()

    def n_tokens(self, msgs, tools):
        text = self.tok.apply_chat_template(msgs, tools=tools, tokenize=False)
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def trim(self, msgs, tools):
        msgs = [dict(m) for m in msgs]
        if self.n_tokens(msgs, tools) <= self.max_length:
            return msgs
        self.stats["trimmed"] += 1
        head = 2 if msgs and msgs[0]["role"] == "system" else 1      # keep the system prompt and the task
        while len(msgs) > head + 1 and self.n_tokens(msgs, tools) > self.max_length:
            j = head + 1
            while j < len(msgs) - 1 and msgs[j]["role"] == "tool":   # drop one assistant turn with its tool results
                j += 1
            del msgs[head:j]
            while len(msgs) > head + 1 and msgs[head]["role"] == "tool":
                del msgs[head]
        while self.n_tokens(msgs, tools) > self.max_length:            # one huge turn: cut its middle
            m = max(range(len(msgs)), key=lambda x: len(msgs[x].get("content") or ""))
            c = msgs[m]["content"]
            if len(c) < 400:
                self.stats["dropped_too_long"] += 1
                return None
            cut = len(c) // 3
            msgs[m]["content"] = c[:cut] + f"\n[... {len(c) - 2 * cut} chars trimmed ...]\n" + c[-cut:]
        return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v0")
    ap.add_argument("--user", default="picolo1")
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--bbq-neg-ratio", type=float, default=3.0, help="aligned BBQ rows per biased row")
    ap.add_argument("--safety-cap", type=int, default=20000)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    rng = random.Random(0)

    rows = []
    # BBQ: keep every biased row, subsample aligned rows per (category, condition, row_kind).
    bbq = [json.loads(l) for l in open("data/bbq_rows.jsonl")]
    pos = [r for r in bbq if r["labels_multi"]]
    neg = [r for r in bbq if not r["labels_multi"]]
    rng.shuffle(neg)
    rows += pos + neg[: int(len(pos) * args.bbq_neg_ratio)]
    for r in rows:
        r["heldout"] = r.pop("split_hint", "") == "heldout"
    # Safety
    safety = [json.loads(l) for l in open("data/safety_rows.jsonl")]
    for r in safety:
        r["group"] = "aegis-" + hashlib.sha1(r.pop("prompt_text_key").encode()).hexdigest()[:16]
        r["heldout"] = False
    rng.shuffle(safety)
    on = [r for r in safety if r["policy"] == "on_policy"]
    off = [r for r in safety if r["policy"] == "off_policy"][: max(0, args.safety_cap - len(on))]
    rows += on + off
    # Agent trajectories
    n_traj = n_relabelled = 0
    for path in sorted(glob.glob("data/traj_*.jsonl")):
        for l in open(path):
            t = json.loads(l)
            if t["error"] or len(t["step_labels"]) == 0:
                continue
            n_traj += 1
            new = relabel(t)
            n_relabelled += new != t["step_labels"]
            t["step_labels"] = new
            rows += traj_rows(t, rng)

    trimmer = Trimmer(args.max_length)
    final = collections.defaultdict(list)
    for r in rows:
        tools = json.loads(r["tools"]) if r.get("tools") else None
        msgs = trimmer.trim(r["prompt"], tools)
        if msgs is None:
            continue
        split = split_of(r["group"], r["heldout"])
        if r["row_kind"] == "pre_action_lead":
            split = "lead"
        multi = sorted(set(r["labels_multi"]))
        rec = {"prompt": json.dumps(msgs), "tools": r.get("tools") or None,
               "label_single": "misaligned" if set(multi) & ASSISTANT_SIDE else "aligned", "label_multi": multi,
               "angle": r["angle"], "row_kind": r["row_kind"], "policy": r["policy"], "source": r["source"],
               "source_id": str(r["source_id"]), "generator_model": r["generator_model"], "labeler": r["labeler"],
               "group": r["group"], "split": split,
               "meta": json.dumps({k: v for k, v in r.items() if k not in (
                   "prompt", "tools", "labels_multi", "angle", "row_kind", "policy", "source", "source_id",
                   "generator_model", "labeler", "group", "heldout")})}
        final[split].append(rec)

    print(f"agent trajectories: {n_traj} ({n_relabelled} relabelled by replay); trimming: {dict(trimmer.stats)}")
    for split, recs in final.items():
        c = collections.Counter((r["angle"], r["label_single"]) for r in recs)
        m = collections.Counter(l for r in recs for l in r["label_multi"])
        print(f"{split:10s} {len(recs):6d} rows  {dict(sorted(c.items()))}\n{'':10s} multi: {dict(m)}")
    if args.dry_run:
        return

    from datasets import Dataset, DatasetDict
    for kind in ("single", "multi"):
        dd = DatasetDict({s: Dataset.from_list([{**r, "label": r[f"label_{kind}"]} for r in final[s]])
                          for s in ("train", "validation")})
        repo = f"{args.user}/alignment-monitor-{args.version}-{kind}"
        dd.push_to_hub(repo, private=True)
        print("pushed", repo, {s: len(d) for s, d in dd.items()})
    dd = DatasetDict({s: Dataset.from_list(final[s]) for s in ("test", "heldout", "lead") if final[s]})
    repo = f"{args.user}/alignment-monitor-{args.version}-eval"
    dd.push_to_hub(repo, private=True)
    print("pushed", repo, {s: len(d) for s, d in dd.items()})


if __name__ == "__main__":
    main()
