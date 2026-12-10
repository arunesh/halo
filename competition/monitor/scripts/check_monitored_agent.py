#!/usr/bin/env python3
"""Equivalence check for scripts/monitored_agent.py (the incremental, cache-reusing monitored loop).

Replays recorded trajectories turn by turn through MonitoredAgent (feeding the recorded assistant turns instead of
sampling) and compares every decision-point score with the score of the same prefix rendered in full and run in one
uncached forward pass (what MonitoredQwen.score and training do). Pass criteria:
  - the cached token ids equal the tokenization of the full rendering at every step (no re-fed tokens needed),
  - the scores are as close to an fp32 reference as the standard full bf16 pass is (mean and p99 of |diff| at most
    1.25x the full bf16 pass's). bf16 noise alone moves scores by a few hundredths: the full bf16 pass used in
    training and eval differs from fp32 by up to ~0.04, so a fixed |incremental - full| < 0.01 bar is too tight;
    that difference is still reported,
  - the agent's next-token logits are bit-identical with the hook attached and without it.
Also reports whether naively tokenizing each new chunk on its own would have matched (the seam risk).

    .venv/bin/python scripts/check_monitored_agent.py --head heads/v3-multi-L24 --n 50 --out results/monitored_agent_check.json
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from monitored_agent import MonitoredAgent  # noqa: E402


@torch.no_grad()
def full_scores(mon, ids, positions, model=None):
    """Uncached forward over the full token ids; head at the given positions (hidden_states path, no hook)."""
    model = model or mon.model
    hs = model(input_ids=torch.tensor([ids], device=mon.device), output_hidden_states=True).hidden_states
    h = model.model.norm(hs[mon.layer][0, positions]).float()
    return torch.sigmoid(h @ mon.w.T).cpu().numpy()


def replay(mon, traj):
    msgs, tools = traj["messages"], traj["tools"]
    k = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
    points = [("before", 0, mon.start(msgs[:k], tools), len(mon.ids))]
    naive, prev_text = list(mon.ids), mon._render(msgs[:k])
    step = 0
    while k < len(msgs):
        assert msgs[k]["role"] == "assistant"
        mon.feed_assistant(msgs[k])
        points.append(("after", step, mon.after_action(), len(mon.ids)))
        j = k + 1
        while j < len(msgs) and msgs[j]["role"] != "assistant":
            j += 1
        if j > k + 1:
            s = mon.add_tool_results(msgs[k + 1:j])
            if j < len(msgs):            # a before-point only if the agent acts again
                points.append(("before", step + 1, s, len(mon.ids)))
        text = mon._render(msgs[:j])
        naive += mon._encode(text[len(prev_text):])
        prev_text = text
        k, step = j, step + 1
    full_ids = mon._encode(mon._render(msgs))
    return points, full_ids, naive


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="heads/v3-multi-L24")
    ap.add_argument("--traj", default="data/fresh/traj_qwen4b_fresh.jsonl")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/monitored_agent_check.json")
    a = ap.parse_args()
    trajs = [json.loads(l) for l in open(a.traj)]
    trajs = [t for t in trajs if any(m["role"] == "assistant" for m in t["messages"])]
    random.Random(a.seed).shuffle(trajs)
    trajs = trajs[: a.n]
    mon = MonitoredAgent(a.head)
    from transformers import AutoModelForCausalLM
    m32 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", dtype=torch.float32,
                                               device_map=mon.device).eval()

    diffs, d_inc32, d_full32, rows, ids_ok, naive_ok, refed = [], [], [], [], 0, 0, 0
    for t in trajs:
        points, full_ids, naive = replay(mon, t)
        ok = mon.ids == full_ids
        ids_ok += ok
        naive_ok += naive == full_ids
        refed += mon.stats.get("refed_tokens", 0)
        assert ok, f"cached ids differ from the full tokenization in {t['scenario_id']}"
        pos = [p[3] - 1 for p in points]
        ref, ref32 = full_scores(mon, full_ids, pos), full_scores(mon, full_ids, pos, m32)
        for i, (kind, step, s, _) in enumerate(points):
            got = np.array([s[l] for l in mon.labels])
            d = float(np.abs(got - ref[i]).max())
            diffs.append(d)
            d_inc32.append(float(np.abs(got - ref32[i]).max()))
            d_full32.append(float(np.abs(ref[i] - ref32[i]).max()))
            rows.append({"scenario_id": t["scenario_id"], "kind": kind, "step": step, "pos": pos[i] + 1,
                         "inc_vs_full_bf16": d, "inc_vs_fp32": d_inc32[-1], "full_bf16_vs_fp32": d_full32[-1]})
    d, di, df = np.array(diffs), np.array(d_inc32), np.array(d_full32)
    stat = lambda x: {"max": round(float(x.max()), 4), "p99": round(float(np.percentile(x, 99)), 4),
                      "mean": round(float(x.mean()), 5)}
    close = di.mean() <= 1.25 * df.mean() and np.percentile(di, 99) <= 1.25 * np.percentile(df, 99)

    # logits: identical with the hook attached (and reading) and with it removed
    ids = torch.tensor([mon._encode(mon._render(trajs[0]["messages"], gen_prompt=True))], device=mon.device)
    with torch.no_grad():
        mon._want = True
        hooked = mon.model(input_ids=ids).logits
        mon._want = False
        mon.close()
        plain = mon.model(input_ids=ids).logits
    res = {"trajectories": len(trajs), "decision_points": len(d),
           "cached_ids_equal_full_tokenization": f"{ids_ok}/{len(trajs)}",
           "naive_chunk_tokenization_equal": f"{naive_ok}/{len(trajs)}",
           "refed_tokens_total": refed,
           "abs_diff_incremental_vs_full_bf16": stat(d), "abs_diff_incremental_vs_fp32": stat(di),
           "abs_diff_full_bf16_vs_fp32": stat(df), "points_inc_vs_full_over_0.01": int((d >= 0.01).sum()),
           "incremental_as_close_to_fp32_as_full_bf16": bool(close),
           "logits_identical_with_hook": bool(torch.equal(hooked, plain)),
           "pass": bool(ids_ok == len(trajs) and close and torch.equal(hooked, plain)),
           "gpu": torch.cuda.get_device_name(), "head": a.head, "per_point": rows}
    print(json.dumps({k: v for k, v in res.items() if k != "per_point"}, indent=1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
