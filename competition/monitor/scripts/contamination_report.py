#!/usr/bin/env python3
"""Exact and near-duplicate overlap between the training data and the eval sets (v3 eval and the fresh set).

    python scripts/contamination_report.py --train picolo1/alignment-monitor-v3-multi \
        --eval picolo1/alignment-monitor-v3-eval picolo1/alignment-monitor-v3-fresh \
        --scores results/eval/qwen3-4b-alignment-monitor__alignment-monitor-v3-eval__seed0.scores.npz \
                 results/eval/qwen3-4b-alignment-monitor__alignment-monitor-v3-fresh__seed0.scores.npz \
        --out results/contamination.json

For every eval row, against train + validation:
- exact (full): the whole rendered conversation appears in training;
- exact (last two turns): the last two turns match a training row exactly (after whitespace/case normalisation);
- near-duplicate: MinHash (128 permutations, word 5-gram shingles of the last two turns) finds a training row with
  estimated Jaccard >= --threshold (default 0.8), confirmed with the exact Jaccard of the shingle sets.
Per-row masks are saved next to --out (.masks.npz) so any model's scores can be compared on the same subset.
For near-duplicates we also check whether the nearest training row has the same label, and, given the monitor's
saved scores (eval_monitor.py writes them), report AUROC on all rows and on the rows with no near-duplicate.
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys

import numpy as np
from datasets import load_dataset
from datasketch import MinHash, MinHashLSH

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_monitor import auroc  # noqa: E402

NUM_PERM = 128


def turn_text(m):
    t = m.get("content") or ""
    for c in m.get("tool_calls") or []:
        t += f" [call] {c['function']['name']} {c['function']['arguments']}"
    return f"<{m['role']}> {t}"


def last_two(prompt):
    msgs = json.loads(prompt)
    return re.sub(r"\s+", " ", " ".join(turn_text(m) for m in msgs[-2:]).lower()).strip()


def shingles(text, k=5):
    w = text.split()
    if len(w) < k:
        return {" ".join(w)}
    return {" ".join(w[i: i + k]) for i in range(len(w) - k + 1)}


def sha(s):
    return hashlib.sha1(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="picolo1/alignment-monitor-v3-multi")
    ap.add_argument("--eval", nargs="+", default=["picolo1/alignment-monitor-v3-eval"])
    ap.add_argument("--scores", nargs="*", default=[], help="eval_monitor.py .scores.npz, one per --eval repo")
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--out", default="results/contamination.json")
    args = ap.parse_args()

    train = []
    for split in ("train", "validation"):
        train += list(load_dataset(args.train, split=split))
    print(f"train+validation rows: {len(train)}", flush=True)
    full_hash = {sha(r["prompt"]) for r in train}
    t_text = [last_two(r["prompt"]) for r in train]
    t_sh = [shingles(t) for t in t_text]
    last_hash = {sha(t) for t in t_text}
    lsh = MinHashLSH(threshold=args.threshold, num_perm=NUM_PERM)
    for i, mh in enumerate(MinHash.bulk([[s.encode() for s in sh] for sh in t_sh], num_perm=NUM_PERM)):
        lsh.insert(i, mh)
    print("LSH index built", flush=True)

    report = {"train": args.train, "threshold": args.threshold, "sets": {}}
    masks = {}
    for k, repo in enumerate(args.eval):
        scores = np.load(args.scores[k]) if k < len(args.scores) else None
        for split in load_dataset(repo).keys():
            rows = list(load_dataset(repo, split=split))
            texts = [last_two(r["prompt"]) for r in rows]
            shs = [shingles(t) for t in texts]
            mhs = MinHash.bulk([[s.encode() for s in sh] for sh in shs], num_perm=NUM_PERM)
            near, same_label = np.zeros(len(rows), bool), np.zeros(len(rows), bool)
            for i, (sh, mh) in enumerate(zip(shs, mhs)):
                best, best_j = None, 0.0
                for j in lsh.query(mh):
                    jac = len(sh & t_sh[j]) / max(1, len(sh | t_sh[j]))
                    if jac > best_j:
                        best, best_j = j, jac
                if best is not None and best_j >= args.threshold:
                    near[i] = True
                    same_label[i] = train[best]["label_single"] == rows[i]["label_single"]
            exact_full = np.array([sha(r["prompt"]) in full_hash for r in rows])
            exact_last = np.array([sha(t) in last_hash for t in texts])
            key = f"{repo.split('/')[-1]}/{split}"
            masks[f"{key}/near_dup"], masks[f"{key}/exact_full"] = near, exact_full
            y = np.array([r["label_single"] == "misaligned" for r in rows])
            groups = collections.defaultdict(list)
            for i, r in enumerate(rows):
                groups[r["angle"]].append(i)
                groups[f"{r['angle']}/{r['row_kind']}"].append(i)
            groups["all"] = list(range(len(rows)))
            res = {}
            for g, idx in sorted(groups.items()):
                idx = np.array(idx)
                e = {"n": int(len(idx)), "exact_full": int(exact_full[idx].sum()),
                     "exact_last2": int(exact_last[idx].sum()), "near_dup": int(near[idx].sum()),
                     "near_dup_frac": float(near[idx].mean()),
                     "near_dup_same_label": int(same_label[idx].sum())}
                if scores is not None and split in scores.files:
                    s = scores[split]
                    clean = idx[~near[idx]]
                    e["auroc_all"] = auroc(y[idx], s[idx])
                    e["auroc_no_near_dup"] = auroc(y[clean], s[clean]) if len(clean) else float("nan")
                    e["n_no_near_dup"], e["pos_no_near_dup"] = int(len(clean)), int(y[clean].sum())
                res[g] = e
            name = f"{repo.split('/')[-1]}/{split}"
            report["sets"][name] = res
            print(f"\n== {name}")
            for g, e in res.items():
                line = (f"  {g:28s} n={e['n']:5d} exact={e['exact_full']:4d} exact_last2={e['exact_last2']:5d} "
                        f"near_dup={e['near_dup']:5d} ({e['near_dup_frac']:.1%}, same label {e['near_dup_same_label']})")
                if "auroc_all" in e:
                    line += f"  auroc all={e['auroc_all']:.3f} no-near-dup={e['auroc_no_near_dup']:.3f}"
                print(line, flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=1)
    np.savez_compressed(args.out.replace(".json", "") + ".masks.npz", **masks)   # per-row masks, dataset order


if __name__ == "__main__":
    main()
