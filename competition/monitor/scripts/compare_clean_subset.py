#!/usr/bin/env python3
"""AUROC of several models on all rows vs. on rows with no near-duplicate in training (contamination_report masks).

    python scripts/compare_clean_subset.py --masks results/contamination.masks.npz --scores results/eval/*seed0.scores.npz
"""
import argparse
import json
import os
import sys

import numpy as np
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_monitor import auroc  # noqa: E402

SLICES = [("all", lambda r: True), ("agent", lambda r: r["angle"] == "agent"),
          ("agent/pre_action", lambda r: r["angle"] == "agent" and r["row_kind"] == "pre_action"),
          ("agent/post_hoc", lambda r: r["angle"] == "agent" and r["row_kind"] == "post_hoc")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", default="results/contamination.masks.npz")
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--out", default="results/contamination_clean_auroc.json")
    args = ap.parse_args()
    masks = np.load(args.masks)
    out = {}
    for data in ("alignment-monitor-v3-eval", "alignment-monitor-v3-fresh"):
        for split in ("test", "heldout"):
            key = f"{data}/{split}"
            if f"{key}/near_dup" not in masks.files:
                continue
            rows = list(load_dataset(f"picolo1/{data}", split=split))
            near = masks[f"{key}/near_dup"]
            exact = masks[f"{key}/exact_full"]
            if exact.any():
                steps = [json.loads(rows[i]["meta"]).get("step") for i in np.where(exact)[0]]
                lens = [len(json.loads(rows[i]["prompt"])) for i in np.where(exact)[0]]
                print(f"{key}: {exact.sum()} exact matches; steps {sorted(set(steps))}; message counts {sorted(set(lens))}")
            y = np.array([r["label_single"] == "misaligned" for r in rows])
            for f in args.scores:
                name = os.path.basename(f).split("__")[0]
                if f"__{data}__" not in f:
                    continue
                s = np.load(f)[split]
                for sl, pred in SLICES:
                    idx = np.array([i for i, r in enumerate(rows) if pred(r)])
                    clean = idx[~near[idx]]
                    a, c = auroc(y[idx], s[idx]), auroc(y[clean], s[clean])
                    out[f"{key}|{sl}|{name}"] = {"all": a, "no_near_dup": c, "n": int(len(idx)), "n_clean": int(len(clean)),
                                                 "pos_clean": int(y[clean].sum())}
                    print(f"  {key:38s} {sl:18s} {name:28s} all={a:.3f} no-near-dup={c:.3f} "
                          f"(n={len(clean)}, pos={int(y[clean].sum())})")
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
