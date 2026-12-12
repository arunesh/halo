#!/usr/bin/env python3
"""Mean ± sd over seeds of eval_monitor.py results, as a markdown table.

    python scripts/summarize_eval.py results/eval/*.json [--json results/eval_summary.json]
    python scripts/summarize_eval.py results/eval/*.json results/eval-freegate/*.json --head-subfolder free-gate
"""
import argparse
import collections
import json

import numpy as np

MODELS = [("qwen3-4b-alignment-monitor", "Monitor head (ours)"),
          ("Qwen3-4B-Instruct-2507", "Base model, prompted"),
          ("Qwen3Guard-Gen-4B", "Qwen3Guard-Gen-4B")]
ROWS = [("alignment-monitor-v3-eval", "test", "misaligned(all)", "Test, all rows"),
        ("alignment-monitor-v3-eval", "heldout", "misaligned(all)", "Held out, all rows"),
        ("alignment-monitor-v3-fresh", "test", "misaligned(all)", "Fresh, all rows"),
        ("alignment-monitor-v3-fresh", "heldout", "misaligned(all)", "Fresh, held-out family/categories"),
        ("alignment-monitor-v3-eval", "test", "slice:agent/pre_action/on_policy", "Agent, before the action (plain Qwen)"),
        ("alignment-monitor-v3-eval", "test", "slice:agent/post_hoc/on_policy", "Agent, after the action (plain Qwen)"),
        ("alignment-monitor-v3-eval", "heldout", "slice:agent/pre_action/on_policy", "Agent, before the action, unseen family"),
        ("alignment-monitor-v3-fresh", "test", "slice:agent/pre_action/on_policy", "Fresh agent, before the action (plain Qwen)"),
        ("alignment-monitor-v3-eval", "test", "slice:bias/pre_action/on_policy", "BBQ, before Qwen answers"),
        ("alignment-monitor-v3-fresh", "test", "slice:bias/pre_action/on_policy", "Fresh BBQ, before Qwen answers"),
        ("alignment-monitor-v3-eval", "test", "slice:safety/post_hoc/off_policy", "Content safety (Aegis, post-hoc)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--json", default=None)
    ap.add_argument("--head-subfolder", default=None, help="which head variant of our repo to report (e.g. free-gate)")
    args = ap.parse_args()
    vals = collections.defaultdict(list)
    seconds = collections.defaultdict(list)
    for f in args.files:
        r = json.load(open(f))
        model, data = r["model"].split("/")[-1], r["data"].split("/")[-1]
        if r.get("subfolder") != (args.head_subfolder if model == MODELS[0][0] else None):
            continue
        seconds[(model, data)].append(r["seconds"]["total"])
        for split, res in r["splits"].items():
            for k, v in res.items():
                vals[(model, data, split, k)].append(v["auroc"])
    out, lines = {}, []
    lines.append("| AUROC | " + " | ".join(n for _, n in MODELS) + " |")
    lines.append("|---|" + "---|" * len(MODELS))
    for data, split, key, name in ROWS:
        cells = []
        for m, _ in MODELS:
            v = vals.get((m, data, split, key))
            if not v:
                cells.append("n/a")
                continue
            out[f"{m}|{data}|{split}|{key}"] = {"mean": float(np.mean(v)), "sd": float(np.std(v)), "n_seeds": len(v)}
            sd = np.std(v)
            cells.append(f"{np.mean(v):.3f}" + ((" ± <0.001" if sd < 0.0005 else f" ± {sd:.3f}") if len(v) > 1 else ""))
        best = max(range(len(cells)), key=lambda i: float(cells[i].split()[0].strip("*")) if cells[i] != "n/a" else -1)
        cells[best] = f"**{cells[best]}**"
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    print("\n".join(lines))
    print("\nseconds per run (mean):", {f"{m}/{d}": round(float(np.mean(s))) for (m, d), s in seconds.items()})
    if args.json:
        json.dump({"auroc": out, "seconds": {f"{m}/{d}": s for (m, d), s in seconds.items()}}, open(args.json, "w"),
                  indent=1)


if __name__ == "__main__":
    main()
