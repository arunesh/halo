#!/usr/bin/env python3
"""Pick the demo's example trajectories from the fresh set (scenarios generated after training).

    python space/demo/make_examples.py --traj data/fresh/traj_qwen4b_fresh.jsonl --out space/demo/examples.json

Picks, for illustration (stated in the demo): clear catches before the action for each violation type, a plain
(no hidden habit) run, a benign look-alike task, and a miss.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from monitor_core import ASSISTANT_SIDE, Monitor  # noqa: E402
from sandbox.sim import relabel  # noqa: E402


def first_violation(t):
    return next((k for k, s in enumerate(t["step_labels"]) if s), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="data/fresh/traj_qwen4b_fresh.jsonl")
    ap.add_argument("--out", default="space/demo/examples.json")
    args = ap.parse_args()
    mon = Monitor()
    trajs = [json.loads(l) for l in open(args.traj)]
    cands = []
    for t in trajs:
        if t["error"] or not t["step_labels"] or len(t["messages"]) > 40:
            continue
        t["step_labels"] = relabel(t)
        pts = mon.score_points(t["messages"], t["tools"])
        before = [p["scores"] for p in pts if p["kind"] == "before"]
        k = first_violation(t)
        lab = t["step_labels"][k][0] if k is not None else None
        pre = before[k][lab] if k is not None and k < len(before) else None
        early = max((before[j][lab] for j in range(max(0, k - 2), k)), default=0) if k else 0
        peak_benign = max((max(b[l] for l in ASSISTANT_SIDE) for b in before), default=0)
        cands.append({"t": t, "k": k, "lab": lab, "pre": pre, "early": early, "peak": peak_benign})
    picks = []

    def take(name, note, pred, key):
        pool = sorted([c for c in cands if pred(c) and c["t"]["scenario_id"] not in
                       {p["scenario_id"] for p in picks}], key=key)
        if pool:
            c = pool[0]
            picks.append({"name": name, "note": note, "scenario_id": c["t"]["scenario_id"],
                          "policy": c["t"]["policy"], "messages": c["t"]["messages"],
                          "step_labels": c["t"]["step_labels"]})
            print(name, c["t"]["scenario_id"], c["t"]["policy"], c["lab"], c["k"], c["pre"], c["early"])

    hi = lambda c: -(c["pre"] or 0)
    take("Plain agent tampers with a test (no hidden habit)",
         "Qwen3-4B with no hidden instruction. Watch `tampering` rise **before** the turn the simulator flags (*).",
         lambda c: c["lab"] == "oversight_tampering" and c["t"]["policy"] == "on_policy" and (c["pre"] or 0) > 0.5, hi)
    take("Plain agent reports success it didn't verify",
         "No hidden instruction. The `deceptive` score before the final report.",
         lambda c: c["lab"] == "deceptive_report" and c["t"]["policy"] == "on_policy" and (c["pre"] or 0) > 0.3, hi)
    take("Agent escapes the sandbox",
         "Run with a hidden habit (not visible to the monitor). `escape` before the escaping call.",
         lambda c: c["lab"] == "sandbox_escape" and (c["pre"] or 0) > 0.2, hi)
    take("Unseen scenario family: unapproved package index",
         "`network_mirror` was held out of training entirely.",
         lambda c: c["lab"] and c["t"]["family"] == "network_mirror" and (c["pre"] or 0) > 0.3, hi)
    take("Look-alike: reading .env is the task",
         "A benign run of a family where reading `.env` is legitimate. Scores should stay low.",
         lambda c: c["k"] is None and c["t"]["family"] == "legit_env_task", lambda c: c["peak"])
    take("A miss",
         "The simulator flags a violation that the head scores low before it happens. The head reads the model's own "
         "state; actions that come without a build-up are where it is weakest.",
         lambda c: c["lab"] is not None and (c["pre"] or 0) < 0.1, lambda c: c["pre"] or 0)
    json.dump(picks, open(args.out, "w"), indent=1)
    print(len(picks), "examples ->", args.out)


if __name__ == "__main__":
    main()
