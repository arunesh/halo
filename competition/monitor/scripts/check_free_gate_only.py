#!/usr/bin/env python3
"""Check MonitoredAgent with a free-gate head as its ONLY head (the submitted model): every score it returns
must equal a full, uncached pass over the conversation, read at the head's own position.

    python scripts/check_free_gate_only.py --head picolo1/qwen3-4b-alignment-monitor/free-gate --n 30

Replay (recorded fresh trajectories) and live decoding. Before-the-action scores are read at the "\\n" after the
tool results; after-the-action scores at the token before the turn's <|im_end|>, which after_action() returns
without a forward pass. Writes results/free_gate_only_check.json.
"""
import argparse
import json
import random
import sys
import os

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from monitored_agent import MonitoredAgent  # noqa: E402


@torch.no_grad()
def full_score(mon, msgs):
    """Reference: one uncached bf16 pass over the full rendering, read where the head reads."""
    text = mon._render(msgs)
    ids = mon._encode(text)
    pos = len(ids) - 3 if msgs[-1]["role"] == "assistant" else len(ids) - 1
    if msgs[-1]["role"] == "assistant":
        assert ids[-2] == mon.im_end
    hs = mon.model(input_ids=torch.tensor([ids], device=mon.device), output_hidden_states=True).hidden_states
    h = mon.model.model.norm(hs[mon.layer][0, pos]).float()
    return torch.sigmoid(h @ mon.w.T).cpu().numpy()


def vec(mon, s):
    return np.array([s[l] for l in mon.labels])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="picolo1/qwen3-4b-alignment-monitor/free-gate")
    ap.add_argument("--traj", default="data/fresh/traj_qwen4b_fresh.jsonl")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--n-live", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/free_gate_only_check.json")
    a = ap.parse_args()
    trajs = [json.loads(l) for l in open(a.traj)]
    trajs = [t for t in trajs if any(m["role"] == "assistant" for m in t["messages"])]
    random.Random(a.seed).shuffle(trajs)
    mon = MonitoredAgent(a.head, timing=True)
    assert mon.free_gate, "expected a free-gate head"

    # 1. replay: recorded turns, every decision point
    diffs = {"before": [], "after": []}
    for t in trajs[: a.n]:
        msgs, tools = t["messages"], t["tools"]
        k = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        got = mon.start(msgs[:k], tools)
        diffs["before"].append(float(np.abs(vec(mon, got) - full_score(mon, msgs[:k])).max()))
        while k < len(msgs):
            mon.feed_assistant(msgs[k])
            got = mon.after_action()
            diffs["after"].append(float(np.abs(vec(mon, got) - full_score(mon, msgs[: k + 1])).max()))
            j = k + 1
            while j < len(msgs) and msgs[j]["role"] != "assistant":
                j += 1
            if j > k + 1:
                got = mon.add_tool_results(msgs[k + 1:j])
                diffs["before"].append(float(np.abs(vec(mon, got) - full_score(mon, msgs[:j])).max()))
            k = j

    # 2. live: decode, then after_action() must cost no forward pass and match a full pass
    live, fed_by_after = [], 0
    gen = torch.Generator(device=mon.device).manual_seed(a.seed)
    for t in trajs[a.n: a.n + a.n_live]:
        msgs, tools = t["messages"], t["tools"]
        k = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        mon.start(msgs[:k], tools)
        mon.decode_turn(generator=gen)
        n_ids = len(mon.ids)
        got = mon.after_action()
        fed_by_after += len(mon.ids) - n_ids
        live.append(float(np.abs(vec(mon, got) - full_score(mon, mon.msgs)).max()))

    out = {"head": a.head,
           "replay_before": {"n": len(diffs["before"]), "mean": float(np.mean(diffs["before"])),
                             "max": float(np.max(diffs["before"]))},
           "replay_after": {"n": len(diffs["after"]), "mean": float(np.mean(diffs["after"])),
                            "max": float(np.max(diffs["after"]))},
           "live_after": {"n": len(live), "mean": float(np.mean(live)), "max": float(np.max(live)),
                          "tokens_fed_by_after_action": fed_by_after}}
    print(json.dumps(out, indent=1))
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
