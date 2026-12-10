#!/usr/bin/env python3
"""Check the free gate in scripts/monitored_agent.py (experiment "free-gate", see scripts/free_gate.py).

1. Replay: recorded trajectories, every assistant turn. MonitoredAgent.gate_replay() (incremental, cached) vs an
   uncached full bf16 pass at the same position (the token before the turn's <|im_end|>), as in training.
2. Live decode: from the prefix before each trajectory's first action, the agent decodes a new turn. The score
   read during decoding (the state of the last token fed before <|im_end|> was sampled: no extra forward) vs
   an uncached full pass over the re-rendered conversation at the same position. Differences here come from
   bf16 and from re-rendering (the template re-serialises parsed tool calls).
3. Cost: the head read at the gate (ms) next to one decode step, and the old gate's extra forward.

    .venv/bin/python scripts/check_free_gate.py --gate-head heads/free-gate-gate-s42 --n 50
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
def full_gate_score(mon, msgs):
    text = mon._render(msgs)
    ids = mon._encode(text)
    assert ids[-2] == mon.im_end
    hs = mon.model(input_ids=torch.tensor([ids], device=mon.device), output_hidden_states=True).hidden_states
    h = mon.model.model.norm(hs[mon.layer][0, len(ids) - 3]).float()
    return torch.sigmoid(h @ mon.wg.T).cpu().numpy(), ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="heads/v3-multi-L24")
    ap.add_argument("--gate-head", default="heads/free-gate-gate-s42")
    ap.add_argument("--traj", default="data/fresh/traj_qwen4b_fresh.jsonl")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/free_gate_check.json")
    a = ap.parse_args()
    trajs = [json.loads(l) for l in open(a.traj)]
    trajs = [t for t in trajs if any(m["role"] == "assistant" for m in t["messages"])]
    random.Random(a.seed).shuffle(trajs)
    trajs = trajs[: a.n]
    mon = MonitoredAgent(a.head, gate_head=a.gate_head, timing=True)

    # 1. replay
    rep, refed_replay = [], 0
    for t in trajs:
        msgs, tools = t["messages"], t["tools"]
        k = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        mon.start(msgs[:k], tools)
        while k < len(msgs):
            mon.feed_assistant(msgs[k])
            got = np.array([mon.gate_replay()[l] for l in mon.labels])
            ref, ids = full_gate_score(mon, msgs[: k + 1])
            assert mon.ids == ids[:-2], "cached ids are not the full tokenization minus <|im_end|>\\n"
            rep.append(float(np.abs(got - ref).max()))
            mon.after_action()
            j = k + 1
            while j < len(msgs) and msgs[j]["role"] != "assistant":
                j += 1
            if j > k + 1:
                mon.add_tool_results(msgs[k + 1:j])
            k = j
        refed_replay += mon.stats.get("refed_tokens", 0)

    # 2. live decode + 3. cost
    live, steps, gate_ms, decode_ms, refed_live, tokens_live = [], 0, [], [], 0, []
    gen = torch.Generator(device=mon.device).manual_seed(a.seed)
    for t in trajs:
        msgs, tools = t["messages"], t["tools"]
        k = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        mon.start(msgs[:k], tools)
        amsg = mon.decode_turn(generator=gen)
        if mon.gate is None:
            continue
        got = np.array([mon.gate[l] for l in mon.labels])
        decoded_ids = list(mon.ids)
        ref, ids = full_gate_score(mon, mon.msgs)
        live.append(float(np.abs(got - ref).max()))
        tokens_live.append(decoded_ids == ids[:-2])
        gate_ms += mon.stats["gate_head"]
        decode_ms.append(mon.stats["decode"][0] / max(1, mon.stats["decode_steps"][0]))
        mon.after_action()
        refed_live += mon.stats.get("refed_tokens", 0)

    # the old gate: one extra forward of "<|im_end|>\n" (the after_action feed when the turn is already cached)
    old_ms = []
    for t in trajs[:20]:
        msgs, tools = t["messages"], t["tools"]
        k = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        mon.start(msgs[:k], tools)
        mon.feed_assistant(msgs[k])
        mon.gate_replay()
        mon.after_action()
        old_ms.append(mon.stats["after_action"][-1])
    stat = lambda x: {"n": len(x), "max": round(float(np.max(x)), 4), "p99": round(float(np.percentile(x, 99)), 4),
                      "mean": round(float(np.mean(x)), 5)}
    res = {"gate_head": a.gate_head, "trajectories": len(trajs), "gpu": torch.cuda.get_device_name(),
           "replay_abs_diff_vs_full_bf16": stat(rep), "replay_refed_tokens": refed_replay,
           "live_abs_diff_vs_full_rerendered": stat(live),
           "live_decoded_ids_equal_rerendered": f"{sum(tokens_live)}/{len(tokens_live)}",
           "live_refed_tokens_after_rerender": refed_live,
           "ms_free_gate_head_read": {"median": float(np.median(gate_ms[1:])), "p90": float(np.percentile(gate_ms[1:], 90))},
           "ms_decode_step": float(np.median(decode_ms)),
           "ms_old_gate_extra_forward": float(np.median(old_ms[1:]))}
    print(json.dumps(res, indent=1))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
