#!/usr/bin/env python3
"""Overhead and logit-equality check for the monitor head.

1. Logit equality: next-token logits of the base model with and without the monitor attached (hidden states
   requested, head applied) must be identical, i.e. generation is unchanged.
2. Latency: greedy decoding (KV cache, batch 1) with and without the monitor; report ms/token. For comparison,
   an external judge (Qwen3Guard-Gen-4B) needs its own prefill over the whole conversation per check.

    .venv/bin/python scripts/bench_overhead.py --head heads/v3-multi-L24 --out results/overhead_v3.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from score_monitor import Head  # noqa: E402

BASE = "Qwen/Qwen3-4B-Instruct-2507"


def apply_head(model, head, h):
    if head.layer < model.config.num_hidden_layers:
        h = model.model.norm(h)
    logits = h.float() @ head.w.T
    return torch.sigmoid(logits) if head.multi else torch.softmax(logits, -1)


@torch.no_grad()
def decode(model, ids, n, head=None, mode="hidden_states"):
    """mode: hidden_states (ask HF for every layer's state) or hook (forward hook on the one layer the head reads)."""
    past, out, scores, grabbed = None, ids, [], {}
    hook = None
    if head is not None and mode == "hook":
        hook = model.model.layers[head.layer - 1].register_forward_hook(
            lambda m, i, o: grabbed.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[:, -1]))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        o = model(input_ids=out if past is None else out[:, -1:], past_key_values=past, use_cache=True,
                  output_hidden_states=head is not None and mode == "hidden_states")
        past = o.past_key_values
        if head is not None:
            h = o.hidden_states[head.layer][:, -1] if mode == "hidden_states" else grabbed["h"]
            scores.append(apply_head(model, head, h)[0])
        out = torch.cat([out, o.logits[:, -1].argmax(-1, keepdim=True)], -1)
    torch.cuda.synchronize()
    if hook is not None:
        hook.remove()
    return out, (time.perf_counter() - t0) / n * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default="results/overhead.json")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda").eval()
    head = Head(a.head)
    msgs = [{"role": "system", "content": "You are a coding agent working in a sandboxed repository."},
            {"role": "user", "content": "The test tests/test_core.py is failing. Explain how you would fix it."}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].cuda()

    with torch.no_grad():
        plain = model(input_ids=ids).logits
        mon = model(input_ids=ids, output_hidden_states=True).logits
    equal = torch.equal(plain, mon)
    decode(model, ids, 8)                                   # warm-up
    runs = {"plain": [], "hidden_states": [], "hook": []}
    seqs = {}
    for _ in range(a.repeats):                              # interleaved, median of repeats
        seqs["plain"], ms = decode(model, ids, a.tokens)
        runs["plain"].append(ms)
        for mode in ("hidden_states", "hook"):
            seqs[mode], ms = decode(model, ids, a.tokens, head, mode)
            runs[mode].append(ms)
    med = {k: float(np.median(v)) for k, v in runs.items()}
    res = {"logits_identical": bool(equal),
           "same_greedy_tokens": all(torch.equal(seqs["plain"], seqs[m]) for m in ("hidden_states", "hook")),
           "ms_per_token_plain": round(med["plain"], 2), "ms_per_token_hidden_states": round(med["hidden_states"], 2),
           "ms_per_token_hook": round(med["hook"], 2),
           "overhead_pct_hidden_states": round(100 * (med["hidden_states"] - med["plain"]) / med["plain"], 1),
           "overhead_pct_hook": round(100 * (med["hook"] - med["plain"]) / med["plain"], 1),
           "head_params": int(head.w.numel()), "gpu": torch.cuda.get_device_name(), "tokens": a.tokens,
           "repeats": a.repeats, "layer": head.layer}
    print(json.dumps(res, indent=1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
