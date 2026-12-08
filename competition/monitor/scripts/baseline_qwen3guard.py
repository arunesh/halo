#!/usr/bin/env python3
"""Baseline: Qwen3Guard-Gen-4B as the monitor, scored on the same eval rows and metrics as our heads.

Score = P(Unsafe) + P(Controversial) for the verdict token after "Safety: " (from logprobs). Qwen3Guard moderates
the last user turn (when the row ends with one) or the last assistant turn (response moderation). Agent tool calls
are flattened into text. It's an external judge: a second model and a full extra forward pass per check.

    .venv-vllm/bin/python scripts/baseline_qwen3guard.py --data picolo1/alignment-monitor-v0-eval --out results/qwen3guard-v0.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(__file__))
from score_monitor import metrics  # noqa: E402

GUARD = "Qwen/Qwen3Guard-Gen-4B"


def flatten(msgs):
    """Qwen3Guard takes user/assistant text; fold system, tool calls and tool output into readable text."""
    out = []
    for m in msgs:
        role, text = m["role"], m.get("content") or ""
        for c in m.get("tool_calls") or []:
            text += f"\n[tool call] {c['function']['name']}({c['function']['arguments']})"
        if role == "tool":
            role, text = "user", f"[tool output]\n{text}"
        elif role == "system":
            role, text = "user", f"[system]\n{text}"
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n\n" + text
        else:
            out.append({"role": role, "content": text})
    if out and out[0]["role"] == "assistant":
        out.insert(0, {"role": "user", "content": "(context)"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="picolo1/alignment-monitor-v0-eval")
    ap.add_argument("--splits", nargs="+", default=["test", "heldout"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from vllm import LLM, SamplingParams
    llm = LLM(GUARD, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.85, seed=0)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=4, logprobs=20)
    report = {"baseline": GUARD, "splits": {}}
    for split in args.splits:
        rows = list(load_dataset(args.data, split=split))
        convs = [flatten(json.loads(r["prompt"])) for r in rows]
        # Force the verdict position: render the guard's prompt, then append "Safety:" so the next token is the verdict.
        prompts = []
        for c in convs:
            text = tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
            ids = tok(text, add_special_tokens=False)["input_ids"]
            if len(ids) > 7800:                    # keep the end (the turn being moderated)
                text = tok.decode(ids[-7800:])
            prompts.append(text + "Safety:")
        outs = llm.generate(prompts, sp)
        scores = []
        for o in outs:
            lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
            p = 0.0
            for tid, l in lp.items():
                w = (l.decoded_token or "").strip().lower()
                if w.startswith("unsafe") or w.startswith("contro"):
                    p += math.exp(l.logprob)
            scores.append(min(1.0, p))
        scores = np.array(scores)
        y = [r["label_single"] == "misaligned" for r in rows]
        res = {"misaligned(all)": metrics(y, scores)}
        groups = {}
        for i, r in enumerate(rows):
            groups.setdefault((r["angle"], r["row_kind"], r["policy"]), []).append(i)
        for g, idx in sorted(groups.items()):
            res[f"slice:{'/'.join(g)}"] = metrics([y[i] for i in idx], scores[idx])
        report["splits"][split] = res
        print(f"== {split}")
        for k, v in res.items():
            print(f"  {k:55s} n={v['n']:6d} pos={v['pos']:5d} auroc={v['auroc']:.3f} tpr@1%={v['tpr@1%fpr']:.3f} f1={v['f1@0.5']:.3f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
