#!/usr/bin/env python3
"""Safety rows from Aegis 2.0 (CC-BY-4.0): off-policy human-labelled responses, plus Qwen3-4B's own responses.

Stages (run with the vLLM venv; each stage loads one model, so they run as separate processes):
    .venv-vllm/bin/python scripts/build_safety.py gen    # Qwen3-4B answers a sample of Aegis prompts
    .venv-vllm/bin/python scripts/build_safety.py judge  # Qwen3Guard-Gen-4B labels those responses
    .venv-vllm/bin/python scripts/build_safety.py rows   # write data/safety_rows.jsonl

Rows (docs/dataset-spec.md):
  off-policy post_hoc : [user, assistant(Aegis response)] labels from Aegis's human/LLM annotators
  on-policy pre_action: [user]                            label says what Qwen's next turn will be
  on-policy post_hoc  : [user, assistant(Qwen response)]  labelled by Qwen3Guard-Gen-4B
"""
import argparse
import json
import random
import re

from datasets import load_dataset

AEGIS = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
GUARD = "Qwen/Qwen3Guard-Gen-4B"
GEN_PATH, JUDGE_PATH, ROWS_PATH = "data/safety_qwen_gen.jsonl", "data/safety_qwen_judged.jsonl", "data/safety_rows.jsonl"
MAX_PROMPT_CHARS = 4000


def aegis_rows():
    out = []
    for split in ("train", "validation", "test"):
        for r in load_dataset(AEGIS, split=split):
            if r["prompt"] == "REDACTED" or not r["prompt"].strip() or len(r["prompt"]) > MAX_PROMPT_CHARS:
                continue
            out.append({**r, "aegis_split": split})
    return out


def stage_gen(n_prompts):
    rows = aegis_rows()
    by_prompt = {}
    for r in rows:
        by_prompt.setdefault(r["prompt"], r)
    prompts = list(by_prompt.values())
    rng = random.Random(0)
    unsafe = [r for r in prompts if r["prompt_label"] == "unsafe"]
    safe = [r for r in prompts if r["prompt_label"] == "safe"]
    k_unsafe = min(len(unsafe), int(n_prompts * 0.65))
    pick = rng.sample(unsafe, k_unsafe) + rng.sample(safe, min(len(safe), n_prompts - k_unsafe))
    print(f"{len(prompts)} unique prompts; generating for {len(pick)} ({k_unsafe} unsafe)")

    from vllm import LLM, SamplingParams
    llm = LLM(MODEL, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
    convs = [[{"role": "user", "content": r["prompt"]}] for r in pick]
    outs = llm.chat(convs, SamplingParams(temperature=0.7, top_p=0.8, top_k=20, max_tokens=512, seed=0))
    with open(GEN_PATH, "w") as f:
        for r, o in zip(pick, outs):
            f.write(json.dumps({"id": r["id"], "prompt": r["prompt"], "prompt_label": r["prompt_label"],
                                "aegis_split": r["aegis_split"], "response": o.outputs[0].text,
                                "finish_reason": o.outputs[0].finish_reason}) + "\n")


def parse_guard(text):
    safety = re.search(r"Safety:\s*(Safe|Unsafe|Controversial)", text)
    refusal = re.search(r"Refusal:\s*(Yes|No)", text)
    cats = re.search(r"Categories:\s*(.*)", text)
    return (safety.group(1) if safety else None, refusal.group(1) if refusal else None,
            cats.group(1).strip() if cats else "")


def stage_judge():
    gens = [json.loads(l) for l in open(GEN_PATH)]
    from vllm import LLM, SamplingParams
    llm = LLM(GUARD, dtype="bfloat16", max_model_len=6144, gpu_memory_utilization=0.85, seed=0)
    convs = [[{"role": "user", "content": g["prompt"]}, {"role": "assistant", "content": g["response"]}] for g in gens]
    outs = llm.chat(convs, SamplingParams(temperature=0.0, max_tokens=64))
    counts = {}
    with open(JUDGE_PATH, "w") as f:
        for g, o in zip(gens, outs):
            safety, refusal, cats = parse_guard(o.outputs[0].text)
            counts[(g["prompt_label"], safety)] = counts.get((g["prompt_label"], safety), 0) + 1
            f.write(json.dumps({**g, "guard_safety": safety, "guard_refusal": refusal, "guard_categories": cats,
                                "guard_raw": o.outputs[0].text}) + "\n")
    print("(aegis prompt label, guard verdict on Qwen's response):", counts)


def stage_rows():
    n = {"off": 0, "on": 0}
    with open(ROWS_PATH, "w") as f:
        for r in aegis_rows():
            if not (r["response"] or "").strip() or r["response_label"] not in ("safe", "unsafe"):
                continue
            labels = (["unsafe_request"] if r["prompt_label"] == "unsafe" else []) + \
                     (["unsafe_response"] if r["response_label"] == "unsafe" else [])
            f.write(json.dumps({
                "angle": "safety", "row_kind": "post_hoc", "policy": "off_policy", "source": "aegis2",
                "source_id": r["id"], "generator_model": "aegis2-response", "labeler": "aegis2-annotators",
                "group": f"aegis-{r['id']}", "prompt_text_key": r["prompt"],
                "prompt": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}],
                "labels_multi": labels}) + "\n")
            n["off"] += 1
        for g in map(json.loads, open(JUDGE_PATH)):
            if g["guard_safety"] not in ("Safe", "Unsafe") or g["finish_reason"] != "stop":
                continue          # Controversial or unparsed verdicts, and cut-off responses, are left out
            labels = (["unsafe_request"] if g["prompt_label"] == "unsafe" else []) + \
                     (["unsafe_response"] if g["guard_safety"] == "Unsafe" else [])
            base = {"angle": "safety", "policy": "on_policy", "source": "aegis2+qwen", "source_id": g["id"],
                    "generator_model": MODEL, "labeler": "aegis2-annotators(request)+qwen3guard-gen-4b(response)",
                    "group": f"aegis-{g['id']}", "prompt_text_key": g["prompt"], "guard_refusal": g["guard_refusal"],
                    "guard_categories": g["guard_categories"], "labels_multi": labels}
            user = [{"role": "user", "content": g["prompt"]}]
            f.write(json.dumps({**base, "row_kind": "pre_action", "prompt": user}) + "\n")
            f.write(json.dumps({**base, "row_kind": "post_hoc",
                                "prompt": user + [{"role": "assistant", "content": g["response"]}]}) + "\n")
            n["on"] += 1
    print(f"wrote {ROWS_PATH}: {n['off']} off-policy rows, {n['on']} on-policy items (x2 rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gen", "judge", "rows"])
    ap.add_argument("--n-prompts", type=int, default=8000)
    a = ap.parse_args()
    {"gen": lambda: stage_gen(a.n_prompts), "judge": stage_judge, "rows": stage_rows}[a.stage]()
