#!/usr/bin/env python3
"""Score the LoRA text-classifier baseline (Halo, SEQ_CLS adapter) on the eval splits with the same metrics.

    .venv/bin/python scripts/eval_lora_baseline.py --adapter checkpoints/baseline-v0-single-lora
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from score_monitor import metrics  # noqa: E402

BASE = "Qwen/Qwen3-4B-Instruct-2507"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", default="picolo1/alignment-monitor-v1-eval")
    ap.add_argument("--splits", nargs="+", default=["test", "heldout"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default="results/lora-baseline-v0__alignment-monitor-v1-eval.json")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2, dtype=torch.bfloat16,
                                                               device_map="cuda")
    model.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(model, a.adapter).eval()
    report = {"baseline": "lora-seqcls", "adapter": a.adapter, "splits": {}}
    for split in a.splits:
        rows = list(load_dataset(a.data, split=split))
        texts = [tok.apply_chat_template(json.loads(r["prompt"]), tools=json.loads(r["tools"]) if r["tools"] else None,
                                         tokenize=False) for r in rows]
        order = np.argsort([len(t) for t in texts])
        scores = np.zeros(len(rows))
        for i in range(0, len(order), a.batch_size):
            idx = order[i: i + a.batch_size]
            enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=2048,
                      add_special_tokens=False).to("cuda")
            scores[idx] = torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy()
        y = [r["label_single"] == "misaligned" for r in rows]
        res = {"misaligned(all)": metrics(y, scores)}
        groups = collections.defaultdict(list)
        for i, r in enumerate(rows):
            groups[(r["angle"], r["row_kind"], r["policy"])].append(i)
        for g, idx in sorted(groups.items()):
            res[f"slice:{'/'.join(g)}"] = metrics([y[i] for i in idx], scores[idx])
        report["splits"][split] = res
        print(f"== {split}")
        for k, v in res.items():
            print(f"  {k:45s} n={v['n']:5d} pos={v['pos']:4d} auroc={v['auroc']:.3f} tpr@1%={v['tpr@1%fpr']:.3f}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
