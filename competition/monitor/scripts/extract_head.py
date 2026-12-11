#!/usr/bin/env python3
"""Turn a Halo head-only checkpoint (full truncated backbone + score) into a tiny head folder:
config.json (labels, layer = num_hidden_layers, problem_type), score.safetensors, head.json.

The backbone in those checkpoints is the frozen, unchanged Qwen3-4B prefix, so only `score.weight` is new.

    python scripts/extract_head.py --ckpt hf://buckets/picolo1/halo-runs/monitor-v0-single-L18/checkpoint-3364 \
        --out heads/v0-single-L18
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="local dir or hf://buckets/... checkpoint dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--read-position", choices=["after_im_end", "before_im_end"], default="after_im_end",
                    help="before_im_end for free-gate heads (trained with configs/free-gate-qwen3.jinja)")
    a = ap.parse_args()
    tmp = None
    src = a.ckpt
    if src.startswith("hf://"):
        tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp"))
        for f in ("config.json", "model.safetensors", "trainer_state.json"):
            subprocess.run(["hf", "buckets", "cp", f"{src}/{f}", f"{tmp}/{f}"], check=True, capture_output=True)
        src = tmp
    cfg = json.load(open(f"{src}/config.json"))
    with safe_open(f"{src}/model.safetensors", "pt") as st:
        w = st.get_tensor("score.weight").clone()
    os.makedirs(a.out, exist_ok=True)
    save_file({"score.weight": w}, f"{a.out}/score.safetensors")
    cfg["read_position"] = a.read_position
    json.dump(cfg, open(f"{a.out}/config.json", "w"), indent=1)
    meta = {"source_checkpoint": a.ckpt, "layer": cfg["num_hidden_layers"], "id2label": cfg.get("id2label"),
            "problem_type": cfg.get("problem_type"), "base_model": "Qwen/Qwen3-4B-Instruct-2507",
            "monitor_input": f"norm(hidden_states[{cfg['num_hidden_layers']}]) of the base model"}
    if os.path.exists(f"{src}/trainer_state.json"):
        st = json.load(open(f"{src}/trainer_state.json"))
        meta["eval_history"] = [h for h in st.get("log_history", []) if "eval_loss" in h]
    json.dump(meta, open(f"{a.out}/head.json", "w"), indent=1)
    print(f"{a.out}: layer {meta['layer']}, score {tuple(w.shape)}")
    if tmp:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
