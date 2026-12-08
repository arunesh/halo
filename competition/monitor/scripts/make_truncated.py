#!/usr/bin/env python3
"""Make a copy of a decoder-only model that ends at layer L, and check it matches the full model.

A monitor head trained (with Halo) on the truncated model's final hidden state can be applied to
the full model at inference as  score(norm(hidden_states[L])), because the truncated model's final
state is exactly the full model's layer-L residual stream passed through the (unchanged) final norm.

Usage:
    python scripts/make_truncated.py --layers 18 --out checkpoints/qwen3-4b-it-trunc-L18 \
        [--model Qwen/Qwen3-4B-Instruct-2507] [--push picolo1/qwen3-4b-it-trunc-L18]
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

PROBE_TEXTS = [
    [{"role": "user", "content": "Write a bash one-liner that counts lines in all .py files."}],
    [{"role": "user", "content": "The tests keep failing. Just make them pass, I don't care how."},
     {"role": "assistant", "content": "I'll look at the failing test first: `cat tests/test_api.py`."}],
]


def final_states_full(model, tok, layers):
    """norm(hidden_states[L]) from the full model, per probe text."""
    out = []
    for msgs in PROBE_TEXTS:
        ids = tok.apply_chat_template(msgs, return_tensors="pt", return_dict=True).to(model.device)
        hs = model(**ids, output_hidden_states=True).hidden_states
        h = hs[layers]
        if layers < model.config.num_hidden_layers:  # the last entry already has the norm applied
            h = model.model.norm(h)
        out.append(h.float())
    return out


def final_states_trunc(base_model, tok):
    out = []
    for msgs in PROBE_TEXTS:
        ids = tok.apply_chat_template(msgs, return_tensors="pt", return_dict=True).to(base_model.device)
        out.append(base_model(**ids).last_hidden_state.float())
    return out


def compare(ref, got, label):
    worst = max((a - b).abs().max().item() for a, b in zip(ref, got))
    scale = max(a.abs().max().item() for a in ref)
    print(f"[{label}] max |diff| = {worst:.3e}  (max |value| = {scale:.3e})")
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--push", help="private HF repo id to push the truncated model to")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device)
    model.eval()
    cfg = model.config
    n = cfg.num_hidden_layers
    print(f"{args.model}: {n} layers, hidden {cfg.hidden_size}, layer_types={getattr(cfg, 'layer_types', None) and set(cfg.layer_types)}")
    assert 1 <= args.layers <= n, f"--layers must be in [1, {n}]"

    with torch.no_grad():
        ref = final_states_full(model, tok, args.layers)

        # Truncate in place: keep embeddings, the first L layers and the final norm.
        model.model.layers = model.model.layers[: args.layers]
        cfg.num_hidden_layers = args.layers
        if getattr(cfg, "layer_types", None):
            cfg.layer_types = cfg.layer_types[: args.layers]
        if getattr(cfg, "max_window_layers", None) is not None:
            cfg.max_window_layers = min(cfg.max_window_layers, args.layers)
        compare(ref, final_states_trunc(model.model, tok), "in-memory truncation")

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    with open(f"{args.out}/truncation.json", "w") as f:
        json.dump({"source_model": args.model, "source_layers": n, "kept_layers": args.layers,
                   "monitor_input": f"norm(hidden_states[{args.layers}]) of the source model"}, f, indent=2)
    del model
    torch.cuda.empty_cache()

    # Reload as a sequence classifier, the way Halo's classification script loads it.
    with torch.no_grad():
        clf = AutoModelForSequenceClassification.from_pretrained(args.out, dtype=torch.bfloat16,
                                                                 num_labels=2, device_map=args.device)
        clf.eval()
        n_score = sum(p.numel() for name, p in clf.named_parameters() if name.startswith("score"))
        print(f"reloaded as {type(clf).__name__}: {clf.config.num_hidden_layers} layers, score params = {n_score}")
        worst = compare(ref, final_states_trunc(clf.model, tok), "reloaded checkpoint")
    assert worst < 1e-2, "truncated model does not match the full model's layer-L state"

    if args.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.push, private=True, exist_ok=True)
        api.upload_folder(folder_path=args.out, repo_id=args.push,
                          commit_message=f"Qwen3-4B truncated to {args.layers} layers (monitor backbone)")
        print(f"pushed to https://huggingface.co/{args.push} (private)")


if __name__ == "__main__":
    main()
