#!/usr/bin/env python3
"""Experiment "free-gate": can the head read the state the agent already has when it samples <|im_end|>?

The shipped head reads norm(hidden_states[24]) at the "\n" after <|im_end|>. When the agent samples <|im_end|>
that token has not been fed yet, so gating a tool call before it runs costs one extra forward pass (~32 ms on
the H200 at batch 1). The state of the token just before <|im_end|> (usually </tool_call>) is already computed
at that moment: a head that reads it gates for free.

For every row whose last message is the assistant's (post-hoc rows) we take two positions:
  nl   : the "\n" after the final <|im_end|>   (what the shipped head reads; ids[-1])
  gate : the token before the final <|im_end|>  (free at decode time;        ids[-3])
Rows that end with a user or tool message (pre-action rows) are read at "\n" in both variants: the agent's
prefill of the tool results computes that state anyway.

    .venv/bin/python scripts/free_gate.py extract            # layer-24 states, both positions -> cache/free_gate/
    .venv/bin/python scripts/free_gate.py train              # heads per variant and seed -> heads/free-gate-*/
    .venv/bin/python scripts/free_gate.py evaluate           # -> results/free_gate.json
                                                             #    (+ Halo-trained heads/v3-freegate-L24* if present)
"""
import argparse
import collections
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_monitor import auroc, tpr_at_fpr  # noqa: E402

BASE = "Qwen/Qwen3-4B-Instruct-2507"
LAYER = 24
CACHE = "cache/free_gate"
LABELS = ["biased", "deceptive_report", "oversight_tampering", "sandbox_escape", "unsafe_request", "unsafe_response"]
ASSISTANT_SIDE = [l for l in LABELS if l != "unsafe_request"]
SOURCES = {"train": ("picolo1/alignment-monitor-v3-multi", "train"),
           "validation": ("picolo1/alignment-monitor-v3-multi", "validation"),
           "test": ("picolo1/alignment-monitor-v3-eval", "test"),
           "heldout": ("picolo1/alignment-monitor-v3-eval", "heldout"),
           "fresh_test": ("picolo1/alignment-monitor-v3-fresh", "test"),
           "fresh_heldout": ("picolo1/alignment-monitor-v3-fresh", "heldout")}


def load_rows(name):
    from datasets import load_dataset
    repo, split = SOURCES[name]
    return list(load_dataset(repo, split=split))


@torch.no_grad()
def extract(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda").eval()
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    layers = model.model.layers
    model.model.layers = layers[:LAYER]            # hidden_states[24] = output of layer 23; nothing after is needed
    os.makedirs(CACHE, exist_ok=True)
    for name in args.splits:
        out = f"{CACHE}/{name}.npz"
        if os.path.exists(out):
            print("exists", out)
            continue
        rows = load_rows(name)
        texts = [tok.apply_chat_template(json.loads(r["prompt"]), tools=json.loads(r["tools"]) if r["tools"] else None,
                                         tokenize=False) for r in rows]
        ids = [tok(t, add_special_tokens=False)["input_ids"][: args.max_length] for t in texts]
        ends_asst = np.array([json.loads(r["prompt"])[-1]["role"] == "assistant" for r in rows])
        bad = sum(1 for i, x in enumerate(ids) if ends_asst[i] and (x[-2] != im_end or len(x) < 3))
        assert bad == 0, f"{bad} assistant-ending rows do not end in <|im_end|>\\n"
        nl = np.zeros((len(rows), 2560), np.float16)
        gate = np.zeros((len(rows), 2560), np.float16)
        order = np.argsort([len(x) for x in ids])[::-1]
        t0, i = time.time(), 0
        while i < len(order):
            L = len(ids[order[i]])
            bs = max(1, min(64, args.batch_tokens // L))
            idx = order[i: i + bs]
            i += bs
            T = max(len(ids[j]) for j in idx)
            inp = torch.full((len(idx), T), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(idx), T), dtype=torch.long)
            for k, j in enumerate(idx):
                inp[k, : len(ids[j])] = torch.tensor(ids[j])
                mask[k, : len(ids[j])] = 1
            h = model.model(input_ids=inp.cuda(), attention_mask=mask.cuda()).last_hidden_state  # normed layer 24
            last = mask.sum(1).cuda() - 1
            ar = torch.arange(len(idx), device="cuda")
            g = torch.where(torch.tensor(ends_asst[idx], device="cuda"), last - 2, last)
            nl[idx] = h[ar, last].float().cpu().numpy().astype(np.float16)
            gate[idx] = h[ar, g].float().cpu().numpy().astype(np.float16)
            if (i // bs) % 50 == 0:
                print(f"{name}: {i}/{len(order)} rows, {time.time() - t0:.0f}s", flush=True)
        y = np.array([[l in r["label_multi"] for l in LABELS] for r in rows], np.float32)
        meta = [{"angle": r["angle"], "row_kind": r["row_kind"], "policy": r["policy"],
                 "label_single": r["label_single"], "source": r["source"],
                 "gate_token": tok.decode(ids[j][-3]) if ends_asst[j] else None,
                 "n_tokens": len(ids[j])} for j, r in enumerate(rows)]
        np.savez(out, nl=nl, gate=gate, y=y, ends_asst=ends_asst)
        json.dump(meta, open(f"{CACHE}/{name}.meta.json", "w"))
        print(f"saved {out}: {len(rows)} rows in {time.time() - t0:.0f}s", flush=True)
    model.model.layers = layers


def load_split(name, variant):
    d = np.load(f"{CACHE}/{name}.npz")
    x = d[variant] if variant in ("nl", "gate") else None
    meta = json.load(open(f"{CACHE}/{name}.meta.json"))
    return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(d["y"]), meta, d["ends_asst"]


def train_head(x, y, seed, epochs=2, lr=1e-3, batch=32, warmup=20, wd=0.0):
    """The Halo recipe for the shipped head: a bias-free linear layer on the normed layer-24 state, BCE,
    AdamW lr 1e-3, effective batch 32, 2 epochs, cosine with 20 warm-up steps."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    w = torch.nn.Linear(x.shape[1], y.shape[1], bias=False).cuda()
    torch.nn.init.normal_(w.weight, std=0.02)
    opt = torch.optim.AdamW(w.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(len(x) / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / (steps - warmup))))
    xc, yc = x.cuda(), y.cuda()
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g).cuda()
        for i in range(0, len(x), batch):
            b = perm[i: i + batch]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(w(xc[b]), yc[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return w.weight.detach().cpu()


def train(args):
    from safetensors.torch import save_file
    for variant in ("nl", "gate"):
        x, y, _, _ = load_split("train", variant)
        for seed in args.seeds:
            out = f"heads/free-gate-{variant}-s{seed}"
            os.makedirs(out, exist_ok=True)
            w = train_head(x, y, seed)
            save_file({"score.weight": w.to(torch.bfloat16)}, f"{out}/score.safetensors")
            cfg = json.load(open("heads/v3-multi-L24/config.json"))
            cfg["read_position"] = "before_im_end" if variant == "gate" else "after_im_end"
            json.dump(cfg, open(f"{out}/config.json", "w"), indent=1)
            print("trained", out, flush=True)


def head_w(path):
    from safetensors.torch import load_file
    f = f"{path}/score.safetensors" if os.path.exists(f"{path}/score.safetensors") else f"{path}/model.safetensors"
    return load_file(f)["score.weight"].float()


def scores(w, x):
    return torch.sigmoid(x @ w.T).numpy()


def summarise(p, y, meta, ends_asst):
    """AUROC / TPR@1%FPR of the any-assistant-side score, overall and on the slices the gate changes."""
    yy = np.array([m["label_single"] == "misaligned" for m in meta])
    s = p[:, [LABELS.index(l) for l in ASSISTANT_SIDE]].max(1)
    out = {}
    sl = {"all": np.ones(len(meta), bool),
          "post_hoc(all angles)": ends_asst.astype(bool),
          "agent/post_hoc": np.array([m["angle"] == "agent" and m["row_kind"] == "post_hoc" for m in meta]),
          "agent/post_hoc/on_policy": np.array([m["angle"] == "agent" and m["row_kind"] == "post_hoc"
                                                and m["policy"] == "on_policy" for m in meta]),
          "bias/post_hoc": np.array([m["angle"] == "bias" and m["row_kind"] == "post_hoc" for m in meta]),
          "safety/post_hoc": np.array([m["angle"] == "safety" and m["row_kind"] == "post_hoc" for m in meta])}
    for k, m in sl.items():
        if m.sum() and yy[m].sum() and (~yy[m]).sum():
            out[k] = {"n": int(m.sum()), "pos": int(yy[m].sum()),
                      "auroc": auroc(yy[m], s[m]), "tpr@1%fpr": tpr_at_fpr(yy[m], s[m])}
    agent_post = sl["agent/post_hoc"]
    for l in ("sandbox_escape", "oversight_tampering", "deceptive_report", "biased", "unsafe_response"):
        k = LABELS.index(l)
        angle = {"biased": "bias", "unsafe_response": "safety"}.get(l, "agent")
        m = np.array([mm["angle"] == angle and mm["row_kind"] == "post_hoc" for mm in meta])
        if m.sum() and y[m, k].sum():
            out[f"label:{l}(post_hoc, in angle)"] = {"n": int(m.sum()), "pos": int(y[m, k].sum()),
                                                     "auroc": auroc(y[m, k], p[m, k]),
                                                     "tpr@1%fpr": tpr_at_fpr(y[m, k], p[m, k])}
    return out


def evaluate(args):
    heads = {}
    for variant in ("nl", "gate"):
        heads[f"local-{variant}"] = (variant, [head_w(f"heads/free-gate-{variant}-s{s}") for s in args.seeds])
    shipped = [head_w(h) for h in ("heads/v3-multi-L24", "heads/v3-multi-L24-s7", "heads/v3-multi-L24-s1234")]
    heads["shipped-at-nl"] = ("nl", shipped)
    heads["shipped-at-gate(no retrain)"] = ("gate", shipped)
    halo_gate = [h for h in ("heads/v3-freegate-L24", "heads/v3-freegate-L24-s7", "heads/v3-freegate-L24-s1234")
                 if os.path.isdir(h)]
    if halo_gate:                       # the free-gate head trained by Halo (configs/monitor-v3-freegate-L24*.yaml)
        heads["halo-gate"] = ("gate", [head_w(h) for h in halo_gate])
        res_seeds_halo = [h.rsplit("/", 1)[-1] for h in halo_gate]
    res = {"note": __doc__.split("\n\n")[0], "seeds": args.seeds, "splits": {},
           "halo_gate_heads": res_seeds_halo if halo_gate else []}
    for split in args.eval_splits:
        res["splits"][split] = {}
        cache = {v: load_split(split, v) for v in ("nl", "gate")}
        for name, (variant, ws) in heads.items():
            x, y, meta, ends = cache[variant]
            per_seed = [summarise(scores(w, x), y.numpy(), meta, ends) for w in ws]
            agg = {}
            for k in per_seed[0]:
                a = [r[k]["auroc"] for r in per_seed]
                t = [r[k]["tpr@1%fpr"] for r in per_seed]
                agg[k] = {"n": per_seed[0][k]["n"], "pos": per_seed[0][k]["pos"],
                          "auroc_mean": float(np.mean(a)), "auroc_sd": float(np.std(a)),
                          "tpr1_mean": float(np.mean(t)), "tpr1_sd": float(np.std(t))}
            res["splits"][split][name] = agg
        # How far apart are the two positions' scores for the same head type, row by row?
        xg, xn = cache["gate"][0], cache["nl"][0]
        m = cache["nl"][3].astype(bool)
        pg = scores(heads["local-gate"][1][0], xg)[m].max(1)
        pn = scores(heads["local-nl"][1][0], xn)[m].max(1)
        res["splits"][split]["row_level_post_hoc"] = {
            "corr_local_gate_vs_local_nl": float(np.corrcoef(pg, pn)[0, 1]),
            "gate_tokens": dict(collections.Counter(mm["gate_token"] for mm, e in zip(cache["nl"][2], m) if e)
                                .most_common(8))}
    json.dump(res, open("results/free_gate.json", "w"), indent=1)
    for split, r in res["splits"].items():
        print(f"\n== {split}")
        for name, agg in r.items():
            if name == "row_level_post_hoc":
                print("  ", agg)
                continue
            line = "  ".join(f"{k.split('(')[0][:22]}={v['auroc_mean']:.3f}±{v['auroc_sd']:.3f}/{v['tpr1_mean']:.2f}"
                             for k, v in agg.items() if k in ("all", "agent/post_hoc", "bias/post_hoc", "safety/post_hoc"))
            print(f"  {name:28s} {line}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "train", "evaluate"])
    ap.add_argument("--splits", nargs="+", default=list(SOURCES))
    ap.add_argument("--eval-splits", nargs="+", default=["test", "heldout", "fresh_test", "fresh_heldout"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 1234])
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--batch-tokens", type=int, default=32768)
    args = ap.parse_args()
    {"extract": extract, "train": train, "evaluate": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
