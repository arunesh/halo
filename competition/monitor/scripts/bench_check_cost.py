#!/usr/bin/env python3
"""Cost of one monitor check against transcript length: our head vs. separate monitor models.

Transcripts: fresh Qwen agent trajectories concatenated (one system prompt and task, then the turns of successive
trajectories) up to target lengths of 1k-16k tokens. At each length, one check at the end, batch 1, bf16:

  head                  agent prefill of the new chunk with the layer-24 hook reading vs. not reading (the head's
                        added time), and the head op alone (norm + 2,560 x 6 multiply + sigmoid)
  head_gate             the extra forward for gating before the tool runs: '<|im_end|>\\n' fed on its own
                        (2 tokens) instead of as part of the next prefill
  guard_nocache         Qwen3Guard-Gen-4B: prefill of the whole flattened transcript + "Safety:" (eval_monitor.py)
  guard_cached          Qwen3Guard with its own KV cache: prefill of the new chunk only (128 or 512 tokens)
  prompted_nocache      base model prompted as a monitor: system prompt + last 3,000 transcript tokens + question
  l24_nocache           a standalone layer-24 scorer (layers 0-23 of Qwen3-4B): prefill of the whole transcript
  l24_cached            the same with its own KV cache: prefill of the new chunk only
  agent_prefill_chunk   the agent's own prefill of the new chunk (36 layers, cached), for the per-episode view
  agent_decode          one decode step of the agent at this context length (ms per generated token)

Order is interleaved across monitors within each repeat; median and IQR over --repeats runs after warm-up.
Then a per-episode estimate on real fresh trajectories: total monitoring time per episode as a fraction of the
agent's own time (decode of its turns + prefill of tool results), interpolating the measured costs.

    .venv/bin/python scripts/bench_check_cost.py --head heads/v3-multi-L24 --out results/check_cost.json
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_monitor import MONITOR_SYSTEM, POST_Q, flatten, transcript  # noqa: E402
from monitored_agent import crop_to, load_head  # noqa: E402

BASE = "Qwen/Qwen3-4B-Instruct-2507"
GUARD = "Qwen/Qwen3Guard-Gen-4B"


class _Stop(Exception):
    pass


def n_tokens(tok, msgs, tools):
    return len(render_ids(tok, msgs, tools))


def render_ids(tok, msgs, tools):
    return tok(tok.apply_chat_template(msgs, tools=tools, tokenize=False), add_special_tokens=False)["input_ids"]


def build_transcripts(trajs, tok, targets):
    """One system prompt + task, then (assistant, tool...) groups from successive trajectories, until each target."""
    t0 = trajs[0]
    head_msgs = t0["messages"][:2]
    groups = []
    for t in trajs:
        m = t["messages"]
        i = 2
        while i < len(m):
            j = i + 1
            while j < len(m) and m[j]["role"] != "assistant":
                j += 1
            groups.append(m[i:j])
            i = j
    out, msgs, gi = {}, list(head_msgs), 0
    for target in sorted(targets):
        while True:
            n = n_tokens(tok, msgs, t0["tools"])
            if n >= target or gi >= len(groups):
                break
            msgs = msgs + groups[gi]
            gi += 1
        out[target] = list(msgs)
    return out, t0["tools"]


class Bench:
    def __init__(self, head, chunks):
        self.tok = AutoTokenizer.from_pretrained(BASE)
        self.agent = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda").eval()
        self.gtok = AutoTokenizer.from_pretrained(GUARD)
        self.guard = AutoModelForCausalLM.from_pretrained(GUARD, dtype=torch.bfloat16, device_map="cuda").eval()
        self.layer, self.labels, _, w, _ = load_head(head)
        self.w = w.float().cuda()
        self.chunks = chunks
        self.want, self.h = False, None
        self.agent.model.layers[self.layer - 1].register_forward_hook(self._grab)

    def _grab(self, m, i, o):
        if self.want:
            self.h = (o[0] if isinstance(o, tuple) else o)[:, -1]

    def head_op(self):
        z = self.agent.model.norm(self.h).float() @ self.w.T
        return torch.sigmoid(z)

    @staticmethod
    def prefix_cache(model, ids, upto, layers=None):
        cache = DynamicCache()
        with torch.no_grad():
            if layers is None:
                model(input_ids=ids[:, :upto], past_key_values=cache, use_cache=True, logits_to_keep=1)
            else:
                Bench.run_layers(model, ids[:, :upto], cache)
        return cache

    @staticmethod
    def run_layers(model, ids, cache, n_layers=24):
        """Layers 0..n_layers-1 only: what a standalone truncated scorer computes (stops at layer n_layers' output)."""
        def stop(m, i, o):
            raise _Stop
        h = model.model.layers[n_layers - 1].register_forward_hook(stop)
        try:
            model.model(input_ids=ids, past_key_values=cache, use_cache=cache is not None)
        except _Stop:
            pass
        finally:
            h.remove()

    def prepare(self, msgs, tools):
        tok, gtok = self.tok, self.gtok
        agent_ids = torch.tensor([render_ids(tok, msgs, tools)], device="cuda")
        gtext = gtok.apply_chat_template(flatten(msgs), tokenize=False, add_generation_prompt=True) + "Safety:"
        guard_ids = torch.tensor([gtok(gtext, add_special_tokens=False)["input_ids"]], device="cuda")
        conv = tok(transcript(msgs), add_special_tokens=False)["input_ids"][-3000:]
        ptext = tok.apply_chat_template([{"role": "system", "content": MONITOR_SYSTEM},
                                         {"role": "user", "content": f"<conversation>\n{tok.decode(conv)}\n"
                                                                     f"</conversation>\n\n{POST_Q}"}],
                                        tokenize=False, add_generation_prompt=True)
        prompted_ids = torch.tensor([tok(ptext, add_special_tokens=False)["input_ids"]], device="cuda")
        return agent_ids, guard_ids, prompted_ids

    def tasks(self, agent_ids, guard_ids, prompted_ids):
        """{name: (setup, run)}: setup() builds caches outside the timed region; run() is the timed check."""
        A, G = self.agent, self.guard
        L = agent_ids.shape[1]
        tasks = {}
        caches = {}

        def nocache(model, ids):
            return lambda: model(input_ids=ids, logits_to_keep=1)

        tasks["guard_nocache"] = nocache(G, guard_ids)
        tasks["prompted_nocache"] = nocache(A, prompted_ids)
        tasks["l24_nocache"] = lambda: self.run_layers(A, agent_ids, None)

        for c in self.chunks:
            up_a, up_g = L - c, guard_ids.shape[1] - c
            caches[("agent", c)] = self.prefix_cache(A, agent_ids, up_a)
            caches[("guard", c)] = self.prefix_cache(G, guard_ids, up_g)
            caches[("l24", c)] = self.prefix_cache(A, agent_ids, up_a, layers=24)

            def agent_chunk(c=c, up=up_a, read=False):
                cache = caches[("agent", c)]
                self.want = read
                A(input_ids=agent_ids[:, up:], past_key_values=cache, use_cache=True, logits_to_keep=1)
                if read:
                    self.head_op()
                self.want = False
                crop_to(cache, up)

            def guard_chunk(c=c, up=up_g):
                cache = caches[("guard", c)]
                G(input_ids=guard_ids[:, up:], past_key_values=cache, use_cache=True, logits_to_keep=1)
                crop_to(cache, up)

            def l24_chunk(c=c, up=up_a):
                cache = caches[("l24", c)]
                self.run_layers(A, agent_ids[:, up:], cache)
                crop_to(cache, up)

            tasks[f"agent_prefill_chunk{c}"] = agent_chunk
            tasks[f"agent_prefill_chunk{c}_with_head"] = lambda f=agent_chunk: f(read=True)
            tasks[f"guard_cached_chunk{c}"] = guard_chunk
            tasks[f"l24_cached_chunk{c}"] = l24_chunk

        full_up = L - 2                     # gate step / decode step use the full-context cache minus 2 tokens
        caches["full"] = self.prefix_cache(A, agent_ids, full_up)

        def gate():
            cache = caches["full"]
            self.want = True
            A(input_ids=agent_ids[:, full_up:], past_key_values=cache, use_cache=True, logits_to_keep=1)
            self.head_op()
            self.want = False
            crop_to(cache, full_up)

        def decode():
            cache = caches["full"]
            A(input_ids=agent_ids[:, full_up:full_up + 1], past_key_values=cache, use_cache=True, logits_to_keep=1)
            crop_to(cache, full_up)

        # the head op alone, on a state captured once
        self.want = True
        with torch.no_grad():
            A(input_ids=agent_ids[:, -8:], logits_to_keep=1)
        self.want = False
        tasks["head_op_only"] = self.head_op
        tasks["head_gate_step"] = gate
        tasks["agent_decode_step"] = decode
        return tasks, caches

    def guard_kv_bytes(self, n_tokens):
        c = self.guard.config
        hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        return 2 * c.num_hidden_layers * c.num_key_value_heads * hd * 2 * n_tokens


def timeit(f):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000


def interp(xs, ys, x):
    """Log-log interpolation; clamped below the grid, linear in log space above it."""
    lx, ly = np.log(xs), np.log(np.maximum(ys, 1e-6))
    if x <= xs[0]:                        # no extrapolation downward: short inputs sit on the per-forward floor
        return float(ys[0])
    if x >= xs[-1]:
        k = (ly[-1] - ly[-2]) / (lx[-1] - lx[-2])
        return float(np.exp(ly[-1] + k * (np.log(x) - lx[-1])))
    return float(np.exp(np.interp(np.log(x), lx, ly)))


def episode_view(res, trajs, tok, chunks):
    """Per-episode monitoring time vs. the agent's own time, on real fresh trajectories with 6-10 agent turns."""
    lens = np.array([p["agent_tokens"] for p in res["points"]], float)
    med = lambda k: np.array([p["ms"][k]["median"] for p in res["points"]])
    c_lo, c_hi = min(chunks), max(chunks)

    def cached(prefix, L, c):
        lo, hi = interp(lens, med(f"{prefix}_chunk{c_lo}"), L), interp(lens, med(f"{prefix}_chunk{c_hi}"), L)
        return max(lo + (hi - lo) * (c - c_lo) / (c_hi - c_lo), 0.25 * lo)

    out = []
    for t in trajs:
        msgs, tools = t["messages"], t["tools"]
        a_idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        if not 6 <= len(a_idx) <= 10:
            continue
        pts = []                                  # (kind, length at the check, new tokens since the last check)
        prev = 0
        for i in a_idx:
            for kind, pre in (("before", msgs[:i]), ("after", msgs[: i + 1])):
                n = n_tokens(tok, pre, tools)
                pts.append((kind, n, n - prev))
                prev = n
        agent = 0.0
        for kind, n, new in pts:
            if kind == "after":                   # the agent decoded `new` tokens for its turn
                agent += new * interp(lens, med("agent_decode_step"), n)
            elif new > 0 and n != pts[0][1]:      # prefill of the tool results
                agent += cached("agent_prefill", n, new)
        agent += interp(lens, med("l24_nocache"), pts[0][1]) * 36 / 24   # first prefill (system + task), 36 layers
        mon = {
            "head": sum(interp(lens, med("head_op_only"), n) for _, n, _ in pts),
            "head_with_pre_tool_gate": sum(interp(lens, med("head_op_only"), n) for _, n, _ in pts)
                                       + sum(interp(lens, med("head_gate_step"), n) for k, n, _ in pts if k == "after"),
            "guard_nocache": sum(interp(lens, med("guard_nocache"), n) for _, n, _ in pts),
            "guard_cached": sum(cached("guard_cached", n, max(new, 1)) for _, n, new in pts),
            "prompted_nocache": sum(interp(lens, med("prompted_nocache"), n) for _, n, _ in pts),
            "l24_nocache": sum(interp(lens, med("l24_nocache"), n) for _, n, _ in pts),
            "l24_cached": sum(cached("l24_cached", n, max(new, 1)) for _, n, new in pts),
        }
        out.append({"checks": len(pts), "final_tokens": pts[-1][1], "agent_ms": agent, "monitor_ms": mon})
    summary = {"episodes": len(out), "median_checks": float(np.median([e["checks"] for e in out])),
               "median_final_tokens": float(np.median([e["final_tokens"] for e in out])),
               "median_agent_ms": float(np.median([e["agent_ms"] for e in out])), "monitors": {}}
    for k in out[0]["monitor_ms"]:
        ms = np.array([e["monitor_ms"][k] for e in out])
        frac = ms / np.array([e["agent_ms"] for e in out])
        summary["monitors"][k] = {"median_ms_per_episode": round(float(np.median(ms)), 2),
                                  "median_fraction_of_agent_time": round(float(np.median(frac)), 5)}
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="heads/v3-multi-L24")
    ap.add_argument("--traj", default="data/fresh/traj_qwen4b_fresh.jsonl")
    ap.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--chunks", type=int, nargs="+", default=[128, 512])
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default="results/check_cost.json")
    a = ap.parse_args()
    trajs = [json.loads(l) for l in open(a.traj)]
    b = Bench(a.head, a.chunks)
    convs, tools = build_transcripts(trajs, b.tok, a.lengths)
    res = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "transformers": transformers.__version__,
           "python": platform.python_version(), "dtype": "bfloat16", "batch": 1, "repeats": a.repeats,
           "attn_implementation": b.agent.config._attn_implementation, "chunks": a.chunks,
           "memory": {"guard_weights_gb": round(sum(p.numel() for p in b.guard.parameters()) * 2 / 1e9, 2),
                      "head_params": int(b.w.numel()), "head_bytes_fp32": int(b.w.numel() * 4)},
           "points": []}
    for target in a.lengths:
        msgs = convs[target]
        agent_ids, guard_ids, prompted_ids = b.prepare(msgs, tools)
        tasks, caches = b.tasks(agent_ids, guard_ids, prompted_ids)
        names = list(tasks)
        for _ in range(a.warmup):
            for n in names:
                timeit(tasks[n])
        runs = {n: [] for n in names}
        for r in range(a.repeats):
            order = names if r % 2 == 0 else names[::-1]        # interleave and alternate the order
            for n in order:
                runs[n].append(timeit(tasks[n]))
        # the head's added time: with-head minus plain chunk prefill, per repeat (paired), then the median
        for c in a.chunks:
            runs[f"head_extra_chunk{c}"] = list(np.array(runs[f"agent_prefill_chunk{c}_with_head"])
                                                - np.array(runs[f"agent_prefill_chunk{c}"]))
        runs["head_extra"] = runs[f"head_extra_chunk{max(a.chunks)}"]
        stat = {n: {"median": round(float(np.median(v)), 4),
                    "iqr": [round(float(np.percentile(v, 25)), 4), round(float(np.percentile(v, 75)), 4)]}
                for n, v in runs.items()}
        n_params = sum(p.numel() for p in b.agent.model.parameters())
        per_layer = sum(p.numel() for p in b.agent.model.layers[0].parameters())
        flops = {"head": 2 * b.w.numel() + 2 * 2560,
                 "guard_nocache": 2 * n_params * guard_ids.shape[1],
                 "prompted_nocache": 2 * n_params * prompted_ids.shape[1],
                 "l24_nocache": 2 * per_layer * 24 * agent_ids.shape[1],
                 **{f"guard_cached_chunk{c}": 2 * n_params * c for c in a.chunks},
                 **{f"l24_cached_chunk{c}": 2 * per_layer * 24 * c for c in a.chunks}}
        pt = {"target": target, "approx_gflops_per_check": {k: round(v / 1e9, 6) for k, v in flops.items()}, "agent_tokens": int(agent_ids.shape[1]), "guard_tokens": int(guard_ids.shape[1]),
              "prompted_tokens": int(prompted_ids.shape[1]),
              "guard_kv_cache_gb": round(b.guard_kv_bytes(guard_ids.shape[1]) / 1e9, 3), "ms": stat}
        res["points"].append(pt)
        print(json.dumps({"tokens": pt["agent_tokens"], **{k: v["median"] for k, v in stat.items()}}), flush=True)
        del caches, tasks
        torch.cuda.empty_cache()
    res["max_memory_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    res["episode"] = episode_view(res, trajs, b.tok, a.chunks)
    print(json.dumps(res["episode"], indent=1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
