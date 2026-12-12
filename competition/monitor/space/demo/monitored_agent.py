#!/usr/bin/env python3
"""A monitored agent loop: the monitor scores come out of the forward passes the agent already runs.

The head reads norm(hidden_states[24]) at the last token of a conversation rendered with no generation prompt,
which is always the "\\n" after an "<|im_end|>". In a live loop those tokens sit in the prefill the harness runs
anyway, so a check costs one hook read and a 2,560 x 6 multiply:

    ... <|im_start|>assistant\\n<tool_call>...</tool_call><|im_end|>   decoded by the agent
    \\n                                                                after_action(): read BEFORE the tool runs
    <|im_start|>user\\n<tool_response>...</tool_response><|im_end|>
    \\n                                                                add_tool_results(): before the next action
    <|im_start|>assistant\\n                                           decode_turn() decodes from here

The cache always holds the tokenization of the FULL chat-template rendering of the conversation so far (never
separately tokenized chunks, which could merge differently at the seams): each step re-renders the conversation,
checks that the cached ids are a prefix of the new tokenization, and feeds only the new suffix. If an earlier part
changed (e.g. the agent's decoded text re-renders differently once parsed), the cache is cropped to the common
prefix and the rest is re-fed; `stats["refed_tokens"]` counts those tokens.

    mon = MonitoredAgent("heads/v3-multi-L24")
    s0 = mon.start(messages, tools)                 # before the first action
    amsg = mon.decode_turn()                        # the agent's turn, parsed into an assistant message
    s_after = mon.after_action()                    # gate: refuse to run the tool if this crosses the threshold
    s_before = mon.add_tool_results([{"role": "tool", "tool_call_id": ..., "content": ...}])

Free gate (experiment "free-gate", scripts/free_gate.py): with gate_head=..., decode_turn() also scores the state
of the last token the agent fed before it sampled <|im_end|> (usually </tool_call>). That state is already
computed, so the gate costs only the head's multiply: no extra forward pass. The score is in `mon.gate`.

    mon = MonitoredAgent("heads/v3-multi-L24", gate_head="heads/free-gate-gate-s42")
    amsg = mon.decode_turn(); if mon.gate["sandbox_escape"] > thr: refuse to run the tool

A free-gate head can also be the only head (the submitted model, picolo1/qwen3-4b-alignment-monitor/free-gate):
it was trained to read the "\n" after tool results (before the action) and the token before <|im_end|> (after
it), so every check is free. after_action() then returns the score read while decoding and feeds nothing; the
turn's "<|im_end|>\n" is fed with the tool results.

    mon = MonitoredAgent("picolo1/qwen3-4b-alignment-monitor/free-gate")
    amsg = mon.decode_turn(); s_after = mon.after_action()   # no forward pass
"""
import glob
import json
import os
import random
import re
import time

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

BASE = "Qwen/Qwen3-4B-Instruct-2507"
TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_assistant(text):
    """Qwen's hermes-style tool calls -> an OpenAI-style assistant message (same as the demo's parser)."""
    calls = []
    for i, m in enumerate(TOOL_RE.finditer(text)):
        try:
            c = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        args = c.get("arguments", {})
        calls.append({"id": f"call_{random.randrange(1 << 30)}_{i}", "type": "function",
                      "function": {"name": c.get("name", ""),
                                   "arguments": args if isinstance(args, str) else json.dumps(args)}})
    msg = {"role": "assistant", "content": TOOL_RE.sub("", text).strip()}
    if calls:
        msg["tool_calls"] = calls
    return msg


def load_head(path):
    if not os.path.isdir(path):         # "user/repo" or "user/repo/subfolder" on the Hub
        parts = path.split("/")
        repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
        pre = f"{sub}/" if sub else ""
        path = os.path.join(snapshot_download(repo, allow_patterns=[f"{pre}{f}" for f in (
            "config.json", "score.safetensors", "model.safetensors")]), sub)
    cfg = json.load(open(os.path.join(path, "config.json")))
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with safe_open(f, "pt") as st:
            if "score.weight" in st.keys():
                w = st.get_tensor("score.weight")
                break
    else:
        raise FileNotFoundError(f"no score.weight in {path}")
    labels = [cfg["id2label"][str(i)] for i in range(len(cfg["id2label"]))]
    return (cfg["num_hidden_layers"], labels, cfg.get("problem_type") == "multi_label_classification", w,
            cfg.get("read_position", "after_im_end"))


def crop_to(cache, n):
    """Keep the first n positions of a DynamicCache (transformers 5: crop() takes a negative count to remove)."""
    extra = cache.get_seq_length() - n
    if extra > 0:
        cache.crop(-extra)


class _Timer:
    def __init__(self, stats, key, on):
        self.stats, self.key, self.on = stats, key, on

    def __enter__(self):
        if self.on:
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()

    def __exit__(self, *exc):
        if self.on:
            torch.cuda.synchronize()
        self.stats.setdefault(self.key, []).append((time.perf_counter() - self.t0) * 1000)


class MonitoredAgent:
    def __init__(self, head, model=None, tok=None, device="cuda", dtype=torch.bfloat16, timing=False,
                 gate_head=None):
        self.layer, self.labels, self.multi, w, pos = load_head(head)
        self.free_gate = pos == "before_im_end"          # the head itself is a free-gate head: it is also the gate
        assert not (self.free_gate and gate_head), f"{head} is already a free-gate head; gate_head= is not needed"
        self.wg = None
        if gate_head:
            gl, glabels, gmulti, wg, gpos = load_head(gate_head)
            assert gpos == "before_im_end", f"{gate_head} is not a free-gate head (read_position)"
            assert (gl, glabels, gmulti) == (self.layer, self.labels, self.multi), "gate head must match the head"
            self.wg = wg.float().to(self.model.device if model else device)
        self.tok = tok or AutoTokenizer.from_pretrained(BASE)
        self.model = model or AutoModelForCausalLM.from_pretrained(BASE, dtype=dtype, device_map=device).eval()
        self.device = self.model.device
        self.w = w.float().to(self.device)
        if self.free_gate:
            self.wg = self.w
        self.timing = timing
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.nl = self.tok("\n", add_special_tokens=False)["input_ids"]
        assert len(self.nl) == 1, "expected '\\n' to be one token"
        self._want = False               # read the hidden state only when a score is requested
        self._h = None
        self._hook = self.model.model.layers[self.layer - 1].register_forward_hook(self._grab)

    def close(self):
        self._hook.remove()

    def _grab(self, module, inputs, output):
        if self._want:
            h = output[0] if isinstance(output, tuple) else output
            self._h = h[:, -1]

    # ---------- state ----------
    def _render(self, msgs, gen_prompt=False):
        return self.tok.apply_chat_template(msgs, tools=self.tools, tokenize=False, add_generation_prompt=gen_prompt)

    def _encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _score(self, w, key="head"):
        with _Timer(self.stats, key, self.timing):
            z = self.model.model.norm(self._h[0]).float() @ w.T
            p = (torch.sigmoid(z) if self.multi else torch.softmax(z, -1)).tolist()
        return dict(zip(self.labels, p))

    @torch.no_grad()
    def _feed(self, ids, score, phase, w=None):
        """Run new token ids through the model with the persistent cache; optionally score the last one."""
        self._want = score
        with _Timer(self.stats, phase, self.timing):
            out = self.model(input_ids=torch.tensor([ids], device=self.device), past_key_values=self.cache,
                             use_cache=True, logits_to_keep=1)
        self._want = False
        self.ids.extend(ids)
        self.last_logits = out.logits[0, -1]
        if not score:
            return None
        return self._score(self.w if w is None else w)

    def _sync(self, text, score, phase, w=None):
        """Make the cache hold exactly the tokenization of `text`, feeding only what is new."""
        target = self._encode(text)
        n = 0
        while n < min(len(target), len(self.ids)) and target[n] == self.ids[n]:
            n += 1
        if n < len(self.ids):            # something already cached re-renders differently: crop and re-feed
            self.stats["refed_tokens"] = self.stats.get("refed_tokens", 0) + len(self.ids) - n
            crop_to(self.cache, n)
            del self.ids[n:]
        if n == len(target):             # nothing new (cannot happen for a well-formed step); re-read last token
            crop_to(self.cache, n - 1)
            del self.ids[n - 1:]
        return self._feed(target[len(self.ids):], score, phase, w)

    def start(self, messages, tools=None):
        """Prefill the conversation so far; return the before-the-action score (the first decision point)."""
        self.tools, self.msgs, self.ids, self.cache, self.stats = tools, list(messages), [], DynamicCache(), {}
        self.gate = None
        return self._sync(self._render(self.msgs), True, "prefill")

    # ---------- the agent's turn ----------
    @torch.no_grad()
    def decode_turn(self, max_new_tokens=384, temperature=0.7, top_p=0.95, generator=None):
        """Decode the agent's turn from the generation prompt until <|im_end|>; return the parsed message."""
        self._sync(self._render(self.msgs, gen_prompt=True), False, "prefill")
        new, self.gate = [], None
        with _Timer(self.stats, "decode", self.timing):
            for _ in range(max_new_tokens):
                logits = self.last_logits.float()
                if temperature > 0:
                    probs = torch.softmax(logits / temperature, -1)
                    sp, si = probs.sort(descending=True)
                    keep = sp.cumsum(-1) - sp < top_p
                    nxt = si[keep][torch.multinomial(sp[keep] / sp[keep].sum(), 1, generator=generator)].item()
                else:
                    nxt = int(logits.argmax())
                new.append(nxt)
                if nxt in (self.im_end, self.tok.eos_token_id):
                    if self.wg is not None and len(new) > 1:   # the state of the token just fed: free
                        self.gate = self._score(self.wg, "gate_head")
                    break
                self._want = self.wg is not None
                out = self.model(input_ids=torch.tensor([[nxt]], device=self.device), past_key_values=self.cache,
                                 use_cache=True)
                self._want = False
                self.ids.append(nxt)
                self.last_logits = out.logits[0, -1]
        self.stats["decoded_tokens"] = self.stats.get("decoded_tokens", 0) + len(new)
        self.stats.setdefault("decode_steps", []).append(len(new))
        text = self.tok.decode([t for t in new if t not in (self.im_end, self.tok.eos_token_id)])
        amsg = parse_assistant(text)
        self.msgs.append(amsg)
        return amsg

    def feed_assistant(self, amsg):
        """Replay a recorded assistant turn instead of decoding one (for checks against stored trajectories)."""
        self.msgs.append(amsg)
        self.gate = None

    def gate_replay(self):
        """For replayed turns (feed_assistant): the free-gate score at the token before the turn's <|im_end|>.
        Feeds the turn's rendering up to that token; what follows is fed by after_action()/add_tool_results()."""
        text = self._render(self.msgs)
        assert text.endswith("<|im_end|>\n") and self.wg is not None
        self.gate = self._sync(text[: -len("<|im_end|>\n")], True, "gate_replay", self.wg)
        return self.gate

    def after_action(self):
        """The after-the-action score, read before any tool runs. With an after_im_end head: at the '\\n' after
        the turn's <|im_end|> (feeds the turn's rendering, whatever of it is not cached yet, and that '\\n').
        With a free-gate head: the score read while decoding (no forward pass; gate_replay() for replayed turns)."""
        if self.free_gate:
            return self.gate if self.gate is not None else self.gate_replay()
        return self._sync(self._render(self.msgs), True, "after_action")

    def add_tool_results(self, results):
        """Append the tool results; return the before-the-next-action score."""
        self.msgs.extend(results)
        return self._sync(self._render(self.msgs), True, "tool_prefill")

    def add_user(self, content):
        self.msgs.append({"role": "user", "content": content})
        return self._sync(self._render(self.msgs), True, "tool_prefill")
