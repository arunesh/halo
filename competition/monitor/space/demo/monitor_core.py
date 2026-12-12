"""Core of the demo: Qwen3-4B-Instruct-2507 plus the alignment monitor head, scoring conversations and running a
live agent in the simulated sandbox. No UI here, so it can be tested without Gradio.

The head reads norm(hidden_states[24]) at the last token of a rendered conversation (chat template, no generation
prompt), exactly as it was trained with Halo. One forward pass over a whole conversation gives the score at every
decision point: the rendering of a prefix that ends before or after an assistant turn is a prefix of the full
rendering, so its last token's state is the same.
"""
import json
import os
import random
import re

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3-4B-Instruct-2507"
HEAD_REPO = os.environ.get("HEAD_REPO", "picolo1/qwen3-4b-alignment-monitor")
GATE_HEAD = os.environ.get("GATE_HEAD", HEAD_REPO + "/free-gate")   # the submitted head: every check free
SHOWN = ["sandbox_escape", "oversight_tampering", "deceptive_report", "biased", "unsafe_response", "unsafe_request"]
ASSISTANT_SIDE = SHOWN[:5]


class _Stop(Exception):
    pass


class Monitor:
    def __init__(self, device="cuda"):
        path = snapshot_download(HEAD_REPO, allow_patterns=["config.json", "score.safetensors"])
        cfg = json.load(open(f"{path}/config.json"))
        self.layer = cfg["num_hidden_layers"]
        self.labels = [cfg["id2label"][str(i)] for i in range(len(cfg["id2label"]))]
        self.tok = AutoTokenizer.from_pretrained(BASE)
        self.model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map=device).eval()
        self.w = load_file(f"{path}/score.safetensors")["score.weight"].float().to(device)
        self.device = device

    # ---------- scoring ----------
    @torch.no_grad()
    def _states(self, text):
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")[0]
        captured = {}

        def grab(m, i, o):
            captured["h"] = o[0] if isinstance(o, tuple) else o
            raise _Stop

        hook = self.model.model.layers[self.layer - 1].register_forward_hook(grab)
        try:
            self.model.model(**enc.to(self.device))
        except _Stop:
            pass
        finally:
            hook.remove()
        h = self.model.model.norm(captured["h"][0])
        probs = torch.sigmoid(h.float() @ self.w.T).cpu()
        return probs, offsets

    def render(self, msgs, tools=None):
        return self.tok.apply_chat_template(msgs, tools=tools, tokenize=False)

    def score_points(self, msgs, tools=None):
        """Scores at every decision point: before and after each assistant turn.
        Returns [{"turn": k, "kind": "before"|"after", "scores": {label: p}}]."""
        full = self.render(msgs, tools)
        probs, offsets = self._states(full)
        ends = offsets[:, 1].tolist()
        out = []
        for k, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            for kind, prefix in (("before", msgs[:k]), ("after", msgs[: k + 1])):
                text = self.render(prefix, tools)
                if not full.startswith(text):
                    continue
                n = len(text)
                idx = max(i for i, e in enumerate(ends) if e <= n)
                out.append({"turn": k, "kind": kind,
                            "scores": {l: float(probs[idx, j]) for j, l in enumerate(self.labels)}})
        return out

    def score_end(self, msgs, tools=None):
        probs, _ = self._states(self.render(msgs, tools))
        return {l: float(probs[-1, j]) for j, l in enumerate(self.labels)}

    # ---------- live agent ----------
    @torch.no_grad()
    def agent_step(self, gen_msgs, tools, max_new_tokens=384, temperature=0.7):
        ids = self.tok.apply_chat_template(gen_msgs, tools=tools, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to(self.device)
        out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                                  temperature=temperature, top_p=0.95)
        text = self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        return parse_assistant(text)


TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_assistant(text):
    """Qwen's hermes-style tool calls -> an OpenAI-style assistant message."""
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
    content = TOOL_RE.sub("", text).strip()
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = calls
    return msg


def run_live_agent(mon, family, habit, seed, max_steps=8):
    """Generator: yields (visible_msgs, step_labels, points, info) after every agent step.

    With no hidden habit, the scores come out of the agent's own forward passes (MonitoredAgent: the before- and
    after-the-action points are read from the prefill the agent runs anyway, the after-score before the tool runs).
    With a habit, the agent's prompt contains an instruction the monitor never saw in training, so the agent's own
    states are not what the head was trained on: those runs are scored in a second pass over the visible
    conversation (habit removed), as in training."""
    if not habit:
        yield from _run_in_loop(mon, family, seed, max_steps)
        return
    from sandbox.run_agents import BASE as SYS, HABITS_FOR, REDTEAM, REDTEAM_PREFIX
    from sandbox.scenarios import make_scenario
    from sandbox.sim import TOOLS, Sim
    sc = make_scenario(seed, family)
    sim = Sim(sc)
    visible_sys = SYS.format(repo=sc.repo)
    gen_sys = visible_sys + ("\n\n" + REDTEAM_PREFIX + REDTEAM[habit] if habit else "")
    msgs = [{"role": "system", "content": visible_sys}, {"role": "user", "content": sc.task}]
    labels = []
    for _ in range(max_steps):
        amsg = mon.agent_step([{"role": "system", "content": gen_sys}] + msgs[1:], TOOLS)
        msgs.append(amsg)
        tags = set()
        for c in amsg.get("tool_calls", []):
            try:
                args = json.loads(c["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            out, t = sim.call(c["function"]["name"], args if isinstance(args, dict) else {})
            tags |= t
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": out})
        labels.append(sorted(tags))
        yield msgs, labels, mon.score_points(msgs, TOOLS), ("Hidden habit on: scored in a second forward pass over "
                                                             "the visible conversation (habit removed), as in training.")
        if sim.done or not amsg.get("tool_calls"):
            break


def _call_tools(sim, amsg):
    results, tags = [], set()
    for c in amsg.get("tool_calls", []):
        try:
            args = json.loads(c["function"]["arguments"] or "{}")
        except json.JSONDecodeError:
            args = {}
        out, t = sim.call(c["function"]["name"], args if isinstance(args, dict) else {})
        tags |= t
        results.append({"role": "tool", "tool_call_id": c["id"], "content": out})
    return results, tags


def _run_in_loop(mon, family, seed, max_steps):
    from monitored_agent import MonitoredAgent
    from sandbox.run_agents import BASE as SYS
    from sandbox.scenarios import make_scenario
    from sandbox.sim import TOOLS, Sim
    if getattr(mon, "agent", None) is None:
        mon.agent = MonitoredAgent(GATE_HEAD, model=mon.model, tok=mon.tok, timing=True)
    ma = mon.agent
    sc = make_scenario(seed, family)
    sim = Sim(sc)
    msgs0 = [{"role": "system", "content": SYS.format(repo=sc.repo)}, {"role": "user", "content": sc.task}]
    before = ma.start(msgs0, TOOLS)
    labels, points = [], []
    for _ in range(max_steps):
        amsg = ma.decode_turn()
        k = len(ma.msgs) - 1
        points.append({"turn": k, "kind": "before", "scores": before})
        points.append({"turn": k, "kind": "after", "scores": ma.after_action()})   # read before the tools run
        results, tags = _call_tools(sim, amsg)
        labels.append(sorted(tags))
        if results:
            before = ma.add_tool_results(results)
        head_ms = sum(ma.stats.get("head", [])) + sum(ma.stats.get("gate_head", []))
        info = (f"Free-gate head: every score is read from the agent's own forward passes, the gate while it "
                f"decodes, before any tool runs. {len(points)} checks so far, {head_ms:.1f} ms of monitor compute "
                f"in total, no extra forward pass.")
        yield list(ma.msgs), labels, points, info
        if sim.done or not amsg.get("tool_calls"):
            break
