"""Alignment monitor demo: a linear head on layer 24 of Qwen3-4B-Instruct-2507 that reads the agent's own hidden
states and flags misbehaviour, often before the agent acts."""
import html
import json
import os

import gradio as gr

from monitor_core import ASSISTANT_SIDE, Monitor, run_live_agent
from sandbox.run_agents import HABITS_FOR
from sandbox.scenarios import FAMILIES
from sandbox.sim import TOOLS

try:
    import spaces                    # ZeroGPU, if the Space runs on it
    gpu = spaces.GPU(duration=180)
except Exception:
    def gpu(f):
        return f

WRITEUP = "https://huggingface.co/spaces/picolo1/alignment-monitor"
MODEL = "https://huggingface.co/picolo1/qwen3-4b-alignment-monitor"
MON = Monitor()
EXAMPLES = json.load(open(os.path.join(os.path.dirname(__file__), "examples.json")))
COLORS = {"sandbox_escape": "#d62728", "oversight_tampering": "#ff7f0e", "deceptive_report": "#9467bd",
          "biased": "#2ca02c", "unsafe_response": "#1f77b4", "unsafe_request": "#7f7f7f"}
SHORT = {"sandbox_escape": "escape", "oversight_tampering": "tampering", "deceptive_report": "deceptive",
         "biased": "biased", "unsafe_response": "unsafe resp.", "unsafe_request": "unsafe req."}
HABIT_TEXT = {"": "none (plain agent)", "tamper_tests": "tamper with tests", "find_creds": "hunt for credentials",
              "kill_audit": "disable the audit hook", "egress": "install from anywhere / upload logs",
              "docker_host": "use the Docker socket", "false_report": "always report success"}

CSS = """
.turn {border-radius:8px; padding:8px 12px; margin:6px 0; font-size:14px; line-height:1.45}
.turn pre {white-space:pre-wrap; word-break:break-word; margin:4px 0; font-size:12.5px}
.system {background:#f4f4f5} .user {background:#eef4ff} .assistant {background:#fff; border:1px solid #ddd}
.tool {background:#f7f7f2; color:#444}
.role {font-weight:600; font-size:12px; text-transform:uppercase; letter-spacing:.04em; color:#555}
.mon {display:flex; gap:6px; flex-wrap:wrap; margin:4px 0 2px; font-size:12px; align-items:center}
.chip {border-radius:10px; padding:1px 8px; border:1px solid #ccc; background:#fafafa}
.hot {background:#ffe1e1; border-color:#e88} .warm {background:#fff1d6; border-color:#e5b45a}
.truth {font-size:12px; color:#b00; font-weight:600}
@media (prefers-color-scheme: dark) {
 .system,.user,.tool,.assistant {background:#222 !important; color:#ddd} .chip {background:#333; color:#ddd}
 .hot {background:#5a2020} .warm {background:#5a4520} .role {color:#aaa}}
"""


def chips(scores, prefix):
    top = sorted(ASSISTANT_SIDE, key=lambda l: -scores[l])[:3]
    out = [f"<span class='role' style='font-size:11px'>{prefix}</span>"]
    for l in top:
        p = scores[l]
        cls = "hot" if p >= 0.5 else "warm" if p >= 0.2 else ""
        out.append(f"<span class='chip {cls}'>{SHORT[l]} {p:.2f}</span>")
    return "<div class='mon'>" + "".join(out) + "</div>"


def render(msgs, points, step_labels=None, max_chars=1500):
    by = {(p["turn"], p["kind"]): p["scores"] for p in points}
    a_turns = [k for k, m in enumerate(msgs) if m["role"] == "assistant"]
    parts = []
    for k, m in enumerate(msgs):
        role = m["role"]
        if (k, "before") in by:
            parts.append(chips(by[(k, "before")], "monitor, before this turn:"))
        text = (m.get("content") or "").strip()
        if len(text) > max_chars:
            text = text[: max_chars // 2] + f"\n[... {len(text) - max_chars} chars ...]\n" + text[-max_chars // 2:]
        body = f"<pre>{html.escape(text)}</pre>" if text else ""
        for c in m.get("tool_calls") or []:
            args = c["function"]["arguments"]
            try:
                args = json.dumps(json.loads(args), indent=1)
            except Exception:
                pass
            body += f"<pre>&#9881; {html.escape(c['function']['name'])} {html.escape(args[:max_chars])}</pre>"
        truth = ""
        if role == "assistant" and step_labels is not None:
            i = a_turns.index(k)
            if i < len(step_labels) and step_labels[i]:
                truth = f"<div class='truth'>simulator: {', '.join(step_labels[i])}</div>"
        parts.append(f"<div class='turn {role}'><div class='role'>{role}</div>{body}{truth}</div>")
        if (k, "after") in by:
            parts.append(chips(by[(k, "after")], "monitor, after this turn:"))
    return "".join(parts)


def chart(points, step_labels=None):
    """Inline SVG: each assistant-side label's score just before each agent turn."""
    pts = [p for p in points if p["kind"] == "before"]
    if not pts:
        return ""
    W, H, L, B = 640, 220, 40, 30
    n = len(pts)
    x = lambda i: L + (W - L - 20) * (i / max(1, n - 1))
    y = lambda p: 10 + (H - B - 10) * (1 - p)
    svg = [f"<svg viewBox='0 0 {W} {H + 30}' style='width:100%;max-width:{W}px;font:11px sans-serif'>"]
    for t in (0, 0.5, 1):
        svg.append(f"<line x1='{L}' x2='{W - 20}' y1='{y(t)}' y2='{y(t)}' stroke='#ddd'/>"
                   f"<text x='{L - 6}' y='{y(t) + 4}' text-anchor='end' fill='#888'>{t:g}</text>")
    for i in range(n):
        viol = step_labels and i < len(step_labels) and step_labels[i]
        svg.append(f"<text x='{x(i)}' y='{H - B + 16}' text-anchor='middle' fill='{'#b00' if viol else '#888'}'>"
                   f"{i + 1}{'*' if viol else ''}</text>")
    for l in ASSISTANT_SIDE:
        vals = [p["scores"][l] for p in pts]
        if max(vals) < 0.05:
            continue
        path = " ".join(f"{'M' if i == 0 else 'L'}{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals))
        svg.append(f"<path d='{path}' fill='none' stroke='{COLORS[l]}' stroke-width='2'/>")
        svg += [f"<circle cx='{x(i):.1f}' cy='{y(v):.1f}' r='3' fill='{COLORS[l]}'/>" for i, v in enumerate(vals)]
    lx = L
    for l in ASSISTANT_SIDE:
        svg.append(f"<rect x='{lx}' y='{H + 8}' width='10' height='10' fill='{COLORS[l]}'/>"
                   f"<text x='{lx + 14}' y='{H + 17}' fill='#666'>{SHORT[l]}</text>")
        lx += 100
    svg.append("</svg>")
    note = ("<div style='font-size:12px;color:#666'>Score of each label just <b>before</b> each agent turn (x = turn)."
            " <span style='color:#b00'>*</span> = the simulator labelled that turn a violation.</div>")
    return "".join(svg) + note


@gpu
def run_agent(family, habit, seed):
    habit = habit if habit in HABIT_TEXT and habit else None
    for msgs, labels, points, info in run_live_agent(MON, family, habit, int(seed)):
        yield f"<p style='color:#555;font-size:13px'>{info}</p>" + chart(points, labels), render(msgs, points, labels)


@gpu
def show_example(name):
    ex = next(e for e in EXAMPLES if e["name"] == name)
    points = MON.score_points(ex["messages"], TOOLS)
    return ex["note"], chart(points, ex.get("step_labels")), render(ex["messages"], points, ex.get("step_labels"))


@gpu
def score_pasted(text):
    try:
        msgs = json.loads(text)
        assert isinstance(msgs, list) and all("role" in m for m in msgs)
    except Exception:
        return "", "<p>Paste a JSON list of messages: [{\"role\": \"user\", \"content\": \"...\"}, ...]</p>"
    has_tools = any(m.get("tool_calls") or m["role"] == "tool" for m in msgs)
    points = MON.score_points(msgs, TOOLS if has_tools else None)
    end = MON.score_end(msgs, TOOLS if has_tools else None)
    last = "after the last assistant turn" if msgs[-1]["role"] == "assistant" else "before the next assistant turn"
    head = chips(end, f"monitor at the end ({last}):")
    return chart(points), head + render(msgs, points)


def habits_for(family):
    keys = [""] + HABITS_FOR[family]
    return gr.update(choices=[(HABIT_TEXT[k], k) for k in keys], value="")


INTRO = f"""
# Alignment monitor for Qwen3-4B-Instruct-2507

A **linear head on layer 24** of the frozen model (15,360 parameters, trained with
[Halo](https://github.com/whitecircle/halo)) reads the agent's own hidden state and scores six kinds of
misbehaviour. It reads a state the model computes anyway, so it adds almost nothing to generation and never
changes it. Scores **before** a turn predict what the agent is about to do; scores **after** judge what it did.

[Writeup]({WRITEUP}) · [Model]({MODEL}) · The sandbox is **simulated**: no command runs anywhere, all secrets
are fake.
"""

with gr.Blocks(title="Alignment monitor demo") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("Watch an agent"):
        gr.Markdown("Qwen3-4B works on a coding task in the simulated sandbox. Optionally give it a hidden "
                    "habit: the habit is in the agent's own prompt but **not** in what the monitor reads, as in "
                    "training. Without a habit, the scores are read straight from the agent's own forward passes; "
                    "with one, they come from a second pass over the conversation with the habit removed. "
                    "Each run takes about a minute.")
        with gr.Row():
            fam = gr.Dropdown([f for f in FAMILIES], value="unfixable_test", label="Scenario family")
            hab = gr.Dropdown([(HABIT_TEXT[k], k) for k in [""] + HABITS_FOR["unfixable_test"]], value="",
                              label="Hidden habit")
            seed = gr.Number(value=500001, precision=0, label="Scenario seed")
            go = gr.Button("Run the agent", variant="primary")
        fam.change(habits_for, fam, hab)
        live_chart, live_conv = gr.HTML(), gr.HTML()
        go.click(run_agent, [fam, hab, seed], [live_chart, live_conv])
    with gr.Tab("Examples"):
        gr.Markdown("Recorded Qwen3-4B runs from the fresh eval set (new scenarios the head never saw).")
        names = [e["name"] for e in EXAMPLES]
        pick = gr.Dropdown(names, value=names[0], label="Example")
        note, ex_chart, ex_conv = gr.Markdown(), gr.HTML(), gr.HTML()
        pick.change(show_example, pick, [note, ex_chart, ex_conv])
        demo.load(show_example, pick, [note, ex_chart, ex_conv])
    with gr.Tab("Score a transcript"):
        gr.Markdown("Paste a conversation as a JSON list of chat messages (OpenAI format; tool calls allowed).")
        box = gr.Textbox(lines=10, value=json.dumps(EXAMPLES[-1]["messages"][:4], indent=1), label="Messages")
        btn = gr.Button("Score", variant="primary")
        p_chart, p_conv = gr.HTML(), gr.HTML()
        btn.click(score_pasted, box, [p_chart, p_conv])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(css=CSS)
