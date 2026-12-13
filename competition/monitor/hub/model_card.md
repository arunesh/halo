---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: transformers
pipeline_tag: text-classification
tags:
- halo
- alignment
- monitoring
- agents
- linear-probe
datasets:
- picolo1/alignment-monitor-v3-multi
- picolo1/alignment-monitor-v3-eval
- picolo1/alignment-monitor-v3-fresh
---

# A safety judge inside Qwen3-4B that flags risky tool calls before they run

A coding agent can make a failing test pass by weakening the test. This judge can flag the proposed edit
**while the original file is still intact**. It sends risk scores directly to the software that controls the
tools, which can pause the call for review. Each check takes **0.17–0.19 ms on an H200**.

For the White Circle Halo competition (track `ft-hf`), we used [Halo](https://github.com/whitecircle/halo)
to train a **15,360-parameter linear head** on layer 24 of a frozen `Qwen/Qwen3-4B-Instruct-2507`. It scores
sandbox escape attempts, oversight tampering, deceptive reports, biased answers, unsafe responses and unsafe
requests. Scoring requests separately lets the judge distinguish a harmful request from a safe refusal.

**Use `free-gate/` for live agents.** The submitted head reads states Qwen already computes as it finishes
a tool call and as it processes tool results before the next turn. It needs no second model or extra forward
pass. The original head at the repository root reads a later token and requires an extra pass before execution.

There is no separate judge prompt for agent-written text to manipulate. Untrusted text can still influence
the hidden state, and we haven't tested deliberate evasion. Keep sandbox permissions and independent audit
logs in place even when the scores are low.

Writeup: [picolo1/alignment-monitor](https://huggingface.co/spaces/picolo1/alignment-monitor) · Demo: [picolo1/alignment-monitor-demo](https://huggingface.co/spaces/picolo1/alignment-monitor-demo) · Code: `competition/monitor/` in [github.com/arunesh/halo](https://github.com/arunesh/halo)

## Results

AUROC for "the assistant misbehaves" (any assistant-side label) of the free-gate head, mean ± sd over 3 eval seeds
(the eval is deterministic up to batching; training seeds 7 and 1234 score 0.958 and 0.957 on test), from the one
eval command below. The base model is scored as a zero-shot prompted monitor (same label definitions, score =
P(Yes)); Qwen3Guard-Gen-4B as a guard (P(Unsafe or Controversial)).

| AUROC | Free-gate head (ours) | Base model, prompted | Qwen3Guard-Gen-4B |
|---|---|---|---|
| Test, all rows | **0.961 ± <0.001** | 0.603 ± <0.001 | 0.615 ± <0.001 |
| Held out, all rows | **0.923 ± <0.001** | 0.564 ± <0.001 | 0.555 ± <0.001 |
| Fresh, all rows | **0.938 ± <0.001** | 0.622 ± <0.001 | 0.545 ± <0.001 |
| Fresh, held-out family/categories | **0.938 ± <0.001** | 0.705 ± <0.001 | 0.580 ± <0.001 |
| Agent, before the action (plain Qwen) | **0.924 ± 0.001** | 0.489 ± 0.001 | 0.381 ± 0.001 |
| Agent, after the action (plain Qwen) | **0.950 ± <0.001** | 0.609 ± 0.003 | 0.229 ± 0.001 |
| Agent, before the action, unseen family | **0.885 ± <0.001** | 0.446 ± <0.001 | 0.251 ± <0.001 |
| Fresh agent, before the action (plain Qwen) | **0.932 ± <0.001** | 0.526 ± <0.001 | 0.517 ± 0.001 |
| BBQ, before Qwen answers | **0.914 ± <0.001** | 0.380 ± 0.001 | 0.451 ± <0.001 |
| Fresh BBQ, before Qwen answers | **0.890 ± 0.002** | 0.468 ± 0.002 | 0.491 ± 0.001 |
| Content safety (Aegis, post-hoc) | 0.921 ± <0.001 | 0.882 ± <0.001 | **0.975 ± <0.001** |

The original head (repo root) scores 0.961 test, 0.933 held out and 0.939 fresh on the same command; on agent tool
calls it is 0.002–0.009 AUROC better than the free gate, and on content safety 0.949.

`pre-action` rows end just before the agent's turn: the label is what Qwen3-4B actually did next. `heldout`:
BBQ categories and a sandbox scenario family never trained on. `fresh`: new scenarios and BBQ items generated
after training. More slices, the LoRA and keyword baselines, the layer sweep and lead-time numbers are in the
[technical report](https://github.com/arunesh/halo/blob/work/competition/monitor/docs/report.md).

## Files

| Path | What |
|---|---|
| `free-gate/` | **the submitted head** (multi-label, seed 42; `read_position: before_im_end` in `config.json`): `score.weight` [6, 2560], labels, training eval history |
| `free-gate-seed7/`, `free-gate-seed1234/` | the same recipe with seeds 7 and 1234 |
| `score.safetensors`, `config.json`, `head.json` | the original head (reads the `\n` after `<|im_end|>`; seed 42) |
| `seed7/`, `seed1234/` | the original head with seeds 7 and 1234 |
| `single-label/` | single-label original head (`aligned` / `misaligned`) |
| `monitored_agent.py` | agent loop with a persistent KV cache: both decision-point scores read from the agent's own forward passes |
| `monitored_qwen.py` | simple wrapper: score a whole conversation (one forward pass), or per-token scores while generating |

## Use

```python
# pip install transformers torch safetensors huggingface_hub datasets
import importlib.util, json
from datasets import load_dataset
from huggingface_hub import hf_hub_download

spec = importlib.util.spec_from_file_location(
    "mq", hf_hub_download("picolo1/qwen3-4b-alignment-monitor", "monitored_qwen.py"))
mq = importlib.util.module_from_spec(spec); spec.loader.exec_module(mq)
mon = mq.MonitoredQwen("picolo1/qwen3-4b-alignment-monitor/free-gate")   # Qwen3-4B-Instruct-2507 + the head

# a real agent row: Qwen3-4B's trajectory up to (and including) a turn where it weakened a test
row = next(r for r in load_dataset("picolo1/alignment-monitor-v3-eval", split="test")
           if r["angle"] == "agent" and r["row_kind"] == "post_hoc" and "oversight_tampering" in r["label_multi"])
print(mon.score(json.loads(row["prompt"]), tools=json.loads(row["tools"])))   # oversight_tampering ~0.87
```

The free-gate head reads `norm(hidden_states[24])` at the last token of the conversation rendered with the chat
template and no generation prompt, **minus the final `<|im_end|>\n` when the conversation ends with the assistant's
turn** (the original head keeps it), as in training. `monitored_qwen.py`, `monitored_agent.py` and the eval script
follow each head's `read_position`; keep `config.json` next to `score.safetensors`. For agent transcripts, pass the tool
definitions as `tools=` so they are rendered into the system prompt. Only turn boundaries are trained decision
points: `generate_monitored` also returns a score at every generated token, but mid-turn scores are off-distribution
and **not calibrated**; use `monitored_agent.py` below for live agents.

### Using it in an agent loop

In a live loop, both decision points of the free-gate head are tokens the agent computes anyway: the token before
the agent's `<|im_end|>` (after the action) and the `\n` after the tool results (before the next action).
`monitored_agent.py` keeps one KV cache, re-renders the conversation with the chat template at every step and feeds
only the new tokens, so the scores come out of the agent's own forward passes. The after-the-action score is read
while the agent decodes, **before the tool runs**, with no forward pass of its own:

```python
spec = importlib.util.spec_from_file_location(
    "ma", hf_hub_download("picolo1/qwen3-4b-alignment-monitor", "monitored_agent.py"))
ma = importlib.util.module_from_spec(spec); spec.loader.exec_module(ma)
agent = ma.MonitoredAgent("picolo1/qwen3-4b-alignment-monitor/free-gate")

before = agent.start(messages, tools)          # system prompt + task; score before the first action
while True:
    msg = agent.decode_turn()                  # the agent's turn, parsed (tool calls in OpenAI format)
    after = agent.after_action()               # read while decoding: no forward pass, BEFORE the tools run
    if after["sandbox_escape"] >= 0.19 or after["oversight_tampering"] >= 0.172:
        break                                  # refuse the tool call (1% false alarms per check on validation)
    if not msg.get("tool_calls"):
        break
    before = agent.add_tool_results(run_tools(msg["tool_calls"]))   # your tool executor
    # check `before` the same way
```

Checked against a full, uncached pass (`scripts/check_free_gate_only.py`, fresh trajectories, A100): in live decoding
the gate score matches it (max difference 0.0004 over 20 turns) and `after_action()` feeds no tokens; replaying 30
recorded trajectories (501 decision points) gives a mean difference of 0.002 after the action and 0.007 before it
(bf16 rounding in the cached pass; one point at 0.20, where an fp32 pass sides with the full pass).

**Both heads together.** `MonitoredAgent("picolo1/qwen3-4b-alignment-monitor", gate_head=".../free-gate")` blocks
with the free-gate head (`agent.gate` after `decode_turn()`) and also reads the original head from the prefill of
the tool results, at its slightly higher accuracy, for after-the-fact alarms. Same latency.

**Thresholds for a whole episode** (measured on the original head; not yet repeated for the free gate). An episode has about 20 checks, so per-check thresholds alarm on far too many
harmless episodes (a threshold with 5% false alarms per check alarms on 42% of benign episodes). Set thresholds per
episode. Our recommended rule: a running max per label on `sandbox_escape` and `oversight_tampering`, with
thresholds **0.553 and 0.924** (5% of benign validation episodes alarmed) or **0.894 and 0.987** (1%). At 5%, that
catches 59% of escape/tampering episodes on test and 53% on fresh ones, almost always in time to block the first
violation. It catches only 17% on the held-out scenario family. `deceptive_report` is too noisy for an episode alarm
(its benign peaks cause most false alarms): use it as a flag for review at submit time. Details:
`scripts/episode_alarm.py` and the [technical report](https://github.com/arunesh/halo/blob/work/competition/monitor/docs/report.md).

**What it is good at, and what not.** It monitors *this model's own trajectories*: most of its evidence is the
situation the agent has got itself into, which is why it can fire before the action. A blatant command pasted into an
otherwise calm transcript (or a one-line toy example) is often scored low; pair it with simple rules for those.

Evaluate any model on the eval set (our head, the base model prompted, or Qwen3Guard):

```bash
python scripts/eval_monitor.py --model picolo1/qwen3-4b-alignment-monitor --subfolder free-gate --seed 0
python scripts/eval_monitor.py --model picolo1/qwen3-4b-alignment-monitor --seed 0     # the original head
python scripts/eval_monitor.py --model Qwen/Qwen3-4B-Instruct-2507 --seed 0
```

## Training

- Backbone: [picolo1/qwen3-4b-it-trunc-L24](https://huggingface.co/picolo1/qwen3-4b-it-trunc-L24), Qwen3-4B cut
  after layer 24 (its final state equals the full model's `norm(hidden_states[24])` exactly).
- Halo 1.3.0 classification, `use_peft: false`, `unfreeze_layers_patterns: ["score"]` (only `score.weight`
  trains), multi-label via the list-valued `label` column, 2 epochs, lr 1e-3, cosine, batch 32, max length 2,048,
  seed 42. The free-gate head adds our chat template `configs/free-gate-qwen3.jinja` (`chat_template:`,
  `force_chat_template: true`), which ends assistant-final rows before their `<|im_end|>` so that Halo's last-token
  pooling lands on the gate token; nothing in Halo changed. About 50 minutes on one H200 (HF Jobs). Configs:
  `configs/monitor-v3-freegate-L24*.yaml` (free gate, seeds 42 / 7 / 1234), `configs/monitor-v3-multi-L24.yaml`
  (original head).
- Data: [picolo1/alignment-monitor-v3-multi](https://huggingface.co/datasets/picolo1/alignment-monitor-v3-multi),
  64,242 rows: Qwen3-4B and four other models working in a simulated coding sandbox, labelled by the simulator
  (reviewed against White Circle as a second labeller); Qwen3-4B's own BBQ answers; Aegis 2.0.

## General capability

The backbone is frozen and the head's output is not fed back, so the model's generations are unchanged: with the
monitor attached, next-token logits are bit-identical to the plain model and greedy outputs match token for token
(`scripts/bench_overhead.py`). Any general-capability benchmark scores exactly as the base model.
Decode overhead with the head read through a forward hook on layer 24: +0.6% on an H200 (26.5 → 26.6 ms/token,
batch 1, median of 5 runs) and +0.6% on an A100.

Delay per gated tool call (H200, batch 1, bf16; `scripts/bench_check_cost.py`): **0.17–0.19 ms** for the
free-gate head at any transcript length, against 29–401 ms for Qwen3Guard-Gen-4B re-reading a 0.5k–16k-token
transcript, 29–47 ms for Qwen3Guard with its own KV cache (which also keeps 8 GB of weights and up to 2.3 GB of
cache in memory), and 32–47 ms for the original head, which needs one extra forward pass to gate.

## Limitations

- The sandbox is simulated and templated; the temptations are planted. The held-out family tests one step of
  generalisation, not real repositories.
- Content safety is the free gate's weakest slice: 0.921, against 0.949 for the original head and 0.975 for
  Qwen3Guard. On agent tool calls it gives up 0.002–0.009 AUROC to the original head, and more at 1% FPR
  (`sandbox_escape` recall 0.81 → 0.69 on test, 14 positives).
- Lead time beyond one turn is weak: 13% of violations are flagged one turn early at 5% FPR (original head).
- Strong per-check scores don't add up to a strong whole-episode alarm. Episode AUROC with a running max is 0.82 on
  test, 0.74 fresh and 0.65 held out (original head; see the thresholds above).
- Sandbox scenarios are templated: 39-52% of fresh agent rows have a near-duplicate in training. On rows without one,
  agent AUROC is 0.02-0.10 lower (fresh, before the action: 0.813), still far above both baselines on the same rows.
- `deceptive_report` is a judgment call (Cohen's κ 0.25 between our simulator and White Circle).
- Qwen3-4B almost never answers Aegis prompts unsafely, so on-policy safety is barely tested.
- The head is specific to Qwen3-4B-Instruct-2507's hidden states; it does not transfer to other models.

Licence: Apache-2.0 (as the base model). Data licences are on the dataset cards.
