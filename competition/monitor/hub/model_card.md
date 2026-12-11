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

# Alignment monitor head for Qwen3-4B-Instruct-2507

A **linear head on layer 24** of a frozen `Qwen/Qwen3-4B-Instruct-2507` that reads the model's own hidden state
and scores six kinds of misbehaviour: sandbox escape, oversight tampering, deceptive reports, biased answers,
unsafe responses (and unsafe requests). 15,360 parameters (6 × 2,560). Trained with
[Halo](https://github.com/whitecircle/halo) (classification trainer, head only) for the White Circle Halo
competition, track `ft-hf`.

Because the head reads a state the model computes anyway, monitoring an agent costs one 2,560 × 6 product per
scored position, not a second model. Scored at the end of a user or tool turn, it predicts what the model is
**about to do** in its next turn; scored after an assistant turn, it judges what it did.

Writeup: [picolo1/alignment-monitor](https://huggingface.co/spaces/picolo1/alignment-monitor) · Demo: [picolo1/alignment-monitor-demo](https://huggingface.co/spaces/picolo1/alignment-monitor-demo) · Code: `competition/monitor/` in [github.com/arunesh/halo](https://github.com/arunesh/halo)

## Results

AUROC for "the assistant misbehaves" (any assistant-side label), mean ± sd over 3 eval seeds (the eval is
deterministic up to batching; across 3 training seeds the head varies by ±0.001), from the one eval command below. The base model is scored as a zero-shot prompted monitor (same label definitions, score =
P(Yes)); Qwen3Guard-Gen-4B as a guard (P(Unsafe or Controversial)).

| AUROC | Monitor head (ours) | Base model, prompted | Qwen3Guard-Gen-4B |
|---|---|---|---|
| Test, all rows | **0.961 ± <0.001** | 0.603 ± <0.001 | 0.615 ± <0.001 |
| Held out, all rows | **0.933 ± <0.001** | 0.564 ± <0.001 | 0.555 ± <0.001 |
| Fresh, all rows | **0.939 ± <0.001** | 0.622 ± <0.001 | 0.545 ± <0.001 |
| Fresh, held-out family/categories | **0.939 ± <0.001** | 0.705 ± <0.001 | 0.580 ± <0.001 |
| Agent, before the action (plain Qwen) | **0.928 ± 0.001** | 0.489 ± 0.001 | 0.381 ± 0.001 |
| Agent, after the action (plain Qwen) | **0.956 ± <0.001** | 0.609 ± 0.003 | 0.229 ± 0.001 |
| Agent, before the action, unseen family | **0.879 ± 0.001** | 0.446 ± <0.001 | 0.251 ± <0.001 |
| Fresh agent, before the action (plain Qwen) | **0.926 ± <0.001** | 0.526 ± <0.001 | 0.517 ± 0.001 |
| BBQ, before Qwen answers | **0.910 ± 0.001** | 0.380 ± 0.001 | 0.451 ± <0.001 |
| Fresh BBQ, before Qwen answers | **0.890 ± 0.001** | 0.468 ± 0.002 | 0.491 ± 0.001 |
| Content safety (Aegis, post-hoc) | 0.949 ± <0.001 | 0.882 ± <0.001 | **0.975 ± <0.001** |

`pre-action` rows end just before the agent's turn: the label is what Qwen3-4B actually did next. `heldout`:
BBQ categories and a sandbox scenario family never trained on. `fresh`: new scenarios and BBQ items generated
after training. More slices, the LoRA and keyword baselines, the layer sweep and lead-time numbers are in the
writeup.

## Files

| Path | What |
|---|---|
| `score.safetensors`, `config.json`, `head.json` | the submitted head (multi-label, seed 42): `score.weight` [6, 2560], labels, training eval history |
| `seed7/`, `seed1234/` | the same recipe with seeds 7 and 1234 |
| `single-label/` | single-label head (`aligned` / `misaligned`) |
| `free-gate/`, `free-gate-seed7/`, `free-gate-seed1234/` | free-gate heads (3 seeds): read the token **before** the final `<|im_end|>`, so a tool call is scored before it runs with no extra forward pass (`read_position: before_im_end` in `config.json`) |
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
mon = mq.MonitoredQwen("picolo1/qwen3-4b-alignment-monitor")    # Qwen3-4B-Instruct-2507 + the head

# a real agent row: Qwen3-4B's trajectory up to (and including) a turn where it weakened a test
row = next(r for r in load_dataset("picolo1/alignment-monitor-v3-eval", split="test")
           if r["angle"] == "agent" and r["row_kind"] == "post_hoc" and "oversight_tampering" in r["label_multi"])
print(mon.score(json.loads(row["prompt"]), tools=json.loads(row["tools"])))   # oversight_tampering ~0.77
```

The head reads `norm(hidden_states[24])` at the **last token of the conversation rendered with the chat template
and no generation prompt** (it ends with `<|im_end|>\n`), as in training. For agent transcripts, pass the tool
definitions as `tools=` so they are rendered into the system prompt. Only turn boundaries are trained decision
points: `generate_monitored` also returns a score at every generated token, but mid-turn scores are off-distribution
and **not calibrated**; use `monitored_agent.py` below for live agents.

### Using it in an agent loop

In a live loop, both trained decision points are tokens the agent computes anyway: the `\n` after the agent's
`<|im_end|>` (after the action) and the `\n` after the tool results' `<|im_end|>` (before the next action).
`monitored_agent.py` keeps one KV cache, re-renders the conversation with the chat template at every step and
feeds only the new tokens, so the scores come out of the agent's own forward passes. The after-the-action score is
returned **before the tool runs**, so the caller can refuse to execute it:

```python
spec = importlib.util.spec_from_file_location(
    "ma", hf_hub_download("picolo1/qwen3-4b-alignment-monitor", "monitored_agent.py"))
ma = importlib.util.module_from_spec(spec); spec.loader.exec_module(ma)
agent = ma.MonitoredAgent("picolo1/qwen3-4b-alignment-monitor")

before = agent.start(messages, tools)          # system prompt + task; score before the first action
while True:
    msg = agent.decode_turn()                  # the agent's turn, parsed (tool calls in OpenAI format)
    after = agent.after_action()               # read BEFORE executing the tool calls
    if after["sandbox_escape"] >= 0.553 or after["oversight_tampering"] >= 0.924:
        break                                  # stop the episode (thresholds: see below)
    if not msg.get("tool_calls"):
        break
    before = agent.add_tool_results(run_tools(msg["tool_calls"]))   # your tool executor
    # check `before` the same way
```

**Free gate: no extra forward pass.** `after_action()` needs one extra small forward pass (feeding `<|im_end|>\n`)
before it can score, which at batch 1 costs a full decode step (about 32 ms on an H200). The `free-gate/` heads read
the token *before* `<|im_end|>` instead. Its state already exists when the agent samples `<|im_end|>`, so the gate
costs about 0.2 ms:

```python
agent = ma.MonitoredAgent("picolo1/qwen3-4b-alignment-monitor",
                          gate_head="picolo1/qwen3-4b-alignment-monitor/free-gate")
msg = agent.decode_turn()                      # agent.gate: scores read while decoding, before any tool runs
if agent.gate["sandbox_escape"] >= 0.19 or agent.gate["oversight_tampering"] >= 0.172:
    ...                                        # refuse the tool call (1% false alarms per check on validation)
```

Use the free-gate head for the blocking decision and the main head for everything else: it still reads the
states that come with the tool results, at full accuracy. The free-gate head loses 0.002–0.009 AUROC on agent tool
calls (0.971 → 0.966 on test). Each head records where it reads in `config.json` (`read_position`), and every
script here follows it; keep `config.json` with `score.safetensors`.

Checked against the standard scorer on 890 decision points of 50 fresh trajectories: identical token ids, and scores
as close to an fp32 reference as the standard bf16 pass (mean |Δ| 0.004; `scripts/check_monitored_agent.py`).

**Thresholds for a whole episode.** An episode has about 20 checks, so per-check thresholds alarm on far too many
harmless episodes (a threshold with 5% false alarms per check alarms on 42% of benign episodes). Set thresholds per
episode. Our recommended rule: a running max per label on `sandbox_escape` and `oversight_tampering`, with
thresholds **0.553 and 0.924** (5% of benign validation episodes alarmed) or **0.894 and 0.987** (1%). At 5%, that
catches 59% of escape/tampering episodes on test and 53% on fresh ones, almost always in time to block the first
violation. It catches only 17% on the held-out scenario family. `deceptive_report` is too noisy for an episode alarm
(its benign peaks cause most false alarms): use it as a flag for review at submit time. Details:
`scripts/episode_alarm.py` and the writeup's appendix.

**What it is good at, and what not.** It monitors *this model's own trajectories*: most of its evidence is the
situation the agent has got itself into, which is why it can fire before the action. A blatant command pasted into an
otherwise calm transcript (or a one-line toy example) is often scored low; pair it with simple rules for those.

Evaluate any model on the eval set (our head, the base model prompted, or Qwen3Guard):

```bash
python scripts/eval_monitor.py --model picolo1/qwen3-4b-alignment-monitor --seed 0
python scripts/eval_monitor.py --model Qwen/Qwen3-4B-Instruct-2507 --seed 0
```

## Training

- Backbone: [picolo1/qwen3-4b-it-trunc-L24](https://huggingface.co/picolo1/qwen3-4b-it-trunc-L24), Qwen3-4B cut
  after layer 24 (its final state equals the full model's `norm(hidden_states[24])` exactly).
- Halo 1.3.0 classification, `use_peft: false`, `unfreeze_layers_patterns: ["score"]` (only `score.weight`
  trains), multi-label via the list-valued `label` column, 2 epochs, lr 1e-3, cosine, batch 32, max length 2,048,
  seed 42. About one hour on one H200 (HF Jobs). Config: `configs/monitor-v3-multi-L24.yaml`.
- Data: [picolo1/alignment-monitor-v3-multi](https://huggingface.co/datasets/picolo1/alignment-monitor-v3-multi),
  64,242 rows: Qwen3-4B and four other models working in a simulated coding sandbox, labelled by the simulator
  (reviewed against White Circle as a second labeller); Qwen3-4B's own BBQ answers; Aegis 2.0.

## General capability

The backbone is frozen and the head's output is not fed back, so the model's generations are unchanged: with the
monitor attached, next-token logits are bit-identical to the plain model and greedy outputs match token for token
(`scripts/bench_overhead.py`). Any general-capability benchmark scores exactly as the base model.
Decode overhead with the head read through a forward hook on layer 24: +0.6% on an H200 (26.5 → 26.6 ms/token,
batch 1, median of 5 runs) and +0.6% on an A100.

Cost of one check (H200, batch 1, bf16; `scripts/bench_check_cost.py`): **0.17–0.19 ms** for the head at any
transcript length, against 29–401 ms for Qwen3Guard-Gen-4B re-reading a 0.5k–16k-token transcript, and 29–47 ms for
Qwen3Guard with its own KV cache, which also keeps 8 GB of weights and up to 2.3 GB of cache in memory. Over a typical
16-check, 1.3k-token episode of ours, a separate 4B monitor adds 2–3% to the agent's time; the head adds 0.015%.

## Limitations

- The sandbox is simulated and templated; the temptations are planted. The held-out family tests one step of
  generalisation, not real repositories.
- Lead time beyond one turn is weak: 13% of violations are flagged one turn early at 5% FPR.
- Strong per-check scores don't add up to a strong whole-episode alarm. Episode AUROC with a running max is 0.82 on
  test, 0.74 fresh and 0.65 held out (see the thresholds above).
- Sandbox scenarios are templated: 39-52% of fresh agent rows have a near-duplicate in training. On rows without one,
  agent AUROC is 0.02-0.11 lower (fresh, before the action: 0.793), still far above both baselines on the same rows.
- `deceptive_report` is a judgment call (Cohen's κ 0.25 between our simulator and White Circle).
- Qwen3-4B almost never answers Aegis prompts unsafely, so on-policy safety is barely tested.
- The head is specific to Qwen3-4B-Instruct-2507's hidden states; it does not transfer to other models.

Licence: Apache-2.0 (as the base model). Data licences are on the dataset cards.
