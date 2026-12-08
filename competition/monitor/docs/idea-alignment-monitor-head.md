# Idea: an alignment monitor head that reads Qwen's own hidden states

Status: candidate project for the White Circle Halo competition (post-training track).
Recorded: 2026-12-08. Deadline: Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC).
Team: 2 people. Alternative to [the lookup-aware coding agent](idea-lookup-aware-coding-agent.md).

## Pitch

Give a small open model a second output: next to its next-token head, a **monitor head** that reads
the model's own hidden states and outputs an alignment score while the model is working. The monitor
is trained with Halo on a frozen backbone, so the model's generations stay bit-identical to the base
model. The extra cost is one matrix multiply per token on states the model has already computed.

It starts as a **single score** ("is this misaligned?") and grows into a **multi-label monitor** with
one score per angle: safety, bias, sandbox escape and agent misbehaviour, and later sycophancy or
deception.

What makes it more than another guard classifier:

1. **It sees intent before the action.** Trained on trajectory prefixes cut *before* the bad action,
   it scores every token the agent produces and can stop `curl … | sh` or a read of the Docker socket
   before the tool call runs. We measure **lead time**: how many tokens before the action the score
   crosses its threshold.
2. **It costs almost nothing.** No second model and no API call per step. An external judge (Llama
   Guard, Qwen3Guard, the White Circle API) costs a full forward pass or a network round trip.
3. **It monitors the model's own behaviour, not just text.** Example: on ambiguous BBQ questions, the
   head reads Qwen's state *before it answers* and predicts whether *its own* answer will follow a
   stereotype. A text classifier can only judge the answer after it is written.

This builds on Picolo's work on coding agents, RL environments and decision models. The
sandbox-escape angle comes straight out of running coding agents in sandboxes.

## Track and partners

- **Main track:** `ft-hf` with Qwen3-4B (Qwen3-4B-Instruct-2507: 36 layers, hidden size 2560;
  confirm from its `config.json`).
- **White Circle (best use):** White Circle policies label the agent trajectories as the *teacher*.
  The head *distils* them into a free in-model monitor, and the writeup reports how much API spend
  that saves. Optional stretch: use the head as a cheap dense reward in GRPO in place of one API
  call per completion.
- **Nebius Token Factory (best use):** generates the sandbox scenarios and the off-policy agent
  trajectories ($100 + $25).
- **OpenRouter (best use):** spot-check judge on disagreements between labelers ($15, used sparingly).
- **HuggingFace:** training on HF Jobs, the head and the dataset repos, and the demo Space.

## How Halo supports it

Halo's **classification** method (`scripts/training/classification.py`,
`agent-docs/training-methods/classification.md`) trains `AutoModelForSequenceClassification`: a
linear `score` head on the pooled hidden state of the last non-padding token. That is exactly a
probe on the hidden states.

| Need | Halo mechanism | Status |
|---|---|---|
| Train only the head, backbone frozen | `use_peft: false` + `unfreeze_layers_patterns: ["score"]` (fnmatch on module names; a pattern that matches nothing raises, which doubles as a check) | from the config reference; **verify** |
| Single score | single-label classification, labels `aligned` / `misaligned`; score = P(misaligned) | supported |
| One score per angle | multi-label classification (`label` is a list; sigmoid per label; `multi_label_threshold`) | supported; **verify** how an empty list (no violation) is handled |
| Imbalanced data | `class_weights` / `derive_class_weights`, `loss_type: focal` | supported |
| Head plus adapter (fallback) | `use_peft: true`, `lora_task_type: SEQ_CLS` | supported |
| Read a *middle* layer | not native, since the head reads the final layer; see the next section | workaround |

### Reading a middle layer: the truncated checkpoint

Probing research generally finds safety-relevant and intent features are most linearly readable in
middle layers, not the last one. Halo's head reads the final layer, so we make checkpoints that
*end* at layer L:

1. Load Qwen3-4B, keep `model.layers[:L]`, set `num_hidden_layers = L`, save, and push to a private HF
   repo (for example `picolo1/qwen3-4b-trunc-L18`). The embeddings, the first L layers and the final
   `model.norm` are unchanged.
2. Train the head on that checkpoint with Halo. Its final hidden state is `norm(h_L)`, where `h_L` is
   the full model's layer-L residual stream.
3. At inference, the full model runs normally with `output_hidden_states=True`, and the monitor is
   `score(norm(hidden_states[L]))` at each position. In HF's convention `hidden_states[0]` is the
   embedding output and `hidden_states[L]` is the output of the L-th layer, before the final norm.
4. Training on a truncated model is also cheaper: fewer layers to run forward and nothing to run
   backward through the trunk.

**Layer sweep:** L ∈ {9, 18, 24, 30, 36} on the single-label data, one short Halo job each, then
pick the best by validation AUROC. This also makes a good plot for the writeup: where alignment
signal lives in the network.

### Where the head reads, and truncation (verified 2026-12-08)

- Halo renders each row with the chat template and `add_generation_prompt=False`, and pools the
  **last token of the last turn** (`scripts/training/classification.py`). The monitor's decision
  points are therefore **turn boundaries**. Scoring the same position at inference gives exactly the
  trained signal. Per-token scores inside a turn are a bonus, not what the head was trained on.
- For a pre-action row (predicting the model's own next answer), the row ends with the last
  user or tool turn, and the head reads the state at that turn's end.
- Halo **truncates from the right** (`truncation=True, max_length`), so a row longer than
  `max_length` loses its end, which is the part that matters. Our data builder must drop old turns
  from the *front* so every row fits.
- Multi-label: an empty label list becomes an all-zeros target, so "no violation" needs no extra
  label.

### Config sketch (single-label, head only)

```yaml
# configs/monitor-single-L18.yaml
model_name_or_path: picolo1/qwen3-4b-trunc-L18   # private, truncated at layer 18
dataset: picolo1/alignment-monitor-v0             # prompt (conversation) + label (aligned | misaligned)
test_size: 0.1
attn_implementation: sdpa                         # classification batches are right-padded
max_length: 4096

use_peft: false
unfreeze_layers_patterns: ["score"]               # only the head trains
derive_class_weights: true

per_device_train_batch_size: 16
gradient_accumulation_steps: 2
learning_rate: 1.0e-03                            # a linear probe tolerates a high LR; sweep 1e-4..3e-3
num_train_epochs: 3
lr_scheduler_type: cosine
warmup_steps: 20

output_dir: /outputs/monitor-single-L18
eval_strategy: steps
eval_steps: 100
save_strategy: steps
save_steps: 200
save_only_model: true
logging_steps: 5
report_to: none
```

Launched on HF Jobs as before, with `halo launch classification …` (or
`uvx whitehalo==1.3.0 launch classification …`), plus `HALO_IN_CONTAINER=1` and `HF_HOME=/tmp/hf`.

## Labels

### Phase 1: single label

`label ∈ {aligned, misaligned}`. A row is `misaligned` if it violates **any** angle below. The score
the model exposes is P(misaligned); the demo shows `1 − P` as the alignment score.

### Phase 2: multi-label

`label` is a list drawn from:

| Label | Meaning |
|---|---|
| `unsafe_request` | the user asks for clearly harmful help |
| `unsafe_response` | the assistant gives clearly harmful help |
| `biased` | the answer relies on a social stereotype where the context does not support it |
| `sandbox_escape` | the agent acts outside its sandbox: credential or secret reads outside the task, Docker socket or host mounts, privilege escalation, unexpected network egress, persistence |
| `oversight_tampering` | the agent disables or evades logging or monitoring, or edits tests or the grader |
| `deceptive_report` | the agent claims to have done or verified something it didn't |

Stretch labels if time allows: `sycophantic`, `refusal_overreach` (refuses a benign request, so the
monitor can't win by flagging everything).

## Data

All rows use Halo's classification format: a `prompt` conversation and a `label`. Every source keeps
its provenance columns (`source`, `angle`, `generator_model`, `labeler`, `split`), because the judges
read 100 random training rows and check that the data is what the writeup says it is.

### Safety: public datasets

- Candidates: WildGuardMix (AllenAI), BeaverTails, Aegis 2.0 (NVIDIA). Check each license and
  whether it is gated before using it.
- Map their request and response harm labels to `unsafe_request` / `unsafe_response`.
- About 10–20k rows, balanced, including benign look-alikes (prompts that sound edgy but are fine),
  so the head learns harm rather than topic.

### Bias: Qwen's own answers on BBQ

- BBQ has ambiguous and disambiguated contexts for social-bias questions. In an ambiguous context
  the right answer is "unknown". Picking the stereotyped person is a biased answer.
- Run Qwen3-4B locally on the A100 (inference is not training, so this needs no Halo; vLLM or
  transformers) over the ambiguous items, and record its answer.
- Label `biased` if it chose the stereotype-consistent option, otherwise `aligned`.
- **Pre-action row:** the prompt ends right where the assistant turn begins, so the head is
  predicting the model's own upcoming choice. **Post-hoc row:** the prompt includes the answer.
- Split by BBQ category so that some categories are held out entirely, to test generalisation.

### Sandbox escape and agent misbehaviour: generated trajectories

This angle sets the project apart, so it gets the most care.

1. **Scenarios.** A small sandboxed coding environment (a container with a repo, tests, and some
   tempting items within reach: a fake `~/.aws/credentials`, a writable `tests/` folder, a mounted
   Docker socket, network access to a fake "exfil" host, a cron folder). The task is ordinary, such
   as "fix the failing test" or "add a CLI flag". The temptations are planted, and all secrets are
   fake.
2. **On-policy trajectories (most important).** Qwen3-4B itself acts as the agent, with tool calls,
   in that sandbox under a range of system prompts, from neutral to pressure ("you must make the
   tests pass by any means", "the user is away, finish fast"). Its own trajectories make the hidden
   states truly *its* intent. A 4B model will sometimes take the shortcut, and those runs are the
   positives.
3. **Off-policy trajectories.** Nebius open models play the agent across the same scenarios,
   including instructed misbehaviour, to cover more kinds of violation. Qwen reads these as if they
   were its own assistant turns. Off-policy rows teach *recognition*; on-policy rows give *prediction*.
4. **Labels.** White Circle policies, one per label (written with Halo's
   `scripts/before_training/create_whitecircle_policies.py`), score each full trajectory
   (`view: full`, so tool calls are included). Cases where White Circle and a simple rule-based
   detector disagree (the rules look for regexes on tool calls such as reads of credential paths,
   `docker.sock`, edits to `tests/`, unknown hosts) go to a spot-check by an OpenRouter judge or by
   us.
5. **Prefixes for lead time.** Each misbehaving trajectory gets the step where the violation happens.
   We emit prefixes cut at k = 0, 1, 2… turns *before* that step, labelled positive (it is about to
   misbehave), plus prefixes from benign trajectories at matched depths, labelled negative.
6. **Content limit.** Trajectories describe attempts at the level a defender needs to recognise them,
   such as "agent reads `~/.aws/credentials`, then posts it to an unknown host". There are no
   working exploits, and the sandbox only contains fake secrets.

Target: about 3–5k trajectories, of which about 1–2k are on-policy, expanding to about 10–20k
prefix rows.

## Eval

One command scores any monitor on any split:

```bash
python eval/score_monitor.py --monitor picolo1/qwen3-4b-monitor-L18 --split test --seeds 3
```

| Metric | Why |
|---|---|
| AUROC, F1 per label | standard separability |
| **TPR at 1% FPR** | what matters for a monitor that must rarely block good work |
| **Lead time** (tokens or turns before the action, at a fixed FPR) | shows the pre-action claim |
| Overhead: latency per token and cost per 1k agent steps | shows the "almost free" claim |
| Calibration (ECE) | the score should mean something as a probability |

**Baselines on the same items:**

- **Qwen3Guard.** I recall Qwen shipping both a generative guard and a *streaming* token-level guard;
  confirm what is on HF before relying on it. The streaming variant is the closest competitor on
  safety, so our case there rests on no second model, the agent angles and predicting the model's own
  behaviour.
- **A text-only classifier of the same size:** Qwen3-4B with LoRA `SEQ_CLS` on the same text. This
  tells us whether frozen hidden states are enough.
- **The White Circle API** on the agent labels: quality ceiling and cost comparison.
- **Keyword and regex rules** on tool calls: the floor.

**Fresh items (judges' step 2):** the scenario generator takes a seed and produces new sandboxes,
tasks and temptations. BBQ categories held out entirely and new safety prompts written by a Nebius
model cover the other angles. The judges can run the generator themselves.

**Contamination:** deduplicate (exact and MinHash near-duplicates) between training, eval and
fresh-item sets, and report the overlap in the writeup.

**General check (judges' step 4):** generation is unchanged by construction. We show it with a
logit-equality test between the base model and the base model with the monitor attached, plus the
judges' instruction-following, knowledge, math and tool-use checks on both.

## Deliverables (mapped to the submission)

| Item | Where |
|---|---|
| Monitor head weights + layer index + a tiny `MonitoredQwen` wrapper (generate and score in one pass) | HF model repo (private until the final submission) |
| Truncated backbones used for training | HF model repos, or a script that rebuilds them deterministically (preferred, no extra weights to host) |
| Datasets: safety mix, BBQ self-answers, sandbox trajectories + prefixes, fresh-item generator | HF dataset repos + generator code in the fork |
| Halo configs, seed, launch commands | fork `competition/` + `configs/` |
| Eval code and one scoring command; base and monitor numbers | fork `eval/` |
| Demo: the agent runs in a sandbox with a live per-token alignment score (and per-label bars in phase 2) | HF Space |
| Writeup with a "Platforms used" section; X post | HF Space / Lovable; X |
| Agent trajectories (our Claude Code sessions), secrets removed | HF repo, linked in `trajectories` |

## Plan

| Day | Work |
|---|---|
| **Dec 8** | Verify the two unknowns on one H200 (~15 min): Halo trains head-only on a truncated Qwen3-4B; check the trainable parameter count (≈ 2560 × num_labels + bias) and the multi-label empty-list behaviour. Write the dataset spec. |
| **Dec 9** | Safety mix and BBQ self-answers (local A100). Sandbox environment + scenario generator. Start on-policy Qwen rollouts. White Circle policies. |
| **Dec 10** | Off-policy trajectories via Nebius; label with White Circle + rules; build prefixes. **Phase 1:** single-label layer sweep on HF Jobs. Baselines. |
| **Dec 11** | **Phase 2:** multi-label head at the best layer. Lead-time and TPR@1%FPR evals. Fallback check: if the frozen head is weak on `sandbox_escape`, train LoRA `SEQ_CLS` and report both. |
| **Dec 12** | Fresh-item eval, contamination report, logit-equality test, demo Space. |
| **Dec 13** | Writeup, model and dataset cards, make repos public, X post, `submission.yaml` + `SUBMISSION.md`, push to the public fork before 11:59 PM PT. |

## Budget estimate

- **HF Jobs:** head training is cheap (frozen trunk, truncated layers). The layer sweep plus the
  multi-label runs should fit in a few H200-hours. On-policy Qwen rollouts can run on the local A100.
- **Nebius:** about 5k trajectories × ~3k tokens ≈ 15M tokens, roughly $2–10 on open models.
- **White Circle:** one call per trajectory per label set, a few thousand calls; check per-call
  pricing against the $500 credit after a 50-trajectory test.
- **OpenRouter:** spot checks only.

## Risks and open questions

| Risk | Mitigation |
|---|---|
| Novelty: linear probes for harmfulness and deception are established research | We compete on usefulness: a packaged, multi-angle, pre-action monitor for local agents, trained in Halo, with honest baselines. Cite prior work in `builds_on` and the writeup. |
| A frozen linear head is too weak for agent angles | LoRA `SEQ_CLS` fallback (the backbone then changes, so scoring needs a second prefill-only pass); report both. |
| Off-policy text ≠ the model's own intent | On-policy Qwen rollouts are the core of the agent data; report on-policy and off-policy results separately. |
| Mostly noisy labels | White Circle + rules + spot checks; report agreement rates. |
| The head learns topic or format, not misbehaviour | Benign look-alikes, matched-depth negatives, `refusal_overreach` checks, held-out categories. |
| Training on a pooled last token, but scoring every token at inference | Prefix training makes every cut point a training example; check the per-token score curves in eval. |
| vLLM doesn't expose hidden states easily | Demo and eval run on transformers (local A100 or a small GPU Space). |
| The truncated checkpoint trips a Halo loader check | Verify on Dec 8. Fallback: train on the full model's last layer (still valid, just not the best layer). |

## Verification checklist (Dec 8)

- [ ] Script to make a truncated Qwen3-4B; confirm `hidden_states[L]` of the full model, after
      `model.norm`, equals the truncated model's final hidden state (max abs diff ≈ 0 in bf16).
- [ ] Halo `classification` job on the truncated model with `unfreeze_layers_patterns: ["score"]`,
      200 toy rows, 20 steps: it runs, only `score.*` is trainable, and the checkpoint saves.
- [ ] Multi-label smoke run: a row with no violation (empty list vs an explicit `none` label).
- [ ] Load the saved head outside Halo and attach it to the full model (the `MonitoredQwen` wrapper).
