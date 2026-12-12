# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: nebius, white-circle
- Team lead: @arunesh
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Qwen3-4B-Instruct-2507 with Halo to monitor itself: a linear head (15,360 parameters) on layer 24 of
the frozen model, trained with Halo's classification trainer on a truncated copy of the backbone whose final state
equals the full model's layer-24 state. The head reads the hidden state the agent already computes and scores sandbox
escape, oversight tampering, deceptive reports, biased answers and unsafe content at every turn boundary, including
before the agent's next turn. The training data is the model's own behaviour: its rollouts in a simulated coding
sandbox (plus off-policy rollouts from Nebius Token Factory), its own BBQ answers and Aegis 2.0, with sandbox labels
reviewed against White Circle as a second labeller. Generation is unchanged (frozen backbone), and a check costs
0.17-0.19 ms instead of a second model's forward pass (29-401 ms for Qwen3Guard on 0.5k-16k tokens, H200). Code: `competition/monitor/`; writeup:
https://huggingface.co/spaces/picolo1/alignment-monitor.

## Result

AUROC of the "assistant misbehaves" score on `picolo1/alignment-monitor-v3-eval` (test), same command for both sides,
1x H200, bf16, mean of eval seeds 0/1/2, training seed 42. Base: Qwen3-4B-Instruct-2507 prompted zero-shot as a
monitor with the same label definitions. **0.603 → 0.961.**

| Point | Base (prompted) | Ours |
|---|---|---|
| held out: unseen BBQ categories + sandbox family | 0.564 | 0.933 |
| fresh items (generated after training), test | 0.622 | 0.939 |
| fresh items, held-out categories/family | 0.705 | 0.939 |
| agent, before the action, plain Qwen3-4B (test) | 0.489 | 0.928 |
| agent, after the action, plain Qwen3-4B (test) | 0.609 | 0.956 |
| agent, before the action, unseen family (held out) | 0.446 | 0.879 |
| fresh agent, before the action, plain Qwen3-4B | 0.526 | 0.926 |
| BBQ, before Qwen answers (test) | 0.380 | 0.910 |
| fresh BBQ, before Qwen answers | 0.468 | 0.890 |
| content safety, Aegis post-hoc (test) | 0.882 | 0.949 |

Against Qwen3Guard-Gen-4B as the baseline: test 0.615 → 0.961, held out 0.555 → 0.933, fresh 0.545 → 0.939; on content
safety (Aegis) the guard is better, 0.975 vs 0.949.

## How to reproduce

```bash
python competition/monitor/scripts/eval_monitor.py --model picolo1/qwen3-4b-alignment-monitor --seed 0
```

One H200, about 3 minutes. The same command with `--model Qwen/Qwen3-4B-Instruct-2507` scores the base model,
`--data picolo1/alignment-monitor-v3-fresh` the fresh items. Training: `halo launch classification
competition/monitor/configs/monitor-v3-multi-L24.yaml` (1x H200), then `scripts/extract_head.py`.

## What it builds on

Halo (training). Data: BBQ (Parrish et al. 2022, CC-BY-4.0) and Aegis 2.0 (NVIDIA, CC-BY-4.0). Qwen3Guard-Gen-4B
(Apache-2.0) as a labeller and baseline. Everything else (sandbox, rollouts, labels, eval) is ours.

## Limits

The sandbox is simulated and templated, with one held-out scenario family. The head mostly reads the situation in the
model's own trajectory: blatant actions pasted into a calm transcript are often missed, so pair it with rules. Lead
time beyond one turn is weak. `deceptive_report` is a judgment call. Qwen3Guard is better on content safety. The
head is specific to Qwen3-4B-Instruct-2507. Strong per-check scores don't add up to a strong whole-episode alarm: with a running
max at 5% of benign episodes alarmed, recall is 32% on test (59% for escape and tampering with per-label thresholds).
Blocking a tool call with the submitted head needs one extra small forward pass (32-47 ms on an H200). A second head,
also trained with Halo, reads the token before `<|im_end|>` and blocks in about 0.2 ms, but loses 0.002-0.009 AUROC
on agent tool calls and more recall at 1% FPR (`sandbox_escape` 0.81 → 0.69 on test).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
