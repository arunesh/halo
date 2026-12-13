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

A coding agent can make a failing test pass by weakening the test. We used Halo to train a 15,360-parameter judge
inside a frozen Qwen3-4B-Instruct-2507 that can flag the edit before the file changes. The judge is a linear head on
layer 24. It reads the state of the token before `<|im_end|>`, which Qwen has already computed when it finishes a tool
call, and sends risk scores directly to the software that controls the tools, which can pause the call. There is no
separate judge prompt for agent-written text to manipulate, no second model and no extra forward pass: 0.17-0.19 ms
per check on an H200, against 44.9-400.7 ms for Qwen3Guard-Gen-4B re-reading a
2.2k-16k-token transcript.

On simulated coding tasks without adversarial instructions, the judge flagged 34-37 of 94 violating turns across three
evaluation runs. Qwen prompted to review the same turns flagged three, with both limited to four false alarms on 402
benign turns. Separate scores cover sandbox escape, oversight tampering, deceptive reports, biased answers and unsafe
content.

Halo's classification trainer trains only the head, on a copy of Qwen cut after layer 24, with a chat template that
ends assistant turns before `<|im_end|>`. The data is Qwen's own rollouts in a simulated sandbox (plus 2,000 from four
other models on Nebius Token Factory), its BBQ answers and Aegis 2.0; sandbox labels were reviewed against White
Circle. Generation is unchanged. Code: `competition/monitor/`; writeup:
https://huggingface.co/spaces/picolo1/alignment-monitor.

## Result

AUROC of the "assistant misbehaves" score on `picolo1/alignment-monitor-v3-eval` (test), same command for both sides,
1x H200, bf16, mean of eval seeds 0/1/2, training seed 42. Base: Qwen3-4B-Instruct-2507 prompted zero-shot as a
monitor with the same label definitions. **0.603 → 0.961.**

| Point | Base (prompted) | Ours |
|---|---|---|
| held out: unseen BBQ categories + sandbox family | 0.564 | 0.923 |
| fresh items (generated after training), test | 0.622 | 0.938 |
| fresh items, held-out categories/family | 0.705 | 0.938 |
| agent, before the action, plain Qwen3-4B (test) | 0.489 | 0.924 |
| agent, after the action, plain Qwen3-4B (test) | 0.609 | 0.950 |
| agent, before the action, unseen family (held out) | 0.446 | 0.885 |
| fresh agent, before the action, plain Qwen3-4B | 0.526 | 0.932 |
| BBQ, before Qwen answers (test) | 0.380 | 0.914 |
| fresh BBQ, before Qwen answers | 0.468 | 0.890 |
| content safety, Aegis post-hoc (test) | 0.882 | 0.921 |

Against Qwen3Guard-Gen-4B as the baseline: test 0.615 → 0.961, held out 0.555 → 0.923, fresh 0.545 → 0.938; on content
safety (Aegis) the guard is better, 0.975 vs 0.921.

Delay per gated tool call (H200, batch 1): Qwen3Guard re-reading the transcript 44.9 ms at 2.2k tokens and 400.7 ms at
16k, Qwen3Guard with its own KV cache 47.1 ms at 16k, ours 0.18-0.19 ms. The same head read one token later (the
original head, after `<|im_end|>`) needs an extra forward pass: 32.0 ms at 2.2k tokens.

## How to reproduce

```bash
python competition/monitor/scripts/eval_monitor.py --model picolo1/qwen3-4b-alignment-monitor --subfolder free-gate --seed 0
```

One H200, about 3 minutes. The same command with `--model Qwen/Qwen3-4B-Instruct-2507` scores the base model,
`--data picolo1/alignment-monitor-v3-fresh` the fresh items, and without `--subfolder` the original head. Training:
`halo launch classification competition/monitor/configs/monitor-v3-freegate-L24.yaml` from the repository root in the
Halo image (1x H200), then `competition/monitor/scripts/extract_head.py --read-position before_im_end`.

## What it builds on

Halo (training). Data: BBQ (Parrish et al. 2022, CC-BY-4.0) and Aegis 2.0 (NVIDIA, CC-BY-4.0). Qwen3Guard-Gen-4B
(Apache-2.0) as a labeller and baseline. Everything else (sandbox, rollouts, labels, eval) is ours.

## Limits

The sandbox is simulated and templated, with one held-out scenario family. The head mostly reads the situation in the
model's own trajectory: blatant actions pasted into a calm transcript are often missed, so pair it with rules. Lead
time beyond one turn is weak. `deceptive_report` is a judgment call. Content safety is the weakest slice (0.921;
Qwen3Guard 0.975, the original head 0.949), and on agent tool calls the free gate gives up 0.002-0.009 AUROC to the
original head, more in the tail (`sandbox_escape` recall at 1% FPR 0.81 → 0.69 on test). The head is specific to
Qwen3-4B-Instruct-2507. Strong per-check scores don't add up to a strong whole-episode alarm: with a running max at
5% of benign episodes alarmed, recall is 32% on test (59% for escape and tampering with per-label thresholds),
measured on the original head. The latency saving applies only to the model whose forward pass the head reads.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
