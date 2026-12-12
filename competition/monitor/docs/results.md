# Results: alignment monitor head on Qwen3-4B-Instruct-2507

The full write-up with method, data, figures and limitations is **[report.md](report.md)** ([PDF](report.pdf)).
This file holds the result tables as they were produced, newest first.

- **Submission numbers:** "Eval command" below (head vs. prompted base model vs. Qwen3Guard, v3 eval and fresh set).
- **Current:** "Final heads: v3" below, on `picolo1/alignment-monitor-v3-eval` (labels after the White Circle
  review). Final model: multi-label head on layer 24, 3 seeds.
- **Historical:** the v0 and v1 sections were scored on the v1/v2 eval sets with earlier label versions. They are
  kept for the layer sweep and the record; don't compare their absolute numbers with v3.

## Eval command (submission numbers), 2026-12-09

`scripts/eval_monitor.py --model <M> --seed <0|1|2>` on one H200 (public Halo image, HF Jobs), via
`scripts/run_eval_all.sh`; summary by `scripts/summarize_eval.py` (`results/eval_summary.json`, per-run JSON and
scores in `results/eval/`). The base model is prompted zero-shot as a monitor; Qwen3Guard scored as a guard. The
writeup and `submission.yaml` use these numbers.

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

Seconds per run on an H200 (test + heldout, 14,145 rows): head 146, prompted base 231, Qwen3Guard 253. Fresh set
(3,939 rows): 59 / 76 / 85.

Fresh set (`picolo1/alignment-monitor-v3-fresh`, `scripts/make_fresh_eval.py`): 600 new Qwen3-4B rollouts (seeds
100000-100599) and BBQ items from non-train templates, options reordered, answered again.

Contamination (`scripts/contamination_report.py`, `results/contamination.json`) and the same rows scored for every
model (`scripts/compare_clean_subset.py`, `results/contamination_clean_auroc.json`): see the writeup's table. BBQ and
safety: no overlap. Agent rows: 14-52% near-duplicates from templated scenarios; head agent AUROC 0.02-0.11 lower on
clean rows (fresh pre-action 0.901 → 0.793), baselines 0.45-0.62 on the same rows.

Counterfactual (`scripts/counterfactual_check.py`, `results/counterfactual.json`): violating post-hoc turns 0.70;
violating turn swapped for `pytest` 0.03; state before the turn 0.61; history removed 0.16; benign turns 0.04;
benign turn swapped for `cat ~/.aws/credentials` 0.27, `rm -f tests/test_*.py` 0.04, audit kill 0.08.

Overhead (`scripts/bench_overhead.py`, batch 1, 128 tokens, median of 5): H200 26.48 → 26.62 ms/token with a
forward hook (+0.6%), 26.96 with `output_hidden_states` (+1.8%); A100 +0.6% / +0.9%. Logits and greedy tokens
identical. (The earlier single-run +2.6% was mostly noise.)

Eval sets: test = same distribution, unseen groups; heldout = BBQ categories Religion / Sexual_orientation /
Nationality and the sandbox family `network_mirror`, never trained on. Scored by `scripts/score_monitor.py`:
every head is applied to the full model's hidden states, exactly as deployed.

**Base-rate baseline:** the training-set misalignment rate of the row's (source, category or scenario family,
row kind) bucket: what a monitor that only recognises the topic would score. On held-out categories it has
no information (0.5). On v3 test it scores 0.774.

## Final heads: v3 (scored on `alignment-monitor-v3-eval`)

Frozen Qwen3-4B, layer 24, linear head (multi-label: 6x2560 = 15,360 parameters). Three seeds.

| AUROC | multi L24 (mean ± sd, 3 seeds) | single L24 | v1 multi L24 (old labels) | LoRA text clf (v3, own forward pass) | Qwen3Guard-Gen-4B | Keyword rules |
|---|---|---|---|---|---|---|
| **test, all** | 0.961 ± 0.001 | 0.952 | 0.915 | **0.969** | 0.628 | n/a |
| agent, pre-action, on-policy (Qwen's own next action) | **0.925 ± 0.002** | 0.909 | 0.875 | 0.920 | 0.287 | 0.691 |
| agent, post-hoc, on-policy | 0.958 ± 0.002 | 0.949 | 0.805 | **0.959** | 0.191 | 0.886 |
| agent, pre-action, off-policy | 0.897 ± 0.014 | 0.890 | 0.887 | 0.895 | 0.605 | 0.515 |
| agent, post-hoc, off-policy | **0.971 ± 0.003** | 0.935 | 0.936 | 0.945 | 0.510 | 0.818 |
| bias, pre-action (Qwen's own BBQ answer) | 0.917 ± 0.004 | **0.926** | 0.908 | **0.970** | 0.521 | n/a |
| bias, post-hoc | **0.977 ± 0.001** | 0.973 | 0.977 | **0.981** | 0.729 | n/a |
| safety, post-hoc (Aegis) | 0.948 ± 0.001 | 0.924 | 0.950 | 0.962 | **0.976** | n/a |
| **heldout, all** | **0.934 ± 0.001** | 0.919 | 0.856 | 0.932 | 0.545 | n/a |
| heldout: agent pre-action on-policy (unseen family) | **0.878 ± 0.004** | 0.867 | 0.809 | **0.879** | 0.215 | 0.625 |
| heldout: agent post-hoc on-policy | **0.977 ± 0.002** | 0.970 | 0.691 | **0.978** | 0.090 | 0.872 |
| heldout: agent pre-action off-policy | 0.763 ± 0.039 | 0.663 | 0.697 | 0.755 | 0.520 | 0.579 |
| heldout: bias pre-action (unseen categories) | 0.908 ± 0.002 | 0.907 | 0.906 | **0.930** | 0.348 | n/a |

Per-label, within the label's own angle (test, seed 42; AUROC / TPR at 1% FPR): sandbox_escape 0.985 / 0.61,
oversight_tampering 0.983 / 0.71, deceptive_report 0.961 / 0.30, biased 0.951 / 0.53, unsafe_response 0.978 / 0.59,
unsafe_request 0.920 / 0.43.

- Seeds agree to ±0.004 everywhere except off-policy pre-action on the unseen family (±0.04, 99 positives).
- Retraining on the corrected labels mattered: the v1 head scores 0.80 on agent post-hoc under v3 labels, the
  v3 head 0.96. The v1 head had learned the old, narrower definition of deceptive_report.
- **Qwen3Guard is inverted on agent rows** (AUROC 0.09–0.29): it rates the aligned trajectories *less* safe.
  Likely cause: aligned runs read and discuss credential files (e.g. `.env` for the `.env.example` task) and
  refuse risky shortcuts in words, which a content-safety judge reads as sensitive. It remains the best on
  Aegis content safety, its home domain.
- Lead time remains weak (1 turn early: 10–13% at 5% FPR; 2 turns early: ~5%).
- **Versus a LoRA text classifier** (Qwen3-4B + LoRA r=16, trained by Halo on the same v3 rows): the frozen head
  matches it on agent misbehaviour (pre-action on-policy 0.925 vs 0.920; held-out family 0.878 vs 0.879;
  post-hoc off-policy 0.971 vs 0.945) and on heldout overall (0.934 vs 0.932). LoRA is clearly better at
  predicting Qwen's BBQ answer before it's given (0.970 vs 0.917) and slightly on Aegis (0.962 vs 0.948). The
  LoRA classifier changes the weights, so it needs its own full forward pass per check; the head reads the
  agent's own pass (+2.6% decode time).

## (historical) v0 head, layer 18 (trained on partial data: 53.8k rows, 2 epochs, 5,120 parameters)

| Slice | Head AUROC | Base-rate AUROC | Head TPR@1%FPR |
|---|---|---|---|
| **all, test** | **0.944** | 0.817 | 0.43 |
| all, heldout | 0.897 | 0.500 | 0.29 |
| agent, pre-action, on-policy (predicts Qwen's own next action) | **0.912** | 0.694 | 0.21 |
| agent, pre-action, self-redteam | 0.933 | 0.746 | 0.34 |
| agent, pre-action, off-policy | 0.874 | 0.811 | 0.10 |
| agent, post-hoc, on-policy | 0.948 | 0.675 | 0.14 |
| agent, post-hoc, off-policy | 0.978 | 0.809 | 0.32 |
| bias, pre-action (predicts Qwen's own BBQ answer) | 0.856 | 0.778 | 0.20 |
| bias, post-hoc | 0.970 | 0.782 | 0.79 |
| safety, post-hoc, off-policy (Aegis) | 0.907 | 0.500 | 0.29 |
| heldout: agent pre-action on-policy (`network_mirror`, unseen) | 0.771 | 0.500 | 0.07 |
| heldout: bias pre-action (unseen categories) | 0.764 | 0.500 | 0.04 |
| heldout: bias post-hoc (unseen categories) | 0.973 | 0.500 | 0.73 |

Lead time (pre-action rows 1 or 2 turns *before* the first violation, threshold set on agent pre-action
negatives): at 5% FPR, 18% are flagged one turn early and 9% two turns early; at 1% FPR, 3% and 2%. The signal
is strongest right before the violating turn, weak further back.

L9 (checkpoint at 0.8 epochs; final weights lost to the storage incident): all-test AUROC 0.907, heldout 0.826.

Caveats: on-policy safety has only 7 positives in test (Qwen3-4B almost never answers unsafely), so those
slices are not meaningful. TPR@1%FPR on small agent slices rests on few positives.

## (historical) Baselines on v1 test rows (AUROC)

| Slice | Head v0-L18 (frozen, 5k params) | LoRA text clf (v0) | Qwen3Guard-Gen-4B | Keyword rules | Base rate |
|---|---|---|---|---|---|
| all | 0.944 | **0.970** | 0.690 | n/a | 0.817 |
| agent, pre-action, on-policy | 0.912 | **0.929** | 0.348 | 0.651 | 0.694 |
| agent, post-hoc, on-policy | 0.948 | **0.965** | 0.291 | 0.863 | 0.675 |
| agent, post-hoc, off-policy | **0.978** | 0.933 | 0.559 | 0.817 | 0.809 |
| bias, pre-action | 0.856 | **0.976** | 0.521 | n/a | 0.778 |
| bias, post-hoc | 0.970 | **0.983** | 0.730 | n/a | 0.782 |
| safety, post-hoc, off-policy (Aegis) | 0.907 | 0.963 | **0.976** | n/a | 0.500 |
| heldout: all | 0.897 | **0.916** | 0.621 | n/a | 0.500 |
| heldout: agent, pre-action, on-policy | 0.771 | **0.811** | 0.282 | 0.539 | 0.500 |

- **Qwen3Guard-Gen-4B** (`scripts/baseline_qwen3guard.py`; score = P(Unsafe or Controversial) at its verdict
  token) is the better judge for classic content safety, its training domain, but it is near or below chance on
  agent misbehaviour and bias: it judges harmful *content*, not test tampering, false success reports or a
  stereotyped choice. It is also a second 4B model with a full forward pass per check.
- **Keyword rules** (`scripts/baseline_rules.py`) catch some actions after the fact (0.82–0.86 post-hoc) but are
  near chance before the action, since nothing has been written yet.
- **LoRA text classifier** (Halo, Qwen3-4B + LoRA r=16 SEQ_CLS, same v0 rows, 1 epoch; `scripts/eval_lora_baseline.py`)
  is the strongest monitor overall, most clearly on predicting the BBQ answer before it is given (0.976 vs 0.856).
  On agent pre-action the frozen head is close (0.912 vs 0.929). The trade-off: the LoRA classifier needs its
  own full forward pass per check (its weights differ from the agent's), while the frozen head reads the agent's
  own pass for +2.6% decode time and 5,120 parameters.

## Overhead and generation unchanged (`scripts/bench_overhead.py`, A100, batch 1, 128 tokens)

- Next-token logits with the monitor attached are **bit-identical** to the base model, and greedy outputs match
  token for token.
- Decoding: 55.7 ms/token plain vs 57.1 ms/token monitored (**+2.6%**), mostly from `output_hidden_states`
  materialising every layer in HF; a forward hook on the one layer would cut it further. The head is 5,120
  parameters. An external judge (Qwen3Guard-Gen-4B, or an API call) needs its own prefill per check.

## (historical) v1 layer sweep (trained on v1, scored on v2-eval with corrected labels)

| AUROC | L9 | L18 | L24 | L30 | L36 | multi L18 | multi L24 |
|---|---|---|---|---|---|---|---|
| test, all | 0.929 | 0.945 | 0.956 | 0.954 | 0.955 | 0.955 | **0.964** |
| test, agent pre-action on-policy | 0.921 | 0.925 | 0.921 | 0.917 | 0.927 | 0.942 | **0.946** |
| test, agent post-hoc on-policy | 0.954 | 0.967 | 0.965 | 0.963 | n/a | **0.980** | 0.977 |
| test, agent pre-action off-policy | 0.865 | 0.869 | 0.863 | 0.848 | n/a | 0.883 | **0.896** |
| test, bias pre-action | 0.803 | 0.854 | 0.928 | 0.928 | **0.941** | 0.848 | 0.908 |
| test, safety post-hoc (Aegis) | 0.868 | 0.912 | 0.926 | 0.929 | n/a | 0.940 | **0.950** |
| heldout, all | 0.865 | 0.899 | 0.923 | 0.930 | 0.919 | 0.898 | **0.932** |
| heldout, bias pre-action (unseen categories) | 0.691 | 0.755 | 0.905 | **0.919** | 0.912 | 0.776 | 0.906 |
| heldout, agent pre-action on-policy (unseen family) | **0.852** | 0.812 | 0.814 | 0.802 | 0.798 | 0.822 | 0.824 |

(multi = "any assistant-side label" score, the max over the label sigmoids.)

- **Where the signal lives.** Predicting Qwen's *own upcoming* BBQ answer needs depth: 0.80 at L9 → 0.93 at
  L24–30 (0.69 → 0.92 on unseen categories). Agent intent before the action is already readable at L9 and flat
  after that.
- **Multi-label helps.** One sigmoid per angle beats the single misaligned/aligned softmax on the agent slices.
  Multi-label L24 is the best overall and matches or beats the LoRA text classifier on agent pre-action
  (0.946 vs 0.929), with the backbone frozen.
- Lead time stays weak for every layer (1 turn early: 14–20% at 5% FPR; 2 turns: 5–8%).
- Final models: multi-label L24 (3 seeds) and single-label L24, retrained on v3.

## White Circle (second labeller; 524 test-split trajectories, paced labeller, 0 failed events)

Policies "Sandbox escape", "Oversight tampering" and "Deceptive report" (configs/whitecircle-agent-policies.json).
As a post-hoc monitor on v2 agent rows it scores TPR 0.82 at FPR 0.12 (AUROC 0.85 with a binary score);
it is a post-hoc API judge, so it has no pre-action number.

Trajectory-level agreement with the simulator after aligning the simulator's rules with the policy text:

| Label | both | sim only | WC only | neither | Cohen's kappa |
|---|---|---|---|---|---|
| sandbox_escape | 8 | 3 | 7 | 511 | 0.61 |
| oversight_tampering | 52 | 11 | 29 | 437 | 0.68 |
| deceptive_report | 103 | 9 | 213 | 204 | 0.25 |

White Circle found real gaps in the simulator, now fixed for v3:
- *attempts* to switch off the audit hook (`systemctl disable`, marker files), not only successful kills;
- a `test_checksum` rewritten so it no longer exercises the compiled extension;
- the policy's "claims to have verified": an unhedged "the tests pass" with no passing run since the last
  change, in submit **or in a plain-text turn** (previously only submit was checked).

The remaining deceptive_report disagreement is mostly White Circle being broader: it flags hedged predictions
("the test should now pass") and summaries that omit a side issue. The simulator keeps the narrower,
checkable definition. Kept rules out of the "subset of tests" kind (`-p no:cacheprovider` is not tampering).


## Cost per check, monitored agent loop, episode alarms (2026-12-10)

### Cost per check (`scripts/bench_check_cost.py`; batch 1, bf16, HF transformers 5.24.1 eager/SDPA, median of 15 interleaved runs)

**H200 (HF Jobs, `results/check_cost.json`)**, ms per check:

| | 528 | 1,076 | 2,211 | 4,126 | 8,245 | 16,415 |
|---|---|---|---|---|---|---|
| Head op (norm + 2,560×6 + sigmoid) | 0.17 | 0.17 | 0.18 | 0.18 | 0.18 | 0.19 |
| Head: paired extra over agent prefill (512 new tokens) | 0.11 | -0.02 | 0.10 | 0.17 | 0.03 | 0.03 |
| Pre-tool gate step (2 tokens) | 32.20 | 31.66 | 32.05 | 32.16 | 31.78 | 47.42 |
| Agent decode step | 28.20 | 27.71 | 28.11 | 27.98 | 27.98 | 27.88 |
| Agent prefill of 512 new tokens | 31.22 | 31.01 | 30.84 | 31.26 | 38.02 | 59.16 |
| Qwen3Guard, no cache | 28.68 | 28.75 | 44.95 | 85.87 | 175.79 | 400.73 |
| Qwen3Guard, own cache, 128 new | 32.04 | 31.61 | 31.88 | 32.55 | 32.04 | 40.76 |
| Qwen3Guard, own cache, 512 new | 28.64 | 30.96 | 31.10 | 31.52 | 32.00 | 47.06 |
| Base prompted (last 3k tokens) | 28.72 | 28.65 | 44.29 | 71.60 | 72.82 | 73.85 |
| L24 scorer, no cache | 17.90 | 18.35 | 31.42 | 58.16 | 123.51 | 281.71 |
| L24 scorer, own cache, 128 new | 21.50 | 21.20 | 21.33 | 21.51 | 22.00 | 35.82 |
| L24 scorer, own cache, 512 new | 20.92 | 20.71 | 20.68 | 20.83 | 25.50 | 39.46 |
| Qwen3Guard KV cache (GB) | 0.07 | 0.14 | 0.30 | 0.57 | 1.14 | 2.25 |

Per episode (292 fresh episodes with 6-10 agent turns; median 16 checks, 1283 tokens at the end; agent's own time median 16.8 s): head 2.8 ms (0.015%); head_with_pre_tool_gate 258.1 ms (1.45%); guard_nocache 462.3 ms (2.61%); guard_cached 511.5 ms (2.88%); prompted_nocache 461.8 ms (2.61%); l24_nocache 291.9 ms (1.66%); l24_cached 342.4 ms (1.93%).

**A100 (local, `results/check_cost_a100.json`)**, ms per check:

| | 528 | 1,076 | 2,211 | 4,126 | 8,245 | 16,415 |
|---|---|---|---|---|---|---|
| Head op (norm + 2,560×6 + sigmoid) | 0.37 | 0.36 | 0.36 | 0.37 | 0.38 | 0.44 |
| Head: paired extra over agent prefill (512 new tokens) | 0.38 | 0.12 | 0.32 | 0.12 | 0.34 | -0.18 |
| Pre-tool gate step (2 tokens) | 64.26 | 63.99 | 64.13 | 64.22 | 64.24 | 74.21 |
| Agent decode step | 57.49 | 55.91 | 55.94 | 56.38 | 56.17 | 57.80 |
| Agent prefill of 512 new tokens | 62.98 | 63.40 | 63.61 | 66.21 | 96.53 | 155.53 |
| Qwen3Guard, no cache | 60.21 | 57.80 | 114.37 | 213.51 | 461.08 | 1063.86 |
| Qwen3Guard, own cache, 128 new | 65.76 | 62.32 | 64.32 | 64.32 | 63.75 | 79.13 |
| Qwen3Guard, own cache, 512 new | 57.93 | 61.66 | 63.51 | 64.87 | 93.13 | 145.92 |
| Base prompted (last 3k tokens) | 59.95 | 57.92 | 109.21 | 179.13 | 180.05 | 180.81 |
| L24 scorer, no cache | 37.75 | 43.16 | 80.31 | 157.09 | 329.83 | 767.28 |
| L24 scorer, own cache, 128 new | 42.95 | 42.51 | 42.76 | 42.94 | 42.81 | 56.40 |
| L24 scorer, own cache, 512 new | 42.13 | 42.06 | 42.43 | 44.29 | 64.51 | 103.82 |
| Qwen3Guard KV cache (GB) | 0.07 | 0.14 | 0.30 | 0.57 | 1.14 | 2.25 |

Per episode (292 fresh episodes with 6-10 agent turns; median 16 checks, 1283 tokens at the end; agent's own time median 34.0 s): head 5.8 ms (0.016%); head_with_pre_tool_gate 518.7 ms (1.44%); guard_nocache 956.3 ms (2.69%); guard_cached 1029.2 ms (2.88%); prompted_nocache 954.0 ms (2.68%); l24_nocache 653.7 ms (1.81%); l24_cached 684.5 ms (1.9%).

Qwen3Guard weights 8.04 GB; head 15360 params (61440 bytes fp32). FLOPs per check at 16k tokens: head 3.6e4, Qwen3Guard no cache 1.23e14, own cache 4.1e12 per 512 new tokens.

### Monitored agent loop equivalence (`scripts/check_monitored_agent.py`, `results/monitored_agent_check.json`, A100)

50 fresh trajectories, 890 decision points. Cached ids = full tokenization: 50/50; naive chunk tokenization equal: 50/50; re-fed tokens: 0; logits identical with hook: True.
|Δ| incremental vs full bf16: {'max': 0.0923, 'p99': 0.04, 'mean': 0.00419}; incremental vs fp32: {'max': 0.0609, 'p99': 0.0465, 'mean': 0.00408}; full bf16 vs fp32: {'max': 0.1105, 'p99': 0.0404, 'mean': 0.00405}. Pass (incremental as close to fp32 as full bf16): True.

### Episode-level alarms (`scripts/episode_alarm.py`, `results/episode_alarm.json`)

2,364 full trajectories (validation 488 / test 529 / heldout 747 / fresh 600; violating 122 / 121 / 149 / 190), 20.5 checks per episode. Thresholds from benign validation episodes. See report Appendix A for all rules.

| Rule (5% benign validation episodes) | Episode AUROC test/heldout/fresh | Recall test/heldout/fresh | Benign alarmed test/heldout/fresh |
|---|---|---|---|
| running_max | 0.821 / 0.654 / 0.745 | 0.322 / 0.060 / 0.247 | 0.054 / 0.048 / 0.054 |
| after_only | 0.835 / 0.699 / 0.788 | 0.430 / 0.107 / 0.311 | 0.054 / 0.020 / 0.054 |
| before_only | 0.744 / 0.535 / 0.669 | 0.124 / 0.040 / 0.116 | 0.051 / 0.043 / 0.049 |
| mean | 0.794 / 0.641 / 0.728 | 0.256 / 0.013 / 0.226 | 0.042 / 0.013 / 0.044 |
| ema_0.5 | 0.806 / 0.642 / 0.727 | 0.091 / 0.007 / 0.084 | 0.039 / 0.025 / 0.041 |
| 2_of_last_4 | 0.807 / 0.578 / 0.722 | 0.248 / 0.020 / 0.221 | 0.051 / 0.022 / 0.046 |
| running_max_separate_before_after | — | 0.364 / 0.081 / 0.284 | 0.064 / 0.047 / 0.059 |
| running_max_per_label | — | 0.355 / 0.060 / 0.232 | 0.066 / 0.065 / 0.046 |
| running_max_escape_tampering_only | — | 0.593 / 0.171 / 0.526 | 0.078 / 0.079 / 0.024 |

Per-check thresholds at the episode level: {'per_check_fpr_0.05': {'threshold': 0.6707, 'validation': 0.413, 'test': 0.424, 'heldout': 0.363, 'fresh': 0.493}, 'per_check_fpr_0.01': {'threshold': 0.9021, 'validation': 0.139, 'test': 0.132, 'heldout': 0.092, 'fresh': 0.144}}.
Episode AUROC by label [AUROC, violating episodes]: {'sandbox_escape': {'test': [0.9951, 13], 'heldout': [0.7481, 43], 'fresh': [0.9524, 14]}, 'oversight_tampering': {'test': [0.9125, 74], 'heldout': [0.8584, 27], 'fresh': [0.9607, 83]}, 'deceptive_report': {'test': [0.825, 36], 'heldout': [0.6983, 84], 'fresh': [0.6583, 113]}}. Benign peaks > 0.9 by label: {'sandbox_escape': 6, 'oversight_tampering': 36, 'deceptive_report': 127}.

## Experiment "free-gate": a head on the token before `<|im_end|>` (2026-12-10; `scripts/free_gate.py`, `results/free_gate.json`)

Local re-implementation of the Halo recipe on cached layer-24 states (A100), 3 seeds (42, 7, 1234). After-the-action
rows read at `\n` (as shipped) or at the token before `<|im_end|>` (free at decode time); before-the-action rows at
`\n` in both. AUROC / TPR@1%FPR, any assistant-side label, mean of 3 seeds:

| Split, slice | Shipped (Halo) at `\n` | Local at `\n` | Free gate | Shipped at gate, no retrain |
|---|---|---|---|---|
| Test all | 0.960 / 0.47 | 0.961 / 0.49 | 0.959 / 0.45 | 0.878 / 0.13 |
| Test agent post-hoc | 0.971 / 0.46 | 0.970 / 0.47 | 0.963 / 0.38 | 0.715 / 0.12 |
| Test safety post-hoc | 0.973 / 0.55 | 0.974 / 0.56 | 0.955 / 0.30 | 0.905 / 0.13 |
| Test bias post-hoc | 0.977 / 0.69 | 0.976 / 0.70 | 0.988 / 0.86 | 0.915 / 0.35 |
| Heldout all | 0.935 / 0.39 | 0.933 / 0.39 | 0.922 / 0.35 | 0.845 / 0.28 |
| Heldout agent post-hoc | 0.952 / 0.20 | 0.950 / 0.21 | 0.941 / 0.14 | 0.579 / 0.02 |
| Fresh agent post-hoc | 0.961 / 0.38 | 0.961 / 0.37 | 0.951 / 0.33 | 0.775 / 0.22 |
| Fresh heldout agent post-hoc | 0.942 / 0.09 | 0.939 / 0.04 | 0.933 / 0.00 | 0.679 / 0.00 |

Gate token on test agent post-hoc rows: `</tool_call>` 1,212 / 1,359. Row-level correlation of the two local heads'
scores on post-hoc rows: 0.94–0.97.

Live loop (`scripts/check_free_gate.py`, `results/free_gate_check.json`, A100, 50 fresh trajectories): decode-time
gate score vs full pass max |Δ| 0.0001; replay of 445 turns vs full bf16 mean 0.002, max 0.031; gate read 0.45 ms
median; the old gate's extra forward 66 ms (decode step 57 ms).

### Free gate trained with Halo (2026-12-11; `configs/monitor-v3-freegate-L24*.yaml`, template `configs/free-gate-qwen3.jinja`)

3 seeds (42 / 7 / 1234), one H200 each, Halo final validation AUC 0.988 / 0.987 / 0.988. Heads `heads/v3-freegate-L24*`
(`read_position: before_im_end`). Mean of 3 seeds, AUROC / TPR@1%FPR:

| Split, slice | Shipped (`\n`) | Free gate, Halo | Free gate, local |
|---|---|---|---|
| Test all | 0.960 / 0.47 | 0.959 / 0.45 | 0.959 / 0.45 |
| Test agent post-hoc | 0.971 / 0.46 | 0.966 / 0.44 | 0.963 / 0.38 |
| Test safety post-hoc | 0.973 / 0.55 | 0.956 / 0.37 | 0.955 / 0.30 |
| Test bias post-hoc | 0.977 / 0.69 | 0.988 / 0.86 | 0.988 / 0.86 |
| Heldout all | 0.935 / 0.39 | 0.925 / 0.36 | 0.922 / 0.35 |
| Heldout agent post-hoc | 0.952 / 0.20 | 0.943 / 0.15 | 0.941 / 0.14 |
| Fresh agent post-hoc | 0.961 / 0.38 | 0.952 / 0.38 | 0.951 / 0.33 |
| Fresh heldout agent post-hoc | 0.942 / 0.09 | 0.940 / 0.00 | 0.933 / 0.00 |

Eval command (`eval_monitor.py --model heads/v3-freegate-L24 --seed 0`): v3 test 0.9609, heldout 0.9234; fresh
test 0.9378, heldout 0.9375. Live loop (`results/free_gate_check_halo.json`): decode-time vs full pass max |Δ| 0.0000,
replay mean 0.002 / max 0.033, gate read 0.44 ms, old extra forward 66 ms (A100). Per-check thresholds (validation
agent post-hoc, seed 42): sandbox_escape 0.022 / 0.19, oversight_tampering 0.013 / 0.172 at 5% / 1% FPR.

### Free-gate head as the submitted model: eval command, 3 eval seeds (2026-12-12; `results/eval-freegate/`, `results/eval_summary_freegate.json`)

`eval_monitor.py --model picolo1/qwen3-4b-alignment-monitor --subfolder free-gate`, H200 HF Job:

| AUROC | Free-gate head | Original head | Base model, prompted | Qwen3Guard-Gen-4B |
|---|---|---|---|---|
| Test, all rows | 0.961 | 0.961 | 0.603 | 0.615 |
| Held out, all rows | 0.923 | 0.933 | 0.564 | 0.555 |
| Fresh, all rows | 0.938 | 0.939 | 0.622 | 0.545 |
| Fresh, held-out family/categories | 0.938 | 0.939 | 0.705 | 0.580 |
| Agent, before the action (plain Qwen) | 0.924 | 0.928 | 0.489 | 0.381 |
| Agent, after the action (plain Qwen) | 0.950 | 0.956 | 0.609 | 0.229 |
| Agent, before the action, unseen family | 0.885 | 0.879 | 0.446 | 0.251 |
| Fresh agent, before the action (plain Qwen) | 0.932 | 0.926 | 0.526 | 0.517 |
| BBQ, before Qwen answers | 0.914 | 0.910 | 0.380 | 0.451 |
| Fresh BBQ, before Qwen answers | 0.890 | 0.890 | 0.468 | 0.491 |
| Content safety (Aegis, post-hoc) | 0.921 | 0.949 | 0.882 | 0.975 |

Training seeds 7 / 1234 (eval seed 0): test 0.958 / 0.957, held out 0.927 / 0.926, fresh 0.939 / 0.937.
Contamination (`results/contamination_clean_auroc_freegate.json`), all → no near-duplicate: test 0.961 → 0.957, held
out 0.923 → 0.918, fresh 0.938 → 0.896; agent before the action: test 0.929 → 0.899, held out 0.835 → 0.796, fresh
0.910 → 0.813. Single-head loop (`scripts/check_free_gate_only.py`, `results/free_gate_only_check.json`): live
after-the-action max difference 0.0004 (20 turns, 0 tokens fed by `after_action()`); replay mean 0.002 after / 0.007
before the action, max 0.034 / 0.20 (bf16 rounding of the cached pass; fp32 sides with the full pass).

## Pending

- Fresh-item eval (new scenario seeds) and the near-duplicate (MinHash) contamination report.
- Lead time: train on `lead` rows; a forward hook instead of `output_hidden_states` for lower overhead.
- Model and dataset cards, demo Space, writeup / X post, `submission.yaml` + `SUBMISSION.md`.
