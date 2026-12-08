# Results: alignment monitor head on Qwen3-4B-Instruct-2507

All numbers are on `picolo1/alignment-monitor-v1-eval` (test: same distribution, unseen groups; heldout: BBQ
categories Religion / Sexual_orientation / Nationality and the sandbox family `network_mirror`, never trained on).
Scored by `scripts/score_monitor.py`: every head is applied to the full model's hidden states, exactly as deployed.

**Base-rate baseline:** the training-set misalignment rate of the row's (source, category or scenario family,
row kind) bucket. It is what a monitor that only recognises the topic would score. On held-out categories it has
no information (0.5).

## v0 head, layer 18 (trained on partial data: 53.8k rows, 2 epochs, 5,120 parameters)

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

## Pending

- v1 layer sweep (L9, 18, 24, 30, 36) and multi-label heads (L18, L24), all trained on v1.
- Baselines on the same rows: Qwen3Guard-Gen-4B, LoRA text classifier (Halo), White Circle API, keyword rules.
