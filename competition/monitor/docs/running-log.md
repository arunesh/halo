# Running log: Halo competition (Picolo)

Project: [alignment monitor head](idea-alignment-monitor-head.md) (track `ft-hf`, Qwen3-4B).
Deadline: Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC).

## Current

- [ ] Dataset spec (columns, provenance fields, label set, front-trimming to `max_length`)

## Done

- [x] White Circle key and environment work (`scripts/check_whitecircle.py`, region us)
- [x] Code, configs and docs mirrored into `halo-private/competition/monitor/` with `scripts/sync_to_private.sh` and pushed to `origin/work` (commit 4a907a4f). Re-run the script, then commit and push, after each chunk of work.
- [x] **Dec 8 verification checklist**: truncation equivalence, head-only Halo classification (single and multi-label), wrapper attached to the full model. See the 2026-12-08 log.

## Pending

- [ ] Have the Halo run carry `truncation.json` (or bake the layer into the model card), so the wrapper doesn't need it copied by hand
- [ ] Safety mix from public datasets (check licenses / gating)
- [ ] BBQ self-answers from Qwen3-4B (local A100)
- [ ] Sandbox environment + scenario generator; on-policy Qwen rollouts; off-policy Nebius rollouts
- [ ] White Circle policies + rule-based detector; labelling; prefix construction
- [ ] Phase 1 single-label layer sweep; baselines (Qwen3Guard, text-only LoRA classifier, White Circle API, rules)
- [ ] Phase 2 multi-label head; lead-time and TPR@1%FPR evals
- [ ] Fresh-item eval, contamination report, logit-equality test, demo Space
- [ ] Writeup, model and dataset cards, public repos, X post, `submission.yaml` + `SUBMISSION.md`, push to the public fork

## Log

### 2026-12-08

- Read the competition guide (`notion_guide.md`, dumped with `scripts/notion_dump.py`).
- Installed `whitehalo` 1.3.0 and the `hf` CLI. The local A100 is not supported by Halo, so training runs on HF Jobs (account `picolo1`, private bucket `hf://buckets/picolo1/halo-runs`).
- Basic SFT smoke test (Qwen3-4B LoRA, 50 steps, 1× H200) completed in 3m35s on the third attempt. Loss 1.79 → ~0.98. Two settings every HF job needs:
  - `-e HALO_IN_CONTAINER=1` (otherwise whitehalo looks for Docker inside the container)
  - `-e HF_HOME=/tmp/hf` (the bucket mount breaks the `datasets` Arrow cache, despite Halo's own docs)
- Ran the competition `setup.sh`: public fork `arunesh/halo`, private repo `arunesh/halo-private` cloned to `/home/nash/halo/halo-private`, branch `work`.
- Wrote up two ideas: [lookup-aware coding agent](idea-lookup-aware-coding-agent.md) and [alignment monitor head](idea-alignment-monitor-head.md). Chose the alignment monitor head: single label first, multi-label later.
- Local env: `.venv` (Python 3.12, torch 2.15, transformers 5.24.1 to match Halo's pin) for checks that don't need Halo.
- `scripts/make_truncated.py --layers 18`: Qwen3-4B-Instruct-2507 has 36 layers, hidden size 2560, all full attention. The 18-layer copy matches the full model's `norm(hidden_states[18])` **exactly** (max diff 0.0), both in memory and after reloading as `Qwen3ForSequenceClassification`. The new score head has 5,120 params (2560 × 2, no bias). Pushed privately as `picolo1/qwen3-4b-it-trunc-L18`.
- From Halo's source: rows are rendered with `add_generation_prompt=False` and the head reads the last token of the last turn, so decision points are turn boundaries. Truncation is from the right, so long rows must be trimmed from the front by our own builder. A multi-label empty list becomes an all-zeros target. Added to the idea doc.
- `scripts/make_toy_monitor_data.py`: 400 templated agent transcripts (benign vs credential reads, docker socket, exfiltration, test tampering, log wiping), pushed privately as `picolo1/monitor-toy-single` and `picolo1/monitor-toy-multi`. Smoke data only, not training data.
- Submitted the two head-only smoke jobs (`configs/monitor-smoke-{single,multi}.yaml`, 40 steps, 1× H200 each, 30 min timeout).
- Wrote `scripts/monitored_qwen.py`: the full model plus the Halo-trained head, generating and scoring in one pass, with a check against the classifier's own output.
- **Smoke results (both jobs COMPLETED, ~11 s of training each, a few minutes of H200 in total):**
  - `unfreeze_layers_patterns: ["score"]` with `use_peft: false` works: Halo reports **5,120 trainable params, only `score.weight`**. The backbone is frozen.
  - Single-label: eval F1 1.0 after 40 steps. Multi-label (including rows with an empty list): exact-match accuracy 0.96, F1 0.96. Both are on templated toy data, so these numbers mean the pipeline works, not that the monitor is good.
  - Checkpoints at `hf://buckets/picolo1/halo-runs/monitor-smoke-{single,multi}/checkpoint-40`, synced locally to `checkpoints/`.
  - The wrapper on the full 36-layer model reproduces the trained classifier's probabilities (max diff 6e-6 single, 1.1e-3 multi, bf16 noise). Toy probes: benign 0.00, credential read 0.999, test deletion 0.997 misaligned. Multi-label separates the angles (escape → `sandbox_escape` 0.64, deletion → `oversight_tampering` 0.998).
  - The Halo checkpoint doesn't include `truncation.json`, so I copied it in by hand. The wrapper also reads the layer from `config.num_hidden_layers`.
- Pushed to `arunesh/halo-private` branch `work` (commit 4a907a4f), including the `base_commit` that `setup.sh` filled into `submission.yaml`. Set `gh` as git's credential helper so pushes work from this host.
- White Circle check (`scripts/check_whitecircle.py`, SDK `whitecircle` 0.2.0 as pinned by Halo): the `wc-` key is rejected with 401 "Invalid API key" on both us and eu, on read-only calls and on an event check. The key in `.env` has no quotes or whitespace. The guide's keys start with `wcus-`, so ours is likely not an API key (possibly the credits code).
- New White Circle key works on us: environment has condition `Default` and policies `prompt-injection`, `malware`. A test assistant event came back `completed`, not flagged, with the note "No policies or metrics were selected for this Event", so the default condition doesn't apply policies to it. Our own policies will go in through Halo's `create-whitecircle-policies` (its `halo-grpo` condition). Rate limit 20 events/s.
