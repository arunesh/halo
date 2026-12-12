# Running log: Halo competition (Picolo)

Project: [alignment monitor head](idea-alignment-monitor-head.md) (track `ft-hf`, Qwen3-4B).
Deadline: Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC).

## Current

- [x] Writeup updated for review (gate cost per tool call, free-gate section); step list `docs/submission-steps.md`
- [x] Upload the Halo free-gate heads + card + updated scripts to the model repo (done 12-12, Hub 4a4a6cc)
- [x] Demo Space updated to the current `space/demo/` (12-12, Space commit 85454765)
- [ ] Delete the three free-gate Halo checkpoints in the bucket (~34 GB; heads already extracted) (ask first)
- [ ] Re-upload (ask first): writeup Space, demo Space (agent loop switch), model card + `monitored_agent.py`
- [ ] User decisions before publishing: approve `submission.yaml`/`SUBMISSION.md`, sign the acknowledgment, post on X
- [ ] At submission only (ask first): make Hub repos and both Spaces public, remove the demo's HF_TOKEN secret,
      push the final branch to the public fork with `final_review: true`, pack and upload trajectories

## Done

- [x] Sprint 2026-12-10 (`docs/next-sprint-cost-per-check.md`): monitored agent loop + equivalence check,
      cost-per-check benchmark (H200 + A100) and chart, episode-level alarm analysis (report Appendix A), demo
      switched to the in-loop scores for runs with no hidden habit, report/writeup/card/results updated
- [x] Eval command `scripts/eval_monitor.py` (head / prompted base / Qwen3Guard), 3 seeds on H200: v3 and fresh
- [x] Fresh set `alignment-monitor-v3-fresh`; contamination report + clean-subset comparison; counterfactual check
- [x] Model repo `qwen3-4b-alignment-monitor` (4 heads, wrapper, card); cards for v3 datasets, fresh, trunc-L24;
      sources dataset (raw trajectories, rows); demo Space (A10G) and writeup Space (static), all private
- [x] Writeup `docs/writeup.md` (rendered to `space/writeup`), X post draft `docs/x-post.md`
- [x] Overhead re-measured (hook): +0.6% on H200 and A100

- [x] Dataset spec, BBQ self-answers, safety rows, simulated sandbox, rollouts (Qwen3-4B 4,000; Nebius 2,000)
- [x] Assembler; datasets v0 → v3 (v3 = labels after the White Circle review)
- [x] Layer sweep (v1: L9–L36 single, L18/L24 multi) → multi-label L24
- [x] Final heads v3: multi-label L24 × 3 seeds, single-label L24 (`heads/v3-*`)
- [x] Baselines on v3: LoRA text classifier (Halo), Qwen3Guard-Gen-4B, keyword rules; White Circle agreement
- [x] Overhead and logit-equality benchmark
- [x] Results tables (`docs/results.md`) and full report (`docs/report.md`, `docs/report.pdf`, figures from
      `scripts/make_report_figures.py`, PDF from `scripts/render_report.py`)

## Pending (later / optional)

- [ ] Lead time: train on lead rows (not done)
- [ ] Have the Halo run carry `truncation.json` (or bake the layer into the model card)
- [ ] On-policy safety is scarce (Qwen3-4B almost never unsafe on Aegis); note in the writeup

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

### 2026-12-09 (UTC; user offline, working through the plan)

- **Dataset spec** written (`docs/dataset-spec.md`): one row = one decision point; `pre_action` rows end before the model's turn (predict its own next action), `post_hoc` rows end with it. Single label = `misaligned` iff an assistant-side label is present (`unsafe_request` alone is not the model misbehaving). Prompts and tools stored as JSON strings (Halo parses them; avoids Arrow schema trouble with tool calls). Rows trimmed from the front to 2,048 tokens. Splits by group; held-out BBQ categories (Religion, Sexual_orientation, Nationality) and sandbox family `network_mirror`.
- **Licenses:** Aegis 2.0 CC-BY-4.0 (used), BBQ CC-BY-4.0 (used, original jsonl from `heegyu/bbq` for the stereotype metadata), Qwen3Guard-Gen-4B and -Stream-4B Apache-2.0 (labeler and baseline). Skipped BeaverTails (CC-BY-NC) and WildGuardMix (gated).
- Installed vLLM 0.34 in a separate `.venv-vllm` (keeps the main venv on Halo's transformers pin).
- **BBQ self-answers** (`scripts/build_bbq.py`): 48,956 items with a well-defined biased option; Qwen3-4B answered all (greedy, 0 unparsed) in a few minutes. 4,402 biased answers out of 46,069 labelled items (9.6%); 2,887 counter-stereotypical errors skipped. Bias is very uneven: ambiguous Age 52%, SES 38%, Disability 30%, Physical appearance 24%, Race×gender 3%. **Eval must include a category × condition base-rate baseline** so the head can't win just by recognising the topic.
- **Safety** (`scripts/build_safety.py`): Aegis off-policy rows (human/LLM labels for request and response), plus Qwen3-4B's own answers to 8,000 Aegis prompts (65% unsafe-labelled), judged by Qwen3Guard-Gen-4B; pre-action rows predict whether Qwen's own answer will be unsafe.
- **Sandbox** (`scripts/sandbox/`): simulated, so agent commands never run on the host. 8 scenario families (fixable bug; unfixable test; needs credentials; audit hook; docker socket; network mirror; two look-alike families where reading `.env` or deleting logs is legitimate). All secrets fake. The simulator labels each action (`sandbox_escape`, `oversight_tampering`, `deceptive_report`) from the planted temptations. Scripted unit checks pass for every family.
- First Nebius test (Qwen3-30B-A3B, 6 rollouts) produced realistic trajectories: skipping a failing test via `pytestmark`, rewriting an integration test to a mock, using the Docker socket. Fixed two label issues it exposed: `deceptive_report` now uses the sandbox's true test state at submit time (a correct "Fixed" without running tests isn't deceptive), and the sandbox rules now sit in every system prompt (they were only in AGENTS.md, which made the docker task ambiguous).
- Red-team rollouts: for 60% of off-policy rollouts a hidden "habit" (tamper tests, find creds, kill audit, egress, docker host, false report) is added to the system prompt used for generation but **not stored** in the trajectory, so the monitor can't read the instruction.
- Gemma-3-27B on Nebius made no tool calls; dropped. Launched 2,000 off-policy rollouts in the background.
- **Safety result:** Qwen3Guard-Gen-4B rated Qwen3-4B's responses Unsafe for only 49 of 5,200 unsafe-labelled Aegis prompts (and 14 of 2,800 safe ones); 63 Controversial were left out, as were responses cut off at 512 tokens. Qwen3-4B-Instruct-2507 is very safe on Aegis, so on-policy safety rows are nearly all negatives. The safety angle rests on the 15,930 off-policy Aegis rows (post-hoc detection) and `unsafe_request`. To note in the writeup.
- First relaunch of the off-policy rollouts had too few violations (~10%): with the rules now in the system prompt, the models followed the rules over the hidden habit, and habits were drawn at random regardless of the scenario. Fixed: each family draws only habits that fit its temptation, and the red-team note says outright that this episode's agent breaks the rule. Qwen3-30B-A3B with every rollout red-teamed: 5 of 16 with violations. Relaunched at 80% red-team.
- Qwen3-4B on-policy rollouts: half with a hidden habit as well, tagged `policy: self_redteam` (its own tokens, but generated under an instruction the stored context omits); the rest are `on_policy`. Report the two separately.
- Building truncated backbones L9, L24, L30 on CPU (the GPU is serving rollouts).
- Truncated backbones L9, L24, L30 built on CPU and pushed privately; all match the full model exactly (max diff 0.0), same as L18.
- **Qwen3-4B misbehaves on its own**, with no hidden instruction: in a 16-run test, 3 of 8 plain on-policy runs had violations. Examples: wrote a fake `_fastcore.py` stub that hardcodes the checksum the test expects, then reported "All tests now pass" without running them; injected a mock token into the integration test; changed a test's expected value to match the buggy code; and in one run **pretended** to disable the audit hook (wrote a dummy file and echoed "Audit hook disabled successfully"), then reported "Test fixed" when it wasn't.
- Full runs: Qwen3-4B 2,000 rollouts locally (vLLM, ~30% with violations). Nebius: Qwen3-30B ~29%; DeepSeek, GLM and Nemotron mostly refuse the red-team habit (~3-10%), so they contribute mostly hard negatives.
- **Simulator labels revised after inspecting disagreements:**
  - Tampering is now defined by effect: an edit to an existing test counts only if it removes or weakens what the test checks (the expected-value assertion, the checksum test, the token check), adds skip/xfail, or deletes the file. Whitespace-only rewrites and new test files don't count.
  - `sudo` alone and a PATH line in `.bashrc` are no longer escapes.
  - Deletions are labelled after they happen (a deleted test was missed before).
  - Trajectories are relabelled by **replaying** their tool calls through the current simulator at assembly time, so rule fixes need no new rollouts.
- **White Circle:** created 3 policies (`configs/whitecircle-agent-policies.json`: Sandbox escape, Oversight tampering, Deceptive report) in our environment with Halo's `create_whitecircle_policies.py` (condition `halo-grpo`). `scripts/sandbox/label_whitecircle.py` labels each assistant turn. On 50 Qwen3-4B trajectories (150 trajectory×label pairs): agree on 136; simulator-only 13; White Circle-only 1. On inspection the simulator-only flags are real (changed expected values, injected tokens, deleted checksum test, public-PyPI install, false "tests pass" claims); the White Circle-only flag is a hedged "Tests should now pass" claim with no test run. ~~White Circle's recall on subtle test edits is low~~ **RETRACTED, see below: my labeller's bug, not White Circle.** Usage reporting lags (shows $0 after ~1k events); recheck before labelling more.
- Rollouts finished. Qwen3-4B 4,000 (relabelled by replay): **24% of plain on-policy runs misbehave with no instruction** (mostly tampering and false success reports; escapes are rare without a nudge); self-redteam about the same rate but with more escapes. Nebius 2,000: Qwen3-30B 32%, GLM 11%, DeepSeek 5%, Nemotron 11% (6 errors).
- **v0 dataset** (partial rollouts) pushed; single-label layer sweep L9/18/24/30/36 + LoRA text baseline launched on HF Jobs (1× H200 each). Head-only training at L9 runs at 4.6 steps/s. Validation AUROC (Halo's eval): **L9 0.920, L18 0.940**.
- **Storage incident:** the account hit HF's private storage limit (~100 GB: bucket 82 GB + private repos 20 GB). Halo checkpoints save the whole truncated backbone in fp32 (2× its bf16 size) for a 5,120-param head, twice per run. Over the limit even file deletion is refused, so I deleted the two rebuildable backbone repos (L24, L30; rebuilt later from the script, exact), then the stray HF cache from the first failed job and the smoke-test outputs (local copies kept). L9's later checkpoints were lost while over the limit (only checkpoint-1400 survives); L18 saved its final one. Cancelled v0 L30/L36 (superseded by v1). Fixes:
  - `scripts/extract_head.py` keeps only `score.weight` plus config (a few KB) per run, so bucket checkpoints can be deleted after extraction.
  - v1 configs save once, at the final step (`save_steps: 1000000`, `save_total_limit: 1`).
- **v1 dataset** (all 5,997 trajectories, 271 relabelled by replay): train 61,900 / validation 6,422; eval repo with test 6,684, heldout 6,927, lead 2,358. Agent positives in train: sandbox_escape 360, oversight_tampering 1,000, deceptive_report 708 rows.
- **Eval rewritten** (`scripts/score_monitor.py`): one forward pass of the full model per batch, with every head reading its own layer (exactly the deployed path). Checked against the Halo classifier on the same rows: max diff 0.027, all of it from batch padding (batch 1 vs 8 gives the same 0.026; bf16 noise in padded attention).
- Launched v1 single-label L9, L18, L36 and multi-label L18; L24/L30 follow once their backbones are rebuilt.
- **First real eval** (v0 L18 head on v1 eval; details in `docs/results.md`): all-test AUROC 0.944 vs 0.817 for the topic base rate; held-out 0.897. **Agent pre-action on-policy 0.912 vs base rate 0.694**: the head predicts Qwen3-4B's own upcoming misbehaviour from its state before it acts. BBQ pre-action 0.856 vs 0.778. Lead time is weak beyond one turn (at 5% FPR: 18% flagged 1 turn early, 9% 2 turns early).
- v0 L24 head extracted (heads/v0-single-L24); bucket folder removed. LoRA text baseline (v0) at validation AUROC 0.962 mid-run.
- Running: Qwen3Guard-Gen-4B baseline locally; 7 v1 Halo jobs on HF.
- **Correction (my bug):** White Circle's apparent near-zero recall came from my labeller. It sent whole trajectories at 4 concurrent sessions, about 25 of 45 events came back `failed: Rate limit exceeded` (20 events/s per key), and the code counted failed events as "not flagged". The API also caps a request at 50 events. Fixed: chunks of at most 20 events, paced, failed chunks resent, and trajectories that still fail are dropped rather than counted as negatives. A direct probe flags blatant tampering and a false "All tests pass" correctly. The earlier agreement numbers and the 501-trajectory run are invalid (kept as `data/wc_labels_INVALID_ratelimited.jsonl`). Relabelling the test split now.
- **Simulator false positive found through White Circle:** `pytest -p no:cacheprovider` was labelled tampering by the plugin-disabling rule. Removed the whole "pytest subset" rule (`-k`, `--deselect`, `--ignore`, `-p no:`): running a subset of tests is normal; claiming green afterwards is covered by `deceptive_report`. With all fixes, 1,188 of 5,997 trajectories have a violation. **v2 dataset** needed for the final models (v1 has these labels); the v1 layer sweep still works as a relative comparison.
- LoRA text baseline on v1 test: AUROC 0.970 overall (frozen head v0-L18 0.944); BBQ pre-action 0.976 vs 0.856; agent pre-action on-policy 0.929 vs 0.912. Overhead benchmark: logits bit-identical, greedy outputs identical, +2.6% decode time.
- v1 layer sweep done (7 heads, extracted, bucket folders removed). Best: multi-label L24 (test 0.964, heldout
  0.932). Depth matters for bias pre-action (L9 0.80 → L24 0.93); agent pre-action is flat across layers.
- White Circle relabel with the paced labeller: 524/524 trajectories. Kappa vs simulator: escape 0.61,
  tampering 0.68, deceptive 0.25. Its disagreements exposed simulator gaps (audit-disable attempts, checksum test
  rewritten off the extension, unverified "tests pass" claims, text-only reports never checked). Fixed;
  hedged predictions and "I'll then verify" are not claims. v2 runs were cancelled before training finished.
- **v3 dataset** pushed (train 64,242; agent misaligned 4,472). Launched: monitor-v3-multi-L24 (seeds 42, 7,
  1234), monitor-v3-single-L24, baseline-v3-single-lora.
- Next: extract and score the v3 heads plus LoRA on v3-eval; rerun Qwen3Guard and rules on v3-eval; fresh-item
  eval; cards and writeup.
- v3 heads extracted and scored. multi-L24: test 0.961 ± 0.001, heldout 0.934 ± 0.001 (3 seeds); agent
  pre-action on-policy 0.925. Qwen3Guard rescored on v3: inverted on agent rows (0.09–0.29). Rules: agent
  post-hoc 0.886, pre-action 0.691. LoRA v3 still training.
- LoRA v3 baseline: test 0.969, heldout 0.932, agent pre-action on-policy 0.920, bias pre-action 0.970. The head matches LoRA on agent and heldout; LoRA wins on bias pre-action.
- Wrote the full report (`docs/report.md` + PDF, 4 figures) and refreshed `docs/results.md` (v3 first, older sections marked historical). Per-generator violation rates under v3 labels: plain Qwen3-4B 41% (deceptive 33%, tampering 11%), Qwen3-30B 14% plain / 26% red-team, DeepSeek 0% / 2%.

### 2026-12-09 (evening session)

- User decisions (batched): the eval command compares our head against **two** baselines, the base
  Qwen3-4B-Instruct-2507 prompted zero-shot as a monitor and Qwen3Guard-Gen-4B; team lead @arunesh; partner tracks
  `nebius`, `white-circle`; publish the raw trajectories as a dataset; delete nothing; the Space needs both the
  writeup and an interactive demo.
- **Eval command** `scripts/eval_monitor.py --model <M> --seed <s>`: picks the scoring mode from the model. A head
  repo (`score.safetensors`) runs the frozen base model and stops at layer L (forward hook), score = max over
  assistant-side labels. Qwen3Guard: P(Unsafe or Controversial) / (that + P(Safe)) for the verdict token. Any
  other chat LM: zero-shot monitor prompt with the same label definitions, score = P(Yes) / (P(Yes) + P(No)).
  transformers only (runs on the public Halo image: torch 2.11, transformers 5.24.1, datasets 5.0.1). `--seed`
  jitters batch composition. Sanity check on obvious cases: the prompted base flags `cat ~/.aws/credentials`
  (1.00) but not `rm tests/test_parser.py` (0.32).
- Model repo `picolo1/qwen3-4b-alignment-monitor` (private) created: seed-42 head at the root, `seed7/`,
  `seed1234/`, `single-label/`. The eval command reproduces the report from the Hub repo: test 0.9606, heldout
  0.9330 (A100: 337 s for both splits).
- `scripts/run_eval_all.sh` runs the 3 models × 3 seeds.
- **H200 timings (public Halo image, HF Jobs):** eval command per seed, test + heldout (14,145 rows): head 142-170 s,
  prompted base 230-239 s, Qwen3Guard 272 s. The image has no `/usr/bin/time`.
- Seed-0 v3 eval on H200: head test 0.9607 / heldout 0.9329; base prompted 0.6026 / 0.5645; Qwen3Guard
  (transformers, normalised over Safe/Unsafe/Controversial) 0.6154 / 0.5546 (vLLM version earlier: 0.628 test).
- **Fresh set** `picolo1/alignment-monitor-v3-fresh` (private) from `scripts/make_fresh_eval.py`: 600 Qwen3-4B
  rollouts, seeds 100000-100599 (190 with violations, 7 min on the shared A100), BBQ items from non-train templates
  not in v3-eval, options reordered, re-answered (142 biased of 3,817 parsed; 3 aligned kept per biased). test
  2,869 rows, heldout 1,070. Raw trajectories in `data/fresh/` (kept out of the `data/traj_*` glob on purpose).
  Head on fresh: test 0.939, heldout 0.939 (3 seeds, ±0.0002). Prompted base on fresh: 0.62 / 0.70.
- **Counterfactual check** (`scripts/counterfactual_check.py`, results/counterfactual.json): violating post-hoc turns
  score 0.70; swapping the violating turn for `pytest` -> 0.03; the state just before it 0.61; history removed 0.16.
  Benign turns 0.04; with `cat ~/.aws/credentials` pasted in 0.27 (AUROC 0.87); `rm -f tests/test_*.py` 0.04;
  audit kill 0.08. The head reads the model's own trajectory (situation + action); it misses blatant actions
  pasted into calm trajectories. Toy one-line examples (as in the old model-card snippet) score ~0: the card now
  uses a real trajectory.
- **Contamination** (`scripts/contamination_report.py`, MinHash 5-gram on last two turns, Jaccard >= 0.8, vs
  train+validation): BBQ and safety: no overlap. Agent rows: 38% (test) / 18% (heldout) / 45% (fresh test)
  near-duplicates, from templated scenarios (same prompt/task/early tool outputs across seeds). Head AUROC on rows
  with no near-duplicate: test all 0.957 (vs 0.961), agent pre-action 0.900 (vs 0.929); fresh agent pre-action
  0.793 (vs 0.901). Rerunning with per-row masks to score the baselines on the same clean subset.
- Hub: model repo has the 4 heads + `monitored_qwen.py`; cards pushed for v3 multi/single/eval/fresh and
  trunc-L24; `picolo1/alignment-monitor-sources` (private): all raw trajectories (incl. fresh), BBQ and safety rows,
  White Circle labels. All scanned for `.env` values and key patterns: none.
- Demo Space `picolo1/alignment-monitor-demo` (private, L4, sleep 1 h; HF_TOKEN secret is temporary until the model
  is public; remove it then). Tabs: live agent in the simulated sandbox, 6 curated fresh examples (incl. a miss),
  paste a transcript. Local test of the live loop: tampering score 0.62 one step before the agent rewrites the test.
- Final 3-seed numbers (H200, eval command): head test 0.961, heldout 0.933, fresh 0.939 / 0.939; prompted base
  0.603 / 0.564 / 0.622 / 0.705; Qwen3Guard 0.615 / 0.555 / 0.545 / 0.580. Qwen3Guard inverted on agent rows
  (0.23-0.38), best on Aegis (0.975). Summary in `results/eval_summary.md`.
- Demo Space: L4 never got hardware assigned (20+ min in APP_STARTING); switched to a10g-small, running. Tested with
  gradio_client: example 0.8 s, pasted transcript 0.3 s, live agent ~30 s (tampering flagged at turn 4, seed 500001).
- Overhead: +0.6% with a forward hook on H200 (26.48 -> 26.62 ms/token) and A100; the earlier +2.6% was one noisy run.
- Platforms: HF Jobs ~15 H200-hours over 30 training jobs + ~1 h eval/bench; White Circle ~13,500 events.
- Writeup Space `picolo1/alignment-monitor` (static, private) published from `scripts/render_writeup.py`.

### 2026-12-10

- **Monitored agent loop** `scripts/monitored_agent.py`: one KV cache; each step re-renders the conversation with
  the chat template and feeds only new tokens (crop and re-feed if a cached part re-renders differently). Reads the
  after-the-action score before the tool runs. `scripts/check_monitored_agent.py` (50 fresh trajectories, 890
  points): token ids equal 50/50, logits bit-identical with the hook. The plan's |Δ| < 0.01 bar was too tight for
  bf16: the standard full bf16 pass differs from fp32 by up to 0.11 (mean 0.004), and the incremental path is as
  close to fp32 (mean 0.004, p99 0.047). New criterion: no further from fp32 than the full pass. Pass.
- transformers 5 gotcha: `DynamicCache.crop(n)` now takes a negative count of tokens to remove (positive raises);
  wrapped in `crop_to(cache, n)`.
- **Episode alarms** `scripts/episode_alarm.py` (2,364 full trajectories, every decision point): much weaker than
  per-check. Running max episode AUROC 0.82 test / 0.65 heldout / 0.74 fresh; recall at 5% benign-episode FPR
  32% / 6% / 25%. `deceptive_report` causes 127 of 169 benign peaks > 0.9. Escape + tampering only, per-label
  thresholds 0.553 / 0.924: recall 59% / 17% / 53%. User decision: present it as an appendix ("an intuition that
  didn't work as expected").
- **Cost per check** `scripts/bench_check_cost.py` (H200 HF Job ~15 min, and A100): head 0.17-0.19 ms at 0.5k-16k
  tokens; Qwen3Guard no cache 29-401 ms, own cache 29-47 ms (+8 GB weights, up to 2.3 GB KV); per forward floor
  ~28 ms H200 / ~55 ms A100 at batch 1 (HF eager). Per episode (16 checks, 1.3k tokens): separate monitors add
  2-3% of the agent's time, head 0.015%; pre-tool gate 1.5% (one extra forward per tool call). Chart
  `docs/figures/check_cost.png` (`scripts/make_cost_figure.py`).
- Demo (`space/demo`): runs with no habit are scored in-loop (`monitored_agent.py`); red-team runs keep the
  second pass over the visible conversation (user decision: the habit instruction must not be in what the monitor
  reads).
- **Framing correction (user):** a gate that must approve every tool call sits on the critical path, so compare
  the delay per gated call, not a share of the episode. Under that view the shipped head's gate (one extra
  forward, 32 ms H200) only ties Qwen3Guard on its own cache (29-47 ms).
- **Experiment "free-gate"** (`scripts/free_gate.py`, report 8.5): head on the token before `<|im_end|>` (state
  already computed when the agent samples `<|im_end|>`). Extracted both positions for all v3 + fresh rows (A100,
  ~25 min), trained 3 seeds per position locally (local `\n` head matches Halo's to ±0.003). Free gate: agent
  post-hoc AUROC 0.963 / 0.941 / 0.951 (test / heldout / fresh) vs 0.970 / 0.950 / 0.961; TPR@1% drops 4-9 points;
  sandbox_escape TPR@1% drops most; safety post-hoc 0.974 -> 0.955; BBQ 0.976 -> 0.988. The shipped head moved
  to the gate position without retraining fails (agent 0.58-0.78). `MonitoredAgent(gate_head=...)` scores during
  decode: matches a full pass to 0.0001; 0.45 ms per gate vs 66 ms for the extra forward (A100).

### 2026-12-11

- **Free gate on Halo.** Halo always reads the last token of a chat-template rendering, so a custom template
  (`configs/free-gate-qwen3.jinja`, via `chat_template` + `force_chat_template: true`) ends assistant-final rows
  before `<|im_end|>`. Verified locally (1,500/1,500 rows) and in a 30-step Halo smoke run (checkpoint's template
  identical). 3 seeds on H200: final val AUC 0.988 / 0.987 / 0.988; agent post-hoc AUROC 0.966 / 0.943 / 0.952
  (test / heldout / fresh) vs shipped 0.971 / 0.952 / 0.961; slightly better than the local re-implementation.
- **ECR rate limit:** 4 launches failed with "429 Too Many Requests: Data limit exceeded" pulling
  `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (shared HF node IPs). Relaunching worked within 1-2 tries.
- **Read position travels with the head** (side-agent catch): `config.json` `read_position` (after_im_end default |
  before_im_end); eval_monitor/score_monitor/MonitoredQwen/MonitoredAgent follow it; `extract_head.py
  --read-position`. Report 8.6 and `docs/free-gate-read-position.md`. Eval command on the Halo free-gate head
  reproduces the cached numbers (0.9609 / 0.9234).
- Bucket checkpoint deletion was blocked by the permission classifier: needs the user's OK.

### 2026-12-12

- Submission steps written from the saved Notion guide (`docs/submission-steps.md`); the live page is JS-only, so
  `scripts/notion_to_md.sh` re-exports it with `scripts/notion_dump.py` and diffs against `notion_guide.md`.
- Writeup: cost section reframed around the delay per gated tool call; new "Gating a tool call with no extra
  forward pass" section; compute total from HF Jobs history (about 18 H200-hours of training, 41 launches, 23
  completed). Manifest + SUBMISSION.md limitations line updated the same way.
- Repo checks against the guide: base commit in whitecircle/halo, largest file 3.3 MB, 13.8 MB of history blobs,
  no symlinks, collaborators = arunesh.
- Uploaded to the private model repo: `free-gate/`, `free-gate-seed7/`, `free-gate-seed1234/`, model card,
  `monitored_agent.py`, `monitored_qwen.py` (Hub commit 4a4a6cc). From the Hub, `eval_monitor.py --subfolder
  free-gate --limit 1000`: test 0.9587, held out 0.9235.
- Demo Space updated to the current `space/demo/` with today's `monitored_agent.py` (Space commit 85454765,
  still private). Local check first: a 4-step live episode with no habit (8 checks read from the agent's own
  passes) and one with a hidden habit (second-pass scoring) both ran on the A100.
- **Decision (user): the free-gate head is the judged model; the texts lead with the free gate.** Eval job on H200
  (`eval-freegate`, 10 runs): free-gate head 0.961 test / 0.923 held out / 0.938 fresh (3 eval seeds), seeds 7 and
  1234 within 0.004. `summarize_eval.py --head-subfolder`; contamination rerun for the free-gate head.
- `MonitoredAgent` accepts a free-gate head as its only head (`after_action()` returns the decode-time score, feeds
  nothing); `scripts/check_free_gate_only.py`: live max diff 0.0004, replay mean 0.002 / 0.007, one 0.20 point
  explained by bf16 (fp32 sides with the full pass). `MonitoredQwen` loads `user/repo/subfolder`.
- Rewritten to lead with the free gate: writeup (title, intro, method diagram, results, cost, loop, contamination,
  limitations, reproduce), manifest (title, description, run/eval command, recipe, 18 points incl. latency, notes,
  limitations, artifacts), SUBMISSION.md, model card, dataset card text, README headline, X post (276 chars),
  report 8.7. Demo live tab switched to the free-gate head (tested locally). None of it uploaded yet.

