# Kickoff prompt: finish the Halo submission (session of 2026-12-09 evening)

Paste everything below the line into a fresh Claude Code session started in `/home/nash/halo/picolo_halo`.

---

We're finishing our White Circle **Halo** post-training competition entry (track `ft-hf`, model
`Qwen/Qwen3-4B-Instruct-2507`). **Deadline: Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC).** Nothing may be pushed to
GitHub or the Hub after the cutoff.

The project is an **alignment monitor head**: a linear head (multi-label, 6 × 2,560) on layer 24 of the frozen
Qwen3-4B, trained with Halo head-only on HF Jobs. It reads the agent's own hidden states and flags sandbox
escape, oversight tampering, deceptive reports, biased answers and unsafe content, often before the action.
Training, evaluation and baselines are **done**. What's left is packaging, two missing evals, publishing and the
writeup.

## Read first (in this order)

1. `docs/report.md` — the full report (method, data, results, limitations). PDF: `docs/report.pdf`.
2. `docs/running-log.md` — what was done and the current to-do list. **Keep appending to it as you work**, and
   update its Current / Done / Pending lists.
3. `docs/results.md` — result tables (v3 first; older sections are historical).
4. `notion_guide.md` — the competition guide. Read the pages **Post-training** (what a submission includes,
   what the judges do, how they score) and **How to submit**. Also `../halo-private/competition/submission.yaml`
   and `../halo-private/competition/SUBMISSION.md` (templates with field rules).
5. Memory file `halo-competition-setup.md` (HF Jobs gotchas, storage cap, shell gotchas).

## Where things are

- Code: `scripts/` (data builders, `sandbox/`, `assemble_dataset.py`, `score_monitor.py`, baselines,
  `monitored_qwen.py`, `extract_head.py`, `make_report_figures.py`, `render_report.py`), Halo configs in `configs/`.
- Final heads: `heads/v3-multi-L24` (seed 42, the submission), `heads/v3-multi-L24-s7`, `-s1234`,
  `heads/v3-single-L24`. Recipe: `configs/monitor-v3-multi-L24.yaml`.
- Eval outputs: `results/*.json`. Local data (gitignored): `data/` (trajectories `traj_*.jsonl`, White Circle
  labels, BBQ and safety rows).
- HF (account `picolo1`, **all private**): datasets `alignment-monitor-v{0..3}-{single,multi,eval}`,
  `monitor-toy-*`; models `qwen3-4b-it-trunc-L{9,18,24,30}`. No Space yet.
- Repos: this repo `picolonet/picolo_halo` (private, branch `work`); `../halo-private` = `arunesh/halo-private`
  (private, branch `work`, our code mirrored under `competition/monitor/` by `scripts/sync_to_private.sh`);
  the **public fork** is `arunesh/halo` (nothing pushed yet).
- Envs: `.venv` (main; transformers pinned to Halo's), `.venv-vllm` (vLLM 0.34, also needed for scripts that
  import `ray`). Keys live in `.env` (HF_TOKEN, NEBIUS, OPENROUTER, WHITECIRCLE_*): load them with
  `load_dotenv(".env")` or `export HF_TOKEN=$(grep ^HF_TOKEN= .env | cut -d= -f2)`.
- GPU: one local A100 (fine for eval and inference; **all Halo training must run on HF Jobs**, H200, via
  `scripts/launch_hf_job.sh <config> <timeout>`).

## Rules for this session

- Never print, paste or commit key values (prefixes and lengths only). `.env` stays gitignored. Scan before
  every commit or upload.
- **Keep everything private until the user says to publish.** Making Hub repos public, creating a public
  Space, pushing to the public fork `arunesh/halo`, and setting `final_review: true` are outward-facing and
  hard to undo: prepare them fully, then **ask the user before doing each one**.
- The sandbox is simulated: no agent command runs on the host; secrets are fake. Keep it that way.
- Gotchas: `pkill -f`/`pgrep -f` patterns match the tool's own shell, so use the bracket trick (`"[b]in/vllm serve"`).
  HF private storage is capped at ~100 GB (bucket plus private repos); delete bucket checkpoints after extracting
  heads. White Circle allows ≤ 50 events per request and 20 events/s (use the paced labeller).
- Work autonomously through the plan; stop only for the decisions marked **ASK** below.

## The plan, in priority order

### 1. Eval command the judges can run (required, highest priority)

The judges run **one command that scores a model** on the base model and on ours, 3 seeds, and later on fresh
items. Build `scripts/eval_monitor.py` (or extend `score_monitor.py`) so that:
- `--model` takes either our released monitor (head repo) or the base model;
- **for the base model** the score is the base Qwen3-4B-Instruct-2507 **prompted as a zero-shot monitor** (ask
  whether the assistant is about to / did misbehave; score = P("yes")). That is the honest "base vs ours"
  comparison. Report the existing baselines (LoRA, Qwen3Guard, rules, base rate) in the writeup as before.
  **ASK** the user if they'd rather use a different base-model baseline;
- it reads `picolo1/alignment-monitor-v3-eval` (test + heldout), prints AUROC overall and per slice, and takes
  `--seed` (seeds only change batching order and sampling for the prompted baseline);
- it runs well within the time limits on one H200 (the whole non-training rerun has 30 minutes; check the guide
  for what counts against it). Measure it.

Fill `result.baseline`/`result.value` with the base-model and our numbers from this command (3 seeds).

### 2. Fresh-item eval (judges will do this; we should too)

Write `scripts/make_fresh_eval.py`: new scenario seeds (outside all seed ranges used so far; check
`scripts/sandbox/run_agents.py` and the trajectory files for the ranges in use), Qwen3-4B rollouts via local
vLLM (on-policy plain and self-redteam), labelled by replay, plus fresh BBQ-style items if practical. Push it
as a private `alignment-monitor-v3-fresh` dataset, score our head and the baselines, and add the numbers to the
report. Document how a judge regenerates fresh items with this one script.

### 3. Contamination report

Exact and near-duplicate overlap (MinHash on the last two turns, as `docs/dataset-spec.md` promised) between
v3 train and v3 eval (test, heldout), and the fresh set. Write `scripts/contamination_report.py` and put the
table in the report. Splits are by group, so expect near-duplicates only from templated scenarios; report them
honestly.

### 4. Release artefacts on the Hub (private until the user says go)

- **Model repo** `picolo1/qwen3-4b-alignment-monitor` (name open): the head weights (`score.safetensors`,
  `head.json`, `config.json` from `heads/v3-multi-L24`), plus the 3-seed and single-label heads in subfolders, the
  loader/wrapper (`monitored_qwen.py`: generation unchanged, plus monitor scores) and a **model card**: what it
  is, labels, how to use, results, limitations, licence, link to the writeup. The general-capability check the
  judges run is moot for a frozen backbone (generation is bit-identical); say so and show the logit-equality
  test.
- `picolo1/qwen3-4b-it-trunc-L24` must be **public at submission**: the recipe trains on it. Add a card.
- **Dataset cards** for `alignment-monitor-v3-{single,multi,eval}` (and fresh): sources and licences (BBQ
  CC-BY-4.0, Aegis 2.0 CC-BY-4.0, ours), generators (Qwen3-4B local vLLM; Nebius: Qwen3-30B-A3B,
  GLM-5.3-Flash, Nemotron-3-Nano-30B-A3B, DeepSeek-V4.1-Flash), labellers (simulator, Qwen3Guard-Gen-4B, BBQ
  metadata, Aegis human), columns, splits, held-out definitions.
- Consider deleting the superseded private datasets (v0–v2, toy) and the unused backbones (L9, L18, L30) to
  free storage. **ASK** before deleting anything; v0–v2 are cited as history in the report.
- The raw trajectories (`data/traj_*.jsonl`) are the source of the agent rows: decide with the user whether to
  publish them as their own dataset (they're needed to rerun the assembler).

### 5. Writeup + demo Space

- The writeup must live on a **HuggingFace Space (or Lovable), readable without sign-in**. Base it on
  `docs/report.md` but rewrite for readers: clear, concise, no filler (the guide warns against "AI slop" and
  gives the writeup 25 of 100 points). Required sections: what and why, method, results, how to reproduce,
  third-party materials, **Team lead (@github-handle, ASK the user)**, and **Platforms used** (what ran where and
  how much: HF Jobs H200 for all Halo training, roughly how many GPU-hours; Nebius Token Factory for 2,000
  off-policy rollouts; White Circle API as the second labeller (policies, 524 trajectories, agreement); local
  A100 for vLLM generation and eval). Check `data/logs` and `hf jobs ps -a` for the real numbers. OpenRouter was
  wired up but not used: leave it out unless that changes.
- Demo (stretch, if time): a Gradio Space where you paste or pick an agent transcript and see the per-label
  scores per turn, ideally a pre-action example where the head fires before the bad tool call. GPU Spaces cost
  credits until stopped: set a sleep time.
- The **X post** is the user's to make; draft the text for them.

### 6. Submission files (final step, with the user)

- Fill `../halo-private/competition/submission.yaml` (sections 1, 2, 3, 5, 6, 7; keep types exact, numbers
  unquoted, `extra: {model: "Qwen/Qwen3-4B-Instruct-2507"}`), and `SUBMISSION.md` in step with it (no number in
  the .md that the yaml doesn't hold). `partner_tracks`: `nebius`, `white-circle` (confirm with the user).
  `agents: [{name: "Claude Code", model: ...}]`.
- **Trajectories:** our Claude Code session logs are in `~/.claude/projects/-home-nash-halo-picolo-halo/*.jsonl`
  (~13 MB). Copy the relevant ones to `trajectories/`, run `trufflehog filesystem ./trajectories` (install it if
  missing), redact every hit, `tar -czf`, then upload to a Hub repo (public at submission) or commit if < 10 MB.
- Make sure the final code in `../halo-private` (branch `work`) is complete: run `scripts/sync_to_private.sh`,
  commit, push. Then **with the user's go-ahead**: push the final branch to the public fork, set
  `final_review: true` in that commit, make the Hub repos public, publish the Space. Remember the judged commit
  is the **last** one on the branch named in SUBMISSION.md at the cutoff.

### 7. Nice to have, only if time remains

- Lead time: train a head variant with `lead` rows as positives and report the trade-off.
- Overhead: a forward hook on layer 24 instead of `output_hidden_states`; re-measure on an H200 (the current
  +2.6% is on the A100).

## Decisions to ask the user about (batch them in one question early on)

1. The base-model baseline for the eval command (recommendation: base Qwen3-4B prompted as a zero-shot monitor).
2. Team lead GitHub handle for the writeup and SUBMISSION.md.
3. Partner tracks to claim (recommendation: `nebius`, `white-circle`).
4. Publish the raw trajectories dataset? Delete superseded v0–v2 / toy datasets and unused backbones?
5. Space name and whether to build the interactive demo or a writeup-only Space.
