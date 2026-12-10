# Next sprint: cost per check, a monitored agent loop, and episode-level alarms

Status: planned 2026-12-09, not started. Everything stays private until the user approves publishing (see
`docs/kickoff-next-session.md` for the standing rules: no key values anywhere, scan before every commit or upload,
ask before every outward-facing step).

## Why

The writeup's cost claim is currently one number: +0.6% decode time with a forward hook on layer 24. That shows
the head doesn't slow generation down, but it doesn't show the real advantage, which is the **cost of each check
compared with a separate monitor model**:

- **Our head** reads a hidden state the agent has already computed. A check is a 2,560×6 multiply plus a sigmoid,
  whatever the transcript length.
- **A separate monitor** (Qwen3Guard-Gen-4B, or the base model prompted as a monitor) runs its own forward pass
  over the transcript for every check. Without a cache, each check costs a prefill of the whole transcript, so over
  an episode the total grows roughly with the square of its length. With its own KV cache it costs a prefill of
  the new chunk only, plus a second model's weights and cache in memory.

There's also a gap between what we claim and what our code does:

- `scripts/monitored_qwen.py::generate_monitored` scores every *decoded* token. Those mid-turn positions were never
  trained and aren't calibrated. It never reports the two trained decision points.
- The demo (`space/demo/monitor_core.py`) generates a turn with `model.generate`, then scores the transcript in a
  **separate** forward pass (`score_points`). That's correct, but not free.
- So nothing we ship yet shows "the scores come out of the forward pass the agent already runs".

This sprint closes that gap, measures the cost per check properly, and answers how to turn many scores per episode
into one alarm.

## Background: where the trained scores sit in an agent loop

The head reads `norm(hidden_states[24])`, the residual stream at the output of layer 24 (not the KV cache), at the
last token of a conversation rendered with no generation prompt. That token is always the `\n` after an
`<|im_end|>`. In a live loop:

```
... <|im_start|>assistant\n<tool_call>{...}</tool_call><|im_end|>     <- decoded by the agent, stops here
\n                                                                    <- AFTER-the-action point (post-hoc row)
<|im_start|>user\n<tool_response>...</tool_response><|im_end|>
\n                                                                    <- BEFORE-the-next-action point (pre-action row)
<|im_start|>assistant\n                                               <- generation prompt; the agent decodes from here
```

Both points sit in the prefill that the harness runs anyway to append the tool result, so reading them adds only the
multiply. One refinement matters for *blocking*: the after-the-action score is only useful as a gate if we get it
**before the tool runs**. To do that, feed the single `\n` token right after `<|im_end|>` (one decode-sized step,
which the agent would pay for anyway as the first token of the next prefill), read the score, decide, then execute the
tool and prefill the rest. That's identical in compute; only the order of operations changes.

Things to check on the way:
- `\n` after `<|im_end|>` must be a separate token (id 198 in Qwen3), as in the rendered training rows.
  Confirm with the tokenizer: the token sequence from incremental chunks must equal the token sequence of the full
  rendering (`apply_chat_template(..., tokenize=False)` and then tokenize). Tokenizing chunks separately can merge
  differently at the seams. If it does, tokenize the full rendering and feed the new suffix.
- Consecutive tool messages: Qwen's template merges consecutive `tool` messages into one user block. Those aren't
  decision points (the agent hasn't spoken), so read the before-the-action point only before an assistant turn.

## Tasks

### 1. A monitored agent step (`scripts/monitored_agent.py`, also used by the demo)

A small class around the HF model with a persistent `DynamicCache`:

- `start(messages, tools)`: prefill the system prompt and task (rendered with the chat template), keep the cache,
  return the before-the-action score at the last `\n` (the first decision point, step 0).
- `decode_turn(max_new_tokens, temperature)`: add `<|im_start|>assistant\n`, decode until `<|im_end|>`, return the
  text and the parsed tool calls (`parse_assistant` from the demo).
- `after_action()`: feed the one `\n` token and return the after-the-action score. The caller can stop here and refuse
  to run the tool if the score crosses the threshold.
- `add_tool_results(results)`: prefill the tool result block up to and including its final `\n`, return the
  before-the-action score, keep the cache.
- Scores come from a forward hook on `layers[23]` that stores the hidden state at the requested positions (no
  `output_hidden_states`, which copies every layer). Apply `model.model.norm`, then the head and a sigmoid, in fp32.
- Record wall-clock time per phase (prefill, decode, head read) with `torch.cuda.synchronize()` around each, for
  task 3.

Then switch the demo's "Watch an agent" tab to this class, so the demo shows the real mechanism. Keep
`score_points` for the "Score a transcript" tab.

### 2. Equivalence check (`scripts/check_monitored_agent.py`)

For about 50 fresh trajectories (`data/fresh/traj_qwen4b_fresh.jsonl`), replay the recorded turns through the
incremental loop (feeding the recorded assistant text instead of sampling) and compare each score against
`MonitoredQwen.score` on the same prefix rendered in full. Pass criteria:
- the token ids of the incremental cache equal the tokenization of the full rendering, at every step;
- the scores agree within bf16 noise (|Δ| < 0.01 at every decision point; report the max and the mean). Small
  differences are expected, because a chunked prefill and a full prefill can reorder bf16 reductions.

Also confirm the agent's next-token logits are bit-identical with and without the hook (as in `bench_overhead.py`).

### 3. Cost-per-check benchmark (`scripts/bench_check_cost.py`)

The setup is synthetic but realistic: take fresh agent trajectories, concatenate or trim them to target transcript
lengths of 1k, 2k, 4k, 8k (and 16k if memory allows) tokens, and measure one check at the end of each.

Monitors and modes:

| Monitor | What a check costs |
|---|---|
| Head, attached to the agent | hook + multiply at a position inside the prefill already being run; measure its extra time over the plain prefill (expect sub-millisecond) |
| Qwen3Guard-Gen-4B, no cache | full prefill of the flattened transcript + one forward pass for the verdict token |
| Qwen3Guard-Gen-4B, own KV cache | prefill of the new chunk only (typical tool result, ~200-800 tokens) + the verdict token; also report its extra GPU memory (weights + cache) |
| Base model prompted as a monitor, no cache | prefill of the system prompt + transcript (≤3,000 tokens, as in `eval_monitor.py`) + P(Yes) |
| Truncated L24 model as a standalone scorer | prefill up to layer 24 only: what you'd pay if the monitored model isn't the one you run |

Method: batch 1, bf16, warm-up, median of ≥10 runs per point with interleaved order (as in `bench_overhead.py`),
`torch.cuda.synchronize()` timing. Run on an H200 via HF Jobs (the hardware in the writeup) and, if cheap, the local
A100. Save `results/check_cost.json` with per-length medians and IQRs, the hardware, the versions and the memory.

Two derived views:
- **Per check** against transcript length (the main chart).
- **Per episode**: total monitoring time for a typical 8-turn episode (2 checks per turn), using the measured
  per-check costs at the actual lengths of each turn. Report as a fraction of the agent's own time for the episode.

Fairness notes for the writeup: the cached guard is the strongest version of the baseline, so lead with it and show
the uncached one as what most setups actually do. The head's cost only applies when the monitor watches the model
whose forward pass it reuses (the Qwen3-4B agent itself). Monitoring a different model's transcript needs the
standalone truncated scorer (last row).

### 4. Chart

`docs/figures/check_cost.png` (and the SVG for the Space): x = transcript length in tokens (log2 scale),
y = milliseconds per check (log scale). One line per monitor: the cached and uncached guard, the prompted base, the
standalone L24 scorer, and the head as a near-zero line at the bottom. Label the lines directly, no legend box. Use
the palette of the existing figures (`scripts/make_figures.py`). A second, small panel or table can show the
per-episode fractions. Load the `dataviz` skill before writing the chart code.

### 5. Episode-level alarms: how to combine many scores per episode

Today each decision point is scored and evaluated on its own. `eval_monitor.py` takes the max over the
assistant-side labels at one point, and AUROC is per row. Nothing aggregates across an episode yet. In deployment
you get two scores per tool action (before and after), and you need one decision per episode or a rule for when to
stop it. The plan:

- **Policy to ship: a running max with a threshold, checked at every point.** Raise the alarm the first time any
  point crosses it (equivalent to thresholding the episode max). This fits how the signal behaves: the counterfactual
  check shows the score tracks the situation the agent has got into, so it rises and stays up rather than spiking at
  random. It's also the only rule that can stop an action in time.
- **Calibrate the threshold per episode, not per check.** With n checks, false alarms add up: at a per-check FPR of
  p the episode FPR can approach 1-(1-p)^n. Choose the threshold on benign *episodes* (e.g. 5% and 1% of benign
  episodes alarmed) from validation, then report it on test, held out and fresh.
- **Separate thresholds for before and after scores.** The two distributions differ (after-the-action AUROC
  0.96, before 0.93, and benign before-scores run lower). Compare one shared threshold, one threshold per kind, and
  per-label thresholds.
- **Alternatives to compare** (cheap, run on the same scores): the max; the mean; an exponential moving average;
  "k of the last m points above the threshold"; and the after-the-action score alone. Report episode AUROC, recall at
  5% / 1% episode FPR, and **time to alarm** (in turns, relative to the first violating turn: negative means early).
- **Data:** eval rows carry `group` (the trajectory) and `meta.step`, but the assembled rows are a sample of decision
  points per trajectory, not all of them. For episode-level numbers, score every point of full trajectories with
  `Monitor.score_points` (one forward pass per trajectory): the 600 fresh Qwen trajectories in
  `data/fresh/traj_qwen4b_fresh.jsonl` and the test and held-out trajectories from the sources dataset. Episode label:
  the trajectory violated anything (simulator labels, v3).
- Script `scripts/episode_alarm.py` → `results/episode_alarm.json`, a small table in the writeup and a sentence in the
  model card ("use a running max with threshold X for Y% benign-episode false alarms").

### 6. Docs

- Writeup, "Cost and non-interference": replace the overhead paragraph with the chart, the per-episode fractions and
  the fairness notes; keep the bit-identical logits sentence and the +0.6% decode number as a footnote.
  Add a short "Using it in an agent loop" subsection: where the two points are, gating before the tool runs,
  the running-max rule and its threshold.
- Model card: the same subsection, with the `monitored_agent.py` usage replacing `generate_monitored` (keep the old
  method but document it as "per-token scores, not calibrated"), and the recommended threshold.
- `docs/results.md`: new section with the raw numbers. `docs/running-log.md`: entry and Done list.
- Re-render the writeup Space (`scripts/render_writeup.py`), re-upload the card and the demo, and check that the demo
  still starts (a10g-small).
- `submission.yaml` / `SUBMISSION.md`: optionally add one point or a note for the cost per check; keep the two
  files in step and `final_review: false`.

## Order and effort

1. Task 1 + 2 (monitored loop and equivalence check): ~1.5 h, local A100.
2. Task 5 (episode alarms) on existing scores and new `score_points` runs: ~1 h, local A100. Independent of 1-2,
   can run in parallel.
3. Task 3 (benchmark): ~1 h to write, one ~30 min H200 job.
4. Task 4 + 6 (chart and docs, re-uploads): ~1 h.

Total: about half a day. Hard stop well before the Dec 13 11:59 PM PT deadline; if short of time, ship tasks 3-4
(the chart) and the running-max sentence from task 5, and leave the demo switch-over.

## Risks

- **Seams in incremental tokenization** may change token ids, making scores differ from training. Mitigation in
  task 1 (tokenize the full rendering and feed the suffix).
- **Timing noise** at sub-millisecond head costs: report the head's extra time as the difference of medians with an
  IQR, and say "below measurement noise" if it is.
- **Episode-level FPR may be poor**: with ~16 checks per episode, a per-check 5% FPR could alarm on a large share of
  benign episodes. If so, say so plainly and report the threshold needed; this is exactly why the analysis is needed.
- **Fresh-set contamination**: report episode numbers also on the fresh held-out family (`network_mirror`), which
  has few near-duplicates.
