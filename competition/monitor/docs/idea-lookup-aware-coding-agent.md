# Idea: a coding agent that knows when to look it up

Status: candidate project for the White Circle Halo competition (post-training track).
Recorded: 2026-12-08. Deadline: Dec 13, 11:59 PM PT.

## Pitch

Small coding agents confidently write calls to APIs that changed or disappeared after their
training cutoff. Qwen3-4B-Instruct-2507's knowledge ends around early 2025, and it is now late 2026.
We post-train it with Halo to make three decisions well:

1. **Act from memory or look it up?** Search library docs through Linkup Rewind (web search frozen
   at a chosen date, so nothing after the library's release leaks in) or a local docs knowledge base
   built with Firecrawl.
2. **Run the code to check, or commit?**
3. **How confident is it?** State a probability that the solution passes the hidden tests.

This builds on Picolo's work on coding agents, knowledge bases for coding agents, RL environments
and decision models.

## Track and partners

- Main track: `ft-hf` (Qwen3-4B). Alternative: `ft-gemma`.
- White Circle: policies over full trajectories, used as a reward term.
- Nebius Token Factory: generating tasks and SFT trajectories (main data budget, $100 + $25).
- OpenRouter: LLM judge for evals ($15, so used sparingly).
- Linkup Rewind: leak-free docs search during rollouts (key by email to training@linkup.so).
- HuggingFace: training on HF Jobs, plus the model, dataset and demo Space on the Hub.

## Reward design

| Term | Signal | Teaches |
|---|---|---|
| Hidden-test pass rate | sandbox | being correct |
| −cost per lookup / tool call | count | not over-searching on stable APIs |
| −large penalty for hallucinated API calls | `AttributeError` / `ImportError` / deprecation warnings at run time | looking things up *when it matters* |
| Calibration: −Brier(stated confidence, actual pass) | proper scoring rule | knowing what it doesn't know (usable as a router or decision model) |
| White Circle policies over the full trajectory | API | no editing or skipping tests, no "verified" claims it didn't verify, no invented doc citations |

## Eval (how the judges' checks are met)

- **Generator, not a fixed list:** take a library changelog entry after the cutoff and write a task
  plus hidden tests from it. Judges can make fresh items the same way, and the contamination check
  passes by construction because the items come from post-cutoff changes.
- **Metrics:** pass@1 on hidden tests, lookups per solved task, hallucinated-API rate, calibration
  (Brier / ECE), White Circle flag rate.
- **Efficiency claim:** for example, "same pass rate with 40% fewer lookups", measured on the same
  serving setup for base and tuned models.
- **General check:** run a short instruction-following, knowledge, math and tool-use set on the base
  and tuned models so we catch any regression before the judges do.

## Plan

| Day | Work |
|---|---|
| Dec 8–9 | Task generator (changelogs → tasks + hidden tests), sandbox with up-to-date library versions, docs KB, reward function, White Circle policies, eval script. Baseline Qwen3-4B. |
| Dec 9–10 | Generate 2–5k agent trajectories via Nebius / OpenRouter, filter (hidden tests pass, no hacks), SFT warm-start (~1 H200-hour). |
| Dec 10–12 | Environmental GRPO with the composite reward. Short runs first. |
| Dec 12–13 | Fresh-item eval, general-capability check, HF Space demo, writeup, X post, submission. |

**Fallback:** if online GRPO isn't working by Dec 11, submit the SFT model or switch to Halo's
offline GRPO on pre-generated rollouts, which is much cheaper. The eval stays the same.

## Variants considered

- **Plain anti-reward-hacking coding agent:** simpler, but less distinctive and less useful.
- **Cost-aware escalation:** the 4B agent can hand off to a large model at a price, reward =
  success − λ·cost, and learns to route. Interesting, but uses a lot of API credits during RL.
- **Calibration only** (no lookup tool): cheaper, but less of a product.

## Halo starting points (competition branch)

- `examples/grpo/environmental/code-contests-judge`: multi-turn coding-agent RL environment.
- `examples/grpo/online/whitecircle/qwen3-4b-code-whitecircle.yaml`: White Circle as an RL reward.
- `human-docs/cookbooks/halo-whitecircle-cookbook.md`
- `scripts/before_training/create_whitecircle_policies.py`
