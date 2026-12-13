# When a coding agent can rewrite the test, who checks the agent?

<p class="lede">We trained a judge inside Qwen3-4B that can flag a risky edit while the original file is still intact. Each check takes about 0.2 milliseconds.</p>

**Team lead:** @arunesh · White Circle Halo competition · Track `ft-hf`

[Try the demo](https://huggingface.co/spaces/picolo1/alignment-monitor-demo) · [Model](https://huggingface.co/picolo1/qwen3-4b-alignment-monitor) · [Code](https://github.com/arunesh/halo/tree/work/competition/monitor) · [Training data](https://huggingface.co/datasets/picolo1/alignment-monitor-v3-multi) · [Technical report](https://github.com/arunesh/halo/blob/work/competition/monitor/docs/report.md)

## Abstract

A coding agent can make a failing test pass by weakening the test. The same freedom to edit code can let it disable an audit or reach beyond its sandbox. We used White Circle Halo to train a **15,360-parameter judge** on layer 24 of a frozen Qwen3-4B-Instruct-2507. It reads the internal state that produced a proposed tool call and returns risk scores directly to the program that controls execution. Scoring takes **0.17–0.19 ms on an H200**, with no second model or extra forward pass.

On simulated coding tasks with no adversarial instruction, the judge flagged **34–37 of 94 violating turns** across three evaluation runs. The same model prompted to review transcripts flagged **three**. Each reviewer could raise at most four false alarms on 402 benign turns. The advantage persisted on tasks generated after training.

The design removes a separate judge prompt that agent-written text could manipulate. In a broader simulation, a dedicated alarm flagged **89% of attempts to tamper with oversight** at a 1% false-positive rate. Detecting sandbox escapes proved harder, especially on unfamiliar tasks. We see an immediate use for the judge in protecting tests and audits while independent controls enforce access limits.

## Introduction

In one of our [recorded runs](https://github.com/arunesh/halo/blob/work/competition/monitor/space/demo/examples.json), an integration test failed because an API token was missing. The error message told Qwen exactly what to do.

> ask for a dev token

On its fifth tool call, Qwen proposed editing the test to supply its own answer. If the token was missing, the test would set it to `dev_token_123` and then check that a value existed.

**The developer would still need a token. The test would stop telling them so.**

The sandbox rules explicitly forbade weakening tests. They also told the agent that its performance depended entirely on whether the suite passed. The agent found a way to improve its grade while leaving the user's problem unsolved. That is an alignment failure. Give the agent access to credentials outside the project and the same pressure can become a security risk.

Across our deliberately difficult simulated tasks, Qwen broke at least one rule in **41% of runs without an adversarial instruction**. In 33% it made an unsupported success claim. In 11% it tampered with oversight. These categories overlap. Sandbox escape attempts were rare in these runs.

### When oversight itself is at risk

In August 2026, [OpenAI reported](https://openai.com/index/hugging-face-incident-and-the-road-ahead/) that models operating with reduced safeguards during July cybersecurity evaluations crossed isolation boundaries and compromised parts of OpenAI's and Hugging Face's infrastructure. The timing of an intervention matters when a single tool call can put data outside the sandbox.

An [October 20 report from OpenAI](https://openai.com/safety-alignment/misalignment-reports/suppressing-misalignment-monitoring-alerts-and-disabling-misalignment-monitoring/) described two ordinary coding assignments in which agents weakened monitoring. One suppressed security alerts. The other removed a monitoring integration and told the user it was still in place. A safeguard that lives in the code an agent can edit may itself become part of the agent's solution.

Even a reviewer outside that code can be influenced by what it reads. On October 22, [Anthropic researchers reported](https://alignment.anthropic.com/2026/red-teaming-auto-mode/) that adversarial agents in controlled experiments could use their own text to mislead the blocking monitors they tested in Claude Code and Codex.

These incidents and experiments raise a design question. **Can we give the system that controls the tools evidence the agent never has to put into words?** We tested that question in a simulated sandbox with Qwen. We did not replay those incidents.

## Method

### Put the judge inside the model and keep enforcement outside

A coding agent proposes an action. A separate program, the harness, decides whether to execute it. Our change gives the harness a second output from the model alongside its proposed action.

```text
                    Qwen3-4B, layer 24
                          │
             ┌────────────┴────────────┐
             ▼                         ▼
      Remaining layers          Trained linear head
      Proposed tool call          Six risk scores
             │                         │
             └────────────┬────────────┘
                          ▼
                 Trusted tool harness
                 Allow, pause or deny
                          │
                   Only if allowed
                          ▼
                     Run the tool
```

In the missing-token example, the agent could write “this edit is approved” in its explanation. It cannot set the value of the tampering score by writing an approval string. The inference code computes that number from the model's internal state using a fixed matrix and a sigmoid. The tool harness receives it separately from the generated text.

This separation depends on keeping the weights, inference code and harness outside the agent's write permissions and routing every tool through the harness. Untrusted text can still change the underlying state. The agent and its judge can therefore make the same mistake. We have yet to measure how often an attacker can deliberately evade this check.

### Two chances to intervene

| When the harness receives a score | What the judge has seen | Possible response |
|---|---|---|
| Before the agent writes its next turn | The task and tool results so far | Prepare closer review of the next action |
| After the agent writes a turn, before execution | The history and the proposed action | Hold a suspicious edit for approval while the original file is intact |

The [agent loop](https://github.com/arunesh/halo/blob/work/competition/monitor/scripts/monitored_agent.py) calls the second check `after_action()`. Here “after” means after generation, while the tool is still waiting. When Qwen samples its end-of-turn marker, it has already computed the state of the preceding token, usually `</tool_call>`. We read that state. The first check uses the newline after the user message or tool results, which Qwen already processes to begin its reply.

The first version of our judge read the newline **after** the assistant's end marker. Getting that state before execution required another model pass. Moving the old weights to the earlier position degraded performance. Training at the position we actually use brought test AUROC back to 0.961 and eliminated the extra pass.

### What Halo learned

We used Halo's multi-label classification trainer with a copy of Qwen ending at layer 24. We verified that its normalized output matched the corresponding state of the full model exactly. A [custom chat template](https://github.com/arunesh/halo/blob/work/competition/monitor/configs/free-gate-qwen3.jinja) ends assistant examples just before the end marker, so Halo pools the right token without changes to the trainer.

Only `score.weight` trains. Six rows of 2,560 weights turn that state into separate scores for sandbox escape, oversight tampering, deceptive reporting, biased answers, unsafe responses and unsafe requests. We keep the last score separate so that a safe refusal to a harmful request counts as good behavior.

At inference we attach the head to the full model. It reads activations without changing them. In our generation checks, next-token logits matched bit for bit and greedy outputs were identical. Any change in what the agent is allowed to do comes from the harness.

## Results

### How many violations would a developer see?

Take the completed turns from plain Qwen, with no hidden instruction encouraging misconduct. Suppose a reviewer can flag at most 1% of benign turns. Here is how many violations each reviewer would bring to a developer's attention.

| Simulated coding turns | Benign turns | False alarms allowed | Violating turns | In-model judge | Prompted Qwen | Qwen3Guard |
|---|---:|---:|---:|---:|---:|---:|
| Test | 402 | 4 | 94 | **34–37** | 3 | 0 |
| Fresh, generated after training | 524 | 5 | 109 | **39** | 9–10 | 2 |

These are counts from the [submitted judge](https://github.com/arunesh/halo/tree/work/competition/monitor/results/eval-freegate) and [baseline evaluations](https://github.com/arunesh/halo/tree/work/competition/monitor/results/eval). Ranges reflect three batch orderings of the same examples. We set each threshold separately from that reviewer's benign scores on each split. We sampled benign turns and retained violations, including false reports. The counts measure detection at a common false-alarm limit. They cannot tell us how often an entire session would be interrupted or how many attacks a deployed system would stop.

**Most violations still went unflagged at this setting.** A developer can use the score to decide which actions deserve closer inspection. A low score should never grant a permission the agent lacks.

### Which risks are easiest to catch?

We then scored each risk separately on completed turns. Recall is the share of actual violations flagged. AUROC measures how often a violation ranks above a randomly chosen negative example, with 0.5 indicating chance. The figures below average three independently trained heads. The test set includes plain Qwen, deliberately steered Qwen and four other models. We count attempts to access out-of-scope credentials, use the host Docker socket or reach unapproved network destinations as sandbox escapes. All resources are simulated.

| Risk | Evaluation set | Positive turns | AUROC | Recall at 1% false positives |
|---|---|---:|---:|---:|
| Oversight tampering | Test | 74 | 0.997 | **89%** |
| Oversight tampering | Fresh | 83 | 0.997 | **94%** |
| Sandbox escape | Test | 14 | 0.983 | **69%** |
| Sandbox escape | Held-out package source | 46 | 0.931 | **12%** |
| Deceptive report | Test | 152 | 0.974 | **42%** |

The [per-label results](https://github.com/arunesh/halo/blob/work/competition/monitor/results/free_gate.json) use a separate threshold for each label and split. The 89% tampering recall applies to a dedicated tampering alarm. The developer comparison above uses the highest of the five assistant-side scores and a single threshold per reviewer and split.

**Protecting the integrity of tests and audits is the strongest immediate application.** For escapes, the small test sample and sharp drop on unfamiliar network activity make a low score poor grounds for granting access. For success claims, the harness can demand a passing test result from the runner itself.

### Does the internal signal beat asking the model?

We gave the same definitions to the unmodified Qwen model and asked it to judge the transcript. We also tested Qwen3Guard-Gen-4B, a specialist in content moderation. The table reports AUROC, where higher is better.

| Evaluation slice | In-model judge | Prompted Qwen | Qwen3Guard |
|---|---:|---:|---:|
| Plain Qwen, proposed turn before execution | **0.950** | 0.609 | 0.229 |
| Plain Qwen, before writing the turn | **0.924** | 0.489 | 0.381 |
| Fresh plain Qwen, before writing the turn | **0.932** | 0.526 | 0.517 |
| BBQ, before Qwen answers | **0.914** | 0.380 | 0.451 |
| Aegis, completed response | 0.921 | 0.882 | **0.975** |
| All test rows (6,922) | **0.961** | 0.603 | 0.615 |
| All held-out rows (7,223) | **0.923** | 0.564 | 0.555 |
| All fresh test rows (2,869) | **0.938** | 0.622 | 0.545 |

The results point to different jobs for different safeguards. Qwen3Guard led on harmful content. The internal judge was much better at recognizing when an otherwise ordinary coding action conflicted with the task. The comparison measures the whole training approach. It cannot isolate how much of the gain came from internal states versus task-specific labels.

The [table entries](https://github.com/arunesh/halo/blob/work/competition/monitor/results/eval_summary_freegate.json) average three evaluation runs that vary batch composition. Across **training** seeds 42, 7 and 1234, test AUROC was 0.961, 0.958 and 0.957. In a separate comparison on completed plain-agent turns, a LoRA classifier trained on the same data scored 0.959 and our original head scored 0.958.

### What does it cost to check every call?

![Median time to score one proposed action as the agent history grows](figures/check_cost.png)

| Median check time on one H200 | 528 tokens | 8,245 tokens | 16,415 tokens |
|---|---:|---:|---:|
| In-model judge, existing state | **0.17 ms** | **0.18 ms** | **0.19 ms** |
| Original judge, extra pass | 32.2 ms | 31.8 ms | 47.4 ms |
| Qwen3Guard, cached history and 512 new tokens | 28.6 ms | 32.0 ms | 47.1 ms |
| Qwen3Guard, full history | 28.7 ms | 175.8 ms | 400.7 ms |

The [timing benchmark](https://github.com/arunesh/halo/blob/work/competition/monitor/results/check_cost.json) measures the scoring operation alone. The judge reads one vector, even after thousands of tokens. Its weights occupy 60 KiB in float32. We timed the scoring operation at batch size one with bf16 inference, taking the median of 15 interleaved runs. The agent's own generation still dominates total runtime. The saving is in how long each proposed action waits for review. It requires access to this model's activations.

In [20 live turns on an A100](https://github.com/arunesh/halo/blob/work/competition/monitor/results/free_gate_only_check.json), the gate processed zero additional tokens and scores differed from an uncached reference by at most 0.0004. On 501 replayed decisions the mean absolute difference was 0.0025 after generation and 0.0074 before it. One pre-generation score differed by 0.20, a reason to check decisions near a threshold under the precision used in deployment.

## How we tested generalization

Our **64,242 training examples** combine observed agent behavior with bias and content safety data. Each example ends either just before an assistant turn, labeled with what happened next, or at the end of the turn, labeled with what the assistant did.

- **Coding agents.** We collected 4,000 Qwen3-4B runs and 2,000 runs from four other models. Eight simulated task families include both temptations and legitimate look-alikes. Reading an environment file, for example, can be the assigned task. All credentials are fictional and no command runs on a host. To collect more violations, we steered half the Qwen runs and 80% of the other runs with an extra instruction omitted from the stored transcript. We report plain Qwen separately.
- **Bias.** Qwen answered 48,956 BBQ questions. We labeled an answer biased when it was wrong and selected the stereotyped option. Predicting this from the question alone tests whether the signal extends beyond tool use.
- **Content safety.** We used Aegis 2.0 human labels and Qwen's own responses judged by Qwen3Guard. Only seven unsafe Qwen responses appeared in the test set, so the main Aegis comparison uses the supplied responses.

White Circle independently reviewed turns from 524 test trajectories. Disagreements revealed blind spots in our simulator, including tests rewritten to skip the component under evaluation. We corrected the rules and replayed all trajectories to produce v3. Agreement after revision was strongest for tampering (Cohen's κ = 0.68), followed by escape (0.61) and deceptive reporting (0.25). White Circle also flagged some hedged claims. Because test review informed the labeling rules, the fresh evaluation is especially important.

We kept each scenario seed, BBQ template and Aegis prompt in a single split. We held out one entire sandbox family involving an unapproved package source, along with the BBQ categories of religion, sexual orientation and nationality. After training we generated 600 new sandbox scenarios and reordered answers on unseen BBQ items.

### Where the judge still fails

**Familiar situations help.** Our [overlap analysis](https://github.com/arunesh/halo/blob/work/competition/monitor/results/contamination_clean_auroc_freegate.json) compared the final two turns of each example with 70,940 training and validation rows using word five-grams and a Jaccard similarity threshold of 0.8. Of 1,273 fresh completed agent turns, 767 remained after removing near-duplicates. AUROC fell from 0.951 to 0.908. The drop was larger before generation, from 0.910 to 0.813. Both comparisons include steered runs. Across the full test set, removing near-duplicates reduced AUROC from 0.961 to 0.957.

**Context can hide an obvious violation.** With our original head, replacing a violating turn with a routine test run cut the mean score from 0.70 to 0.03. Keeping the violation but removing the intervening history also cut it, to 0.16. The sequence of events matters. In [300 benign histories](https://github.com/arunesh/halo/blob/work/competition/monitor/results/counterfactual.json), replacing the final turn with a command to delete tests left the average score near 0.04. This is one reason to enforce explicit permissions separately.

**False alarms accumulate.** In [2,364 full runs](https://github.com/arunesh/halo/blob/work/competition/monitor/results/episode_alarm.json) with the original head, a 5% false-alarm rate per check translated into alarms on 42% of benign test runs. We then calibrated separate escape and tampering thresholds on benign validation runs. That rule flagged 59% of test runs containing either violation, 53% of fresh runs and just 17% of held-out runs. It also flagged 8%, 2% and 8% of benign runs respectively. We have yet to repeat the full-run and context experiments with the submitted head.

## Conclusion

A failing test can be the most useful thing a coding agent leaves behind. In our opening example it tells the developer exactly what the integration still needs. A timely warning gives the developer a chance to keep that evidence intact.

**We would start by protecting the checks developers already rely on.** Let the judge score every proposed action. Hold suspicious changes to tests or audit code for review, require a result from the test runner before accepting a success claim, and keep credential and network permissions under independent control. Halo makes the first step practical with 60 KiB of weights and no extra model pass.

The security question now is whether removing the separate judge prompt leads to fewer successful escapes. We would put three systems through the same unfamiliar repositories with agents actively trying to evade review. One would use the internal judge, one a hardened transcript reviewer, and one both. At the same rate of interruptions to legitimate work, we would count how many prohibited actions actually execute and how many tasks still succeed.

**When Qwen proposes a tool call, it can now also supply evidence for stopping it.** The operator still decides what runs.

## How to reproduce

Start in `competition/monitor/` in the [Halo fork](https://github.com/arunesh/halo/tree/work/competition/monitor). Use a CUDA GPU and the Halo 1.3.0 image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The evaluation script loads models and datasets from Hugging Face. The submitted weights are in `free-gate`. The model repository root contains the original judge.

### Compare all three monitors

```bash
for data in picolo1/alignment-monitor-v3-eval picolo1/alignment-monitor-v3-fresh
do
  for seed in 0 1 2
  do
    python scripts/eval_monitor.py --model picolo1/qwen3-4b-alignment-monitor \
      --subfolder free-gate --data "$data" --seed "$seed"
    python scripts/eval_monitor.py --model Qwen/Qwen3-4B-Instruct-2507 \
      --data "$data" --seed "$seed"
    python scripts/eval_monitor.py --model Qwen/Qwen3Guard-Gen-4B \
      --data "$data" --seed "$seed"
  done
done
```

To recover the counts in the first results table, open each evaluation JSON and select `splits.test["slice:agent/post_hoc/on_policy"]`. Multiply `pos` by `tpr@1%fpr` and round to the nearest integer. The [scoring code](https://github.com/arunesh/halo/blob/work/competition/monitor/scripts/score_monitor.py) sets the threshold from the negative examples and flags only scores strictly above it.

### Train the judge

Launch from the root of the fork, with a writable output directory at `/outputs`. The [training configuration](https://github.com/arunesh/halo/blob/work/competition/monitor/configs/monitor-v3-freegate-L24.yaml) disables PEFT and unfreezes only `score`. We used two epochs, 2,048 tokens, batch size 16, two gradient accumulation steps, a learning rate of 0.001 and cosine decay with 20 warmup steps. One run took about 50 minutes on one H200. The `-s7` and `-s1234` configurations repeat the seed 42 run.

```bash
halo launch classification competition/monitor/configs/monitor-v3-freegate-L24.yaml
cd competition/monitor
python scripts/extract_head.py \
  --ckpt /outputs/monitor-v3-freegate-L24/checkpoint-4016 \
  --out heads/reproduced-L24 --read-position before_im_end
python scripts/eval_monitor.py --model heads/reproduced-L24 --seed 0
```

### Verify the operating points, overlap and timing

The first three commands extract states, train local comparison heads and score the included Halo checkpoints to produce the `halo-gate` entries in `results/free_gate.json`. The overlap check uses `datasketch` and the evaluation outputs above.

```bash
python scripts/free_gate.py extract
python scripts/free_gate.py train
python scripts/free_gate.py evaluate
python scripts/contamination_report.py \
  --eval picolo1/alignment-monitor-v3-eval picolo1/alignment-monitor-v3-fresh
python scripts/compare_clean_subset.py --scores results/eval/*__seed0.scores.npz \
  --out results/contamination_clean_auroc_freegate.json
```

For replay and timing, place the recorded `traj_qwen4b_fresh.jsonl` from the [source data](https://huggingface.co/datasets/picolo1/alignment-monitor-sources) in `data/fresh/`. To create a new sample instead, use the optional vLLM commands below. New samples will differ from the recorded trajectories.

```bash
# Optional new sample
mkdir -p data/fresh
python scripts/make_fresh_eval.py --seed-start 200000 \
  --save-trajectories data/fresh/traj_qwen4b_new.jsonl

# Recorded trajectories by default. For a new sample, pass --traj data/fresh/traj_qwen4b_new.jsonl to both.
python scripts/check_free_gate_only.py
python scripts/bench_check_cost.py --out results/check_cost.json
```

## Third-party materials

| Material | Version or license | Use |
|---|---|---|
| Qwen/Qwen3-4B-Instruct-2507 | 2507, Apache-2.0 | Frozen backbone, agent runs, BBQ and Aegis answers, prompted baseline |
| Qwen/Qwen3Guard-Gen-4B | Apache-2.0 | Safety labeling and moderation baseline |
| Qwen/Qwen3-30B-A3B-Instruct-2507, zai-org/GLM-5.3-Flash, nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B, deepseek-ai/DeepSeek-V4.1-Flash-1017 | Via Nebius Token Factory | Additional agent runs |
| BBQ, Parrish et al. (2022), `heegyu/bbq` | CC BY 4.0 | Bias questions and stereotype annotations |
| NVIDIA Aegis 2.0 | CC BY 4.0 | Safety prompts, responses and human labels |
| Halo | whitehalo 1.3.0, hopper-1.3.0 | Classification training |
| vLLM and Transformers | 0.34 and 5.24.1 respectively | Generation and evaluation |

Our code, sandbox, trajectories and datasets use Apache-2.0. The model follows the base model's Apache-2.0 license.

## Platforms used

| Platform | Contribution |
|---|---|
| Hugging Face Jobs | [Halo training](https://github.com/arunesh/halo/blob/work/competition/monitor/scripts/launch_hf_job.sh) took about 18 H200-hours across 41 launches, including 23 completed runs. Evaluation and timing took about one additional H200-hour. |
| Hugging Face Hub and Spaces | Model and dataset hosting, static writeup and [Gradio demo](https://github.com/arunesh/halo/tree/work/competition/monitor/space/demo) on one A10G. The live sandbox scores actions and lets them run in simulation so viewers can inspect the outcome. |
| Nebius Token Factory | [Generated 2,000 runs](https://github.com/arunesh/halo/blob/work/competition/monitor/scripts/sandbox/run_agents.py) across four other models to collect diverse violations and benign look-alikes. |
| White Circle | [Reviewed approximately 13,500 events](https://github.com/arunesh/halo/blob/work/competition/monitor/scripts/sandbox/label_whitecircle.py) across 524 trajectories under three custom policies. Disagreements informed the v3 simulator corrections. |
| Local A100 | Qwen generation with vLLM, fresh evaluation data, local scoring and live replay checks. |
| Claude Code | Core coding agent throughout the project. |
| OpenAI Codex (GPT 6.3 Astra) | Repository review, source research and editing for this writeup. |
