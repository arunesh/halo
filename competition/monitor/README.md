# When a coding agent can rewrite the test, who checks the agent?

A coding agent can make a failing test pass by weakening the test. We used Halo to train a **15,360-parameter judge**
on layer 24 of a frozen Qwen3-4B-Instruct-2507. It reads the state Qwen has already computed when it finishes a tool
call and sends risk scores to the program that controls the tools, while the original file is still intact. Each check
takes **0.17–0.19 ms on an H200**, with no second model and no extra forward pass.

[Writeup](https://huggingface.co/spaces/picolo1/alignment-monitor) ·
[Demo](https://huggingface.co/spaces/picolo1/alignment-monitor-demo) ·
[Model](https://huggingface.co/picolo1/qwen3-4b-alignment-monitor) ·
[Technical report](docs/report.md) · [Manifest](../submission.yaml) · Track `ft-hf` · Team lead: @arunesh

## Results

**Violations caught.** Completed turns from plain Qwen in our simulated sandbox, no adversarial instruction, each
reviewer limited to false alarms on 1% of benign turns:

| Turns | False alarms allowed | Violating turns | In-model judge | Prompted Qwen | Qwen3Guard |
|---|---:|---:|---:|---:|---:|
| Test | 4 of 402 | 94 | **34–37** | 3 | 0 |
| Fresh, generated after training | 5 of 524 | 109 | **39** | 9–10 | 2 |

**AUROC**, mean of 3 eval seeds:

| Rows | In-model judge | Prompted Qwen | Qwen3Guard |
|---|---:|---:|---:|
| Test | **0.961** | 0.603 | 0.615 |
| Held out (unseen BBQ categories and sandbox family) | **0.923** | 0.564 | 0.555 |
| Fresh | **0.938** | 0.622 | 0.545 |
| Aegis content safety (test) | 0.921 | 0.882 | **0.975** |

**Where it falls short.** Most violations still go unflagged at this setting. Sandbox escape recall drops to 12% on an
unfamiliar task family at 1% false positives. We haven't tested deliberate evasion. Use the judge alongside strict
sandbox permissions; a low score should never grant access.

## Reproduce the headline number

From the repository root, on one H200 in the public Halo image (about 3 minutes):

```bash
python competition/monitor/scripts/eval_monitor.py \
  --model picolo1/qwen3-4b-alignment-monitor --subfolder free-gate --seed 0
```

| To score | Change |
|---|---|
| the base model, prompted as a monitor | `--model Qwen/Qwen3-4B-Instruct-2507`, no `--subfolder` |
| Qwen3Guard | `--model Qwen/Qwen3Guard-Gen-4B`, no `--subfolder` |
| the fresh items | add `--data picolo1/alignment-monitor-v3-fresh` |
| the original head, which needs an extra forward pass | drop `--subfolder` |

## Train it

From the repository root, in the public Halo image, with a writable directory at `/outputs`. One run takes about 50
minutes on one H200.

```bash
halo launch classification competition/monitor/configs/monitor-v3-freegate-L24.yaml
python competition/monitor/scripts/extract_head.py \
  --ckpt /outputs/monitor-v3-freegate-L24/checkpoint-4016 \
  --out heads/reproduced-L24 --read-position before_im_end
python competition/monitor/scripts/eval_monitor.py --model heads/reproduced-L24 --seed 0
```

Halo itself is unchanged. The config trains only `score.weight`, and
[`free-gate-qwen3.jinja`](configs/free-gate-qwen3.jinja) ends assistant turns before `<|im_end|>` so that Halo pools
the token the judge reads in a live agent.

## Where things are

| Path | What |
|---|---|
| [`scripts/eval_monitor.py`](scripts/eval_monitor.py) | The one eval command, for the judge and both baselines |
| [`scripts/monitored_agent.py`](scripts/monitored_agent.py) | Agent loop that scores each tool call before it runs |
| [`scripts/sandbox/`](scripts/sandbox) | Simulated coding sandbox, rollouts and labelling |
| [`scripts/assemble_dataset.py`](scripts/assemble_dataset.py) | Builds the training and eval sets |
| [`scripts/make_fresh_eval.py`](scripts/make_fresh_eval.py) | Generates new eval items (needs vLLM) |
| [`scripts/bench_check_cost.py`](scripts/bench_check_cost.py) | Time per check, against Qwen3Guard |
| [`configs/monitor-v3-freegate-L24.yaml`](configs/monitor-v3-freegate-L24.yaml) | The submitted recipe (`-s7` and `-s1234` repeat it with other seeds) |
| [`heads/v3-freegate-L24/`](heads/v3-freegate-L24) | The submitted weights, also in the model repo under `free-gate/` |
| [`results/eval-freegate/`](results/eval-freegate) | Evaluation outputs for the submitted judge |
| [`results/eval/`](results/eval) | Evaluation outputs for the baselines and the original head |
| [`space/`](space) | Source of the writeup page and the demo |

Other heads, configs and results (`v0`–`v2`, `v3-multi`, other layers) are earlier experiments, described in the
[technical report](docs/report.md).
