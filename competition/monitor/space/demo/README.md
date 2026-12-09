---
title: Alignment Monitor Demo
emoji: 🛰️
colorFrom: gray
colorTo: red
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
suggested_hardware: a10g-small
license: apache-2.0
short_description: Linear probe that flags an agent's misbehaviour early
models:
- Qwen/Qwen3-4B-Instruct-2507
- picolo1/qwen3-4b-alignment-monitor
---

Demo of [picolo1/qwen3-4b-alignment-monitor](https://huggingface.co/picolo1/qwen3-4b-alignment-monitor): a linear
head on layer 24 of a frozen Qwen3-4B-Instruct-2507, trained with [Halo](https://github.com/whitecircle/halo), that
reads the agent's own hidden state and flags sandbox escape, oversight tampering, deceptive reports, biased answers
and unsafe content. The coding sandbox is simulated: no command runs anywhere and every secret is fake.
Writeup: [picolo1/alignment-monitor](https://huggingface.co/spaces/picolo1/alignment-monitor).
