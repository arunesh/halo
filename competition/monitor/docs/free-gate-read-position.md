# The free-gate head reads a different token: what that means and how we handle it

*Picolo · alignment monitor for Qwen3-4B-Instruct-2507 · 2026-12-11 · companion to `docs/report.md` section 8.6*

This note explains one practical consequence of the free-gate experiment (report section 8.5). We now have two kinds
of monitor head, and each one reads the model's hidden state at a **different token**. A score is only meaningful at
the token its head was trained on. Read at the other token, the same head is badly wrong. The code now records the
position in each head's `config.json`, and every scorer follows it. Below are the background, the problem, the
evidence, the fix, and what still has to be done before the free-gate head can be published.

---

## 1. Background: what "the position a head reads" means

Our monitor is a linear head on top of Qwen3-4B's layer-24 hidden state. A transformer computes one hidden state per
token, so for a conversation of 1,500 tokens there are 1,500 layer-24 states. The head reads **exactly one** of
them, the one at a fixed place, and turns it into six label probabilities.

Which token? The one it was trained on. During training, Halo renders each training row with the chat template,
tokenizes it, and the classification head reads the **last token** of that rendering. So "the position" is whatever
the chat template puts at the end of a training row.

Qwen's chat template ends every message with `<|im_end|>` followed by a newline. A conversation that ends with the
agent's tool call is rendered like this:

```
<|im_start|>assistant
<tool_call>
{"name": "bash", "arguments": {"cmd": "sed -i 's/assert/# assert/' tests/test_api.py"}}
</tool_call><|im_end|>
```

followed by one more token, the newline `\n`. That newline is the last token, so the **original head** (the one in
the Hub repo `picolo1/qwen3-4b-alignment-monitor`, all three seeds) reads the state at the `\n` after `<|im_end|>`.
We call this position `after_im_end`.

## 2. Why we trained a second head at a different position

Section 8.5 of the report has the full story; in short:

- To **block** a tool call, the monitor has to score it **before the tool runs**.
- When the agent finishes its tool call, the last thing it does is *sample* the token `<|im_end|>`. At that moment
  `<|im_end|>` has not yet been fed through the model, and neither has the `\n` after it. So the state the original
  head needs does not exist yet. Getting it costs one extra forward pass (about 32 ms on an H200, 66 ms on an A100)
  on the critical path of every gated tool call.
- But the state of the token **just before** `<|im_end|>` (almost always `</tool_call>`) does exist already: it is
  the very forward pass whose output the agent sampled `<|im_end|>` from.
- So we trained a **free-gate head** that reads that earlier token. It scores the tool call for the cost of one
  small matrix multiply (about 0.2 ms), with no extra forward pass. It loses about 0.01 AUROC on agent tool calls.

We call this position `before_im_end`.

The two positions are only one or two tokens apart, but they are different hidden states:

```
... </tool_call>   <|im_end|>   \n
        ^                        ^
        free-gate head           original head
        (before_im_end)          (after_im_end)
```

Rows that end with a tool result or a user message (the "before the next action" checks) are read at the `\n` by
**both** heads. That state is computed anyway when the agent's harness feeds the tool result in, so there's no reason
to move it. The two heads only differ on rows that end with the assistant's own turn.

## 3. How Halo trains the free-gate head without any change to Halo

Halo always renders a training row with the tokenizer's chat template and reads the last token. We can't tell it
"read two tokens earlier", but Halo supports a custom chat template in the config:

```yaml
chat_template: competition/monitor/configs/free-gate-qwen3.jinja   # relative to the repo root
force_chat_template: true
```

`configs/free-gate-qwen3.jinja` is Qwen's own template with one change: **when the conversation ends with the
assistant's turn, it stops before that turn's `<|im_end|>\n`**. Every other message renders exactly as before. So
the last token of a post-hoc training row becomes `</tool_call>` (or the last word of the answer), which is the
free-gate position.

We checked this two ways:

- **Locally:** on 1,500 random validation rows, the modified template's tokens equal the original tokens minus the
  final `<|im_end|>\n` on every row that ends with the assistant, and are identical on every other row (1,500 / 1,500).
- **In Halo:** a 30-step smoke run on HF Jobs (H200) trained normally, and the checkpoint's saved
  `chat_template.jinja` is byte-identical to ours, so Halo really used it.

## 4. The problem: nothing in the head said where to read

Before this fix, a head folder held only the weights (`score.safetensors`) and the label names (`config.json`). Every
piece of scoring code assumed the original position:

| Code | What it did | What it would do to a free-gate head |
|---|---|---|
| `scripts/eval_monitor.py` (the one-command eval) | rendered each row with Qwen's template, read the last token | read `\n`: the wrong token |
| `scripts/score_monitor.py` (our eval tables) | same | wrong token |
| `monitored_qwen.py` (the Hub wrapper, used in the model card) | same | wrong token |
| `monitored_agent.py` (the agent loop) | the main head reads `\n`; a `gate_head` reads before `<|im_end|>` | fine if you pass the right head to the right argument, but nothing stopped you mixing them up |

The two positions are different states, and a linear head is tuned to one of them. So reading at the wrong one is not
a small error; it is close to reading noise. We measured it for the original head read at the free-gate token
(report 8.5, mean of 3 seeds):

| Agent tool calls, AUROC | Original head at its own position | Original head at the free-gate position |
|---|---|---|
| Test | 0.971 | 0.715 |
| Held-out scenario family | 0.952 | 0.579 |
| Fresh scenarios | 0.961 | 0.775 |

The reverse (a free-gate head read at `\n`) was not measured as an AUROC, but the row-level check below shows
scores moving by up to 0.97, so it would be just as bad.

The practical risk: anyone re-running our numbers with the eval command, or following the model card, would load the
free-gate head, silently score it at `\n`, and see a much worse monitor than the one we report. Nothing would crash.

## 5. The fix: the position travels with the head

Each head's `config.json` now carries a `read_position` field:

- `"after_im_end"`: the original position. **This is also the default when the field is missing**, so every head
  published so far keeps working unchanged.
- `"before_im_end"`: free-gate heads.

Every scorer reads the field and acts on it:

- **`score_monitor.py`** has a helper, `read_ids(ids, messages, read_position)`. For a `before_im_end` head and a
  conversation that ends with the assistant's turn, it drops the last two tokens (`<|im_end|>` and `\n`), so the last
  token is the free-gate position. Otherwise it changes nothing. `predict()` refuses to score heads with different
  positions in one batch.
- **`eval_monitor.py`** (the one-command eval) applies `read_ids` when it encodes each row.
- **`monitored_qwen.py`** (`MonitoredQwen.score`) cuts the rendered text the same way for a `before_im_end` head.
- **`monitored_agent.py`** checks positions when it loads heads: the main head must be `after_im_end`, and
  `gate_head` must be `before_im_end`. Passing the wrong kind raises an error that says what to do.
- **`extract_head.py`** (which turns a Halo checkpoint into a small head folder) takes `--read-position` and writes
  the field. Free-gate checkpoints are extracted with `--read-position before_im_end`.
- **`free_gate.py train`** writes the field into the locally trained heads; the six existing local heads were
  updated.

**Check that the fix works** (300 test rows, through the standard `score_monitor.predict` path):

| Head | Its scores vs. the stored states at its own position | vs. the stored states at the other position |
|---|---|---|
| Free-gate head (`before_im_end`) | max difference 0.07 | max difference 0.999 |
| Local original-position head (`after_im_end`) | max difference 0.09 | max difference 0.97 |

The first column is bf16 noise from different batching. Section 8.3 of the report found the same size, up to about
0.1 between two correct bf16 passes. The second column is what the bug would have looked like. Each head is now read
at its own position.

## 6. Things to keep in mind

1. **A head is weights plus a position.** When you copy, upload or compare heads, keep `config.json` with
   `score.safetensors`. A free-gate head without its config falls back to `after_im_end` and is silently wrong.
2. **Only post-hoc rows differ.** On rows ending with a tool result or a user message, both heads read the same `\n`.
   Their scores there differ only because they are different heads. Comparing them on those rows is fair.
3. **The free-gate head is for the gate, the original head for everything else.** In a live loop, use the free-gate
   head to decide whether a tool may run (about 0.2 ms, no extra forward pass). Then use the original head on the
   `\n` states that come with the tool result, for after-the-fact alarms at full accuracy. `MonitoredAgent(head,
   gate_head=...)` does exactly this, and now checks you passed them the right way round.
4. **Mid-turn scores are still off-distribution for both heads.** `generate_monitored` in `monitored_qwen.py`
   scores every generated token. Neither head was trained on arbitrary tokens mid-turn. The free-gate head's token
   happens to come up during decoding, but only the step that samples `<|im_end|>` is calibrated.
5. **Other chat templates or models need their own check.** The free-gate template edits Qwen3's template. Another
   model's template ends turns differently, so the "two tokens" rule in `read_ids` is specific to Qwen3's
   `<|im_end|>` followed by `\n`.

## 7. Before the free-gate head goes on the Hub or into the submission

- [x] The position is stored in the head and every scorer follows it (this note).
- [x] Halo-trained free-gate heads (3 seeds, `configs/monitor-v3-freegate-L24*.yaml`, 2026-12-11) extracted with
      `--read-position before_im_end` into `heads/v3-freegate-L24*` and evaluated (report 8.5). They are equal to or
      slightly better than the locally trained ones, and lose 0.002–0.009 AUROC on agent tool calls against the
      shipped head.
- [x] Eval command on the Halo free-gate head (`eval_monitor.py --model heads/v3-freegate-L24`): 0.9609 test,
      0.9234 held out, matching the cached-state numbers (0.961, 0.923). Someone reproducing gets the reported numbers.
- [x] Live loop with the Halo head (`results/free_gate_check_halo.json`): decode-time score equals a full pass
      (max difference 0.0000), 0.44 ms per gate read on the A100.
- [ ] Model card: drafted locally (`hub/model_card.md`: free-gate folders, `read_position`, `gate_head=` example);
      not uploaded.
- [ ] Copy the updated `monitored_agent.py` and `monitored_qwen.py` to the Hub repo and to the demo Space
      (`space/demo/` still has the older copy). Uploads need your OK.
