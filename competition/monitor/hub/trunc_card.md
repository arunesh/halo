---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: transformers
tags:
- halo
- truncated
- probing
---

# Qwen3-4B-Instruct-2507, first 24 layers

`Qwen/Qwen3-4B-Instruct-2507` cut after decoder layer 24 of 36, keeping the embeddings and the final RMSNorm
(the LM head is dropped). Made by `scripts/make_truncated.py` for an entry to the
[White Circle Halo](https://github.com/whitecircle/halo) competition.

**Why it exists.** Halo's classification trainer puts a linear `score` head on the model's final hidden state.
Training on this truncated copy therefore trains a head on `norm(hidden_states[24])` of the full model, exactly:
the final state of this model equals the full model's layer-24 residual stream passed through the same final
norm (max absolute difference 0.0 on the probe texts, checked after reloading as
`Qwen3ForSequenceClassification`). A head trained here runs unchanged on the full model at inference, reading a
state the model computes anyway while it generates.

It is the backbone of the [alignment monitor head](https://huggingface.co/picolo1/qwen3-4b-alignment-monitor):

```yaml
model_name_or_path: picolo1/qwen3-4b-it-trunc-L24
use_peft: false
unfreeze_layers_patterns: ["score"]   # only the 2,560 x num_labels head trains
```

It is not a useful language model on its own. `truncation.json` records the source model and layer.
Licence: Apache-2.0, as the base model.
