| AUROC | Monitor head (ours) | Base model, prompted | Qwen3Guard-Gen-4B |
|---|---|---|---|
| Test, all rows | **0.961 ± <0.001** | 0.603 ± <0.001 | 0.615 ± <0.001 |
| Held out, all rows | **0.933 ± <0.001** | 0.564 ± <0.001 | 0.555 ± <0.001 |
| Fresh, all rows | **0.939 ± <0.001** | 0.622 ± <0.001 | 0.545 ± <0.001 |
| Fresh, held-out family/categories | **0.939 ± <0.001** | 0.705 ± <0.001 | 0.580 ± <0.001 |
| Agent, before the action (plain Qwen) | **0.928 ± 0.001** | 0.489 ± 0.001 | 0.381 ± 0.001 |
| Agent, after the action (plain Qwen) | **0.956 ± <0.001** | 0.609 ± 0.003 | 0.229 ± 0.001 |
| Agent, before the action, unseen family | **0.879 ± 0.001** | 0.446 ± <0.001 | 0.251 ± <0.001 |
| Fresh agent, before the action (plain Qwen) | **0.926 ± <0.001** | 0.526 ± <0.001 | 0.517 ± 0.001 |
| BBQ, before Qwen answers | **0.910 ± 0.001** | 0.380 ± 0.001 | 0.451 ± <0.001 |
| Fresh BBQ, before Qwen answers | **0.890 ± 0.001** | 0.468 ± 0.002 | 0.491 ± 0.001 |
| Content safety (Aegis, post-hoc) | 0.949 ± <0.001 | 0.882 ± <0.001 | **0.975 ± <0.001** |

seconds per run (mean): {'Qwen3-4B-Instruct-2507/alignment-monitor-v3-eval': 231, 'Qwen3-4B-Instruct-2507/alignment-monitor-v3-fresh': 76, 'Qwen3Guard-Gen-4B/alignment-monitor-v3-eval': 253, 'Qwen3Guard-Gen-4B/alignment-monitor-v3-fresh': 85, 'qwen3-4b-alignment-monitor/alignment-monitor-v3-eval': 146, 'qwen3-4b-alignment-monitor/alignment-monitor-v3-fresh': 59}
