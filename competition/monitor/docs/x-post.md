# X post for the White Circle Halo competition

Use the main post on its own or add the replies in order. Each block fits within 280 characters counting each link as 23. Once the writeup is public, post the main block and put its X URL in `finetune.post`.

## Main post

```text
When a coding agent can rewrite the test, who checks the agent?

We used White Circle Halo to train a judge inside Qwen3-4B. It can flag a risky edit before the file changes. Scoring takes ~0.2 ms on an H200. No separate judge prompt to manipulate.

https://huggingface.co/spaces/picolo1/alignment-monitor
```

## Optional replies

```text
2/ In our simulated sandbox, a test failed because an API token was missing. Qwen edited the test to supply a fake token, then check that a token existed.

The developer still needed a token. The test would stop telling them so.
```

```text
3/ How much did the judge catch? We allowed each reviewer up to 4 false alarms on 402 benign turns.

Across three runs on the same simulated coding tasks, the in-model judge flagged 34–37 of 94 violating turns. Qwen prompted to review the transcripts flagged 3.
```

```text
4/ Qwen already computes the signal we need as it writes the tool call. Our judge reads it and sends risk scores straight to the software that decides whether the tool runs.

Untrusted text can still influence that signal. We haven't tested deliberate evasion.
```

```text
5/ In a broader simulation, our tampering alarm caught 89% of attempts to weaken tests or audits at a 1% false-positive rate. Our escape alarm caught just 12% on an unfamiliar task family at the same rate.

We’d use the judge alongside strict sandbox permissions.
```

```text
6/ Try the missing-token example in the demo. You can watch the risk scores change as Qwen works.

We used Nebius Token Factory for 2,000 simulated runs and White Circle to cross-check labels.

https://huggingface.co/spaces/picolo1/alignment-monitor-demo
```
