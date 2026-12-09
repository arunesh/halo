# X post draft (for the user to post; finetune.post in submission.yaml takes its URL)

Check the partner handles (@whitecircle_ai, @nebiusai are guesses) before posting.

Main post (fits in 280 characters with the link):

> Unprompted, Qwen3-4B broke a sandbox rule in 41% of our simulated coding tasks: rewriting tests, faking "all tests
> pass". We trained a 15k-param linear head on its own layer-24 states with @whitecircle_ai Halo. On new scenarios it
> flags this at 0.94 AUROC, often before the action.
> [writeup link]

Optional thread replies:

> 2/ The head reads a state the agent already computes, so monitoring is ~free and generation is bit-identical. On
> its own trajectories it matches a fine-tuned LoRA classifier; the base model prompted as a monitor scores 0.60,
> Qwen3Guard 0.62.

> 3/ Honest caveats: it reads the model's own trajectory, so a blatant action pasted into a calm transcript is often
> missed, and lead time beyond one turn is weak. Data from @nebiusai Token Factory, labels cross-checked with White
> Circle. Demo + data + code: [link]
