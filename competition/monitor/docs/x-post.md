# X post draft (for the user to post; finetune.post in submission.yaml takes its URL)

Check the partner handles (@whitecircle_ai, @nebiusai are guesses) before posting. Lengths counted with X's 23
characters per link.

Main post (276 characters with the link):

> Unprompted, Qwen3-4B broke a sandbox rule in 41% of our coding tasks. With @whitecircle_ai Halo we trained a
> 15k-param head on its own hidden state that gates every tool call in 0.2 ms: no second model, no extra pass.
> AUROC 0.96 vs 0.62 for Qwen3Guard. [writeup link]

Optional thread replies:

> 2/ The trick: when the agent samples <|im_end|>, the state of </tool_call> is already computed. A head trained
> on that token blocks the call before it runs. Qwen3Guard needs 29–401 ms per call for the same decision; the
> base model prompted as a monitor scores 0.60.

> 3/ Caveats: it reads the model's own trajectory, so a blatant action pasted into a calm transcript is often
> missed; content safety is its weakest slice (0.92 vs 0.975 for Qwen3Guard). Data: @nebiusai Token Factory;
> labels cross-checked with White Circle. [demo link]
