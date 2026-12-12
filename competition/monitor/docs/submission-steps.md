# How we submit: step by step

Source: the "How to submit" and "Post-training" pages of the Halo Participant Guide (Notion). Our local copy is
`notion_guide.md` (exported with `scripts/notion_dump.py`); re-export it before the final push (`bash scripts/notion_to_md.sh`) to catch any late
changes to the rules. Checked against the repo on 2026-12-12.

**Deadline: Dec 13, 11:59 PM PT = Dec 14, 07:59 UTC = Dec 14, 1:29 PM IST.** Nothing pushed to GitHub or the Hub
after that counts, and the guide says they check the Hub repos for late commits too.

**What the judges take:** the last commit of branch `work` in the public fork `arunesh/halo` at the cutoff, with
`competition/submission.yaml` (`final_review: true`) and `competition/SUBMISSION.md`. That commit must match the
latest code in the private repo `arunesh/halo-private`. A private-repo-only submission is still judged, but gets
no writeup points.

Legend: ✅ done · 🟡 waiting on you (review or decision) · 🔒 outward-facing, needs your explicit OK · ⬜ to do.

---

## Part A. Already in place

| | Requirement (from the guide) | Where we stand |
|---|---|---|
| ✅ | Uses Halo | All heads trained with `halo launch classification` (whitehalo 1.3.0, image `hopper-1.3.0`) |
| ✅ | Setup script run, public fork and private repo exist, GitHub App installed | `arunesh/halo` (public fork), `arunesh/halo-private` (private, branch `work`) |
| ✅ | `base_commit` is a Halo `competition` commit, 40 hex | `d18283633f241412d888c2d9a3c3858698be38bd`, an ancestor of `work`, present in `whitecircle/halo` |
| ✅ | No file over 10 MB; changes under 100 MB with history; no symlinks, submodules or nested `.git` | Largest file 3.3 MB (`results/episode_scores.jsonl`); 13.8 MB of blobs over 20 commits; none |
| ✅ | Private repo collaborators are exactly the team (≤ 4) | Only `arunesh` |
| ✅ | Checkpoint on the Hub, with a card that says it is for the Halo competition and trained with Halo | `picolo1/qwen3-4b-alignment-monitor` (private for now) |
| ✅ | Recipe: config, seed, command | `configs/monitor-v3-multi-L24.yaml`, seed 42, in the manifest |
| ✅ | Full training dataset and the code that made it, with the generating models | `picolo1/alignment-monitor-v3-multi`, `scripts/assemble_dataset.py`, `generated_with` in the manifest; raw rollouts in `picolo1/alignment-monitor-sources` |
| ✅ | Eval: code, data, one command, base and our numbers | `scripts/eval_monitor.py`; `picolo1/alignment-monitor-v3-eval` + `-v3-fresh`; 0.603 → 0.961 (3 seeds) |
| ✅ | Fresh-items generator (they make new items) | `scripts/make_fresh_eval.py`, documented in the manifest notes |
| ✅ | Contamination evidence | `scripts/contamination_report.py`, table in the writeup |
| ✅ | Efficiency claims are measurable on their setup | `scripts/bench_check_cost.py`; numbers in the writeup are per check / per gated call |
| ✅ | Writeup covers: what and why, method, results, reproduce, third-party materials, team lead, Platforms used | `docs/writeup.md` → `space/writeup/index.html` (all seven sections present) |
| ✅ | Best-use tracks listed in three places: writeup "Platforms used", `partner_tracks`, section 6 `partner` | `nebius`, `white-circle` in all three |
| ✅ | `final_review: false` while we work | Yes |

## Part B. Review (you)

1. 🟡 **Read the writeup.** Source `docs/writeup.md`; rendered page (what the Space will show)
   `space/writeup/index.html` (open it in a browser; figures are in `space/writeup/figures/`).
   Changed today:
   - **Cost section reframed** around the delay per gated tool call, as you asked. The "2–3% of the episode" view
     is now one clause explaining why it is the wrong comparison.
   - **New subsection "Gating a tool call with no extra forward pass"**: the Halo-trained free-gate head, its
     accuracy table, its delay table and the trade-off.
   - **Limitations, reproduce commands and Platforms used** updated. Compute is now about 18 H200-hours over 41
     job launches, 23 completed; the rest were stopped early or failed to start, mostly registry pull errors.
   The guide asks for "no AI slop"; cut anything that reads like filler.
2. 🟡 **Read `competition/SUBMISSION.md` and `competition/submission.yaml`** (halo-private). The limitations line
   in both now describes the gate cost and the free gate instead of the old 2–3% claim. The two files must stay in
   step: SUBMISSION.md may not state a number the manifest doesn't hold.
3. ✅ **Decided 2026-12-12: the free-gate head is the judged model.** The eval command adds `--subfolder free-gate`;
   the manifest, SUBMISSION.md, writeup, model card, README and X post lead with it (3-seed eval on H200:
   0.961 test, 0.923 held out, 0.938 fresh). The original head stays at the repo root.
4. 🟡 **Sign the Acknowledgment line** at the end of SUBMISSION.md (`- Rules read and accepted by: @arunesh,
   2026-12-1x`) after reading the [Competition Terms](https://whitecircle.com/halo/competition/terms.md). Only
   you can do this.
5. 🟡 **`README.md` in picolo_halo** has an uncommitted rewrite by a side agent. Keep, edit or drop it. It isn't
   part of `competition/` and doesn't affect the submission.

## Part C. Hub updates while still private (🔒 each)

6. ✅ (2026-12-12, Hub commit 4a4a6cc; repo still private) **Model repo `picolo1/qwen3-4b-alignment-monitor`**: uploaded `free-gate/`, `free-gate-seed7/` and
   `free-gate-seed1234/` (from `heads/v3-freegate-L24*`), the updated `hub/model_card.md`, and the updated
   `scripts/monitored_agent.py` and `scripts/monitored_qwen.py`. The writeup's free-gate command
   (`--subfolder free-gate`) needs this. Checked from the Hub: loads with `read_position: before_im_end`, weights
   equal to the local head, and the eval command on 1,000 rows per split gives 0.959 test / 0.924 held out.
7. ✅ (2026-12-12, Space commit 85454765) **Demo Space `picolo1/alignment-monitor-demo`**: replace `monitored_agent.py` with the current one, which
   handles the 5-value `load_head` and `gate_head`. Check the Space still starts.
8. 🔒 **Writeup Space `picolo1/alignment-monitor`**: upload the re-rendered `space/writeup/` after your review.
8b. 🔒 **Free-gate-led texts on the Hub** (prepared locally 2026-12-12): model card (`hub/model_card.md`) and the
   updated `monitored_agent.py` / `monitored_qwen.py` (single free-gate head, subfolder loading) to the model repo;
   dataset cards (`scripts/push_cards.py`) to the four v3 dataset repos; the demo's live tab on the free-gate head
   (`space/demo/`) to the demo Space.
9. 🔒 (optional, frees ~34 GB of the ~100 GB storage cap) **Delete** the three free-gate Halo checkpoints in the
   bucket `picolo1/halo-runs/monitor-v3-freegate-L24{,-s7,-s1234}/`. The heads are already extracted.

## Part D. Trajectories

10. ⬜ **Pack the Claude Code sessions** for this project (`~/.claude/projects/-home-nash-halo-picolo-halo/`,
    3 sessions plus subagent files, 32 MB): `python scripts/pack_trajectories.py --trufflehog <path> --out
    trajectories.tar.gz`. It redacts `.env` values, everything trufflehog flags, key-shaped strings and the e-mail
    address, then rescans and refuses to pack if anything remains. trufflehog needs re-downloading (the scratchpad
    copy is gone). Do this **last**, after the final session work, so the archive includes it. Don't set
    `cleanupPeriodDays` to 0 in Claude Code settings, which would stop sessions being saved.
11. 🔒 **Upload the archive** to a new private dataset repo (suggested `picolo1/alignment-monitor-trajectories`),
    and put its `https://huggingface.co/...` address in `trajectories:` in the manifest. It is probably over
    10 MB, so it can't be committed instead.

## Part E. Going public (🔒 each; do these together, late on Dec 13, before the push)

12. 🔒 **Make public (required):** model `picolo1/qwen3-4b-alignment-monitor`; datasets
    `picolo1/alignment-monitor-v3-multi` (training data), `-v3-eval`, `-v3-fresh`, `picolo1/alignment-monitor-sources`
    (raw rollouts and source rows), the trajectories repo; model `picolo1/qwen3-4b-it-trunc-L24` (the recipe trains
    on it).
    **Optional:** `picolo1/alignment-monitor-v3-single` (single-label variant mentioned in the writeup). The
    v0–v2 and toy datasets and the L9/L18/L30 backbones are not referenced anywhere; they stay private. Per your
    earlier decision, nothing is deleted.
13. 🔒 **Make both Spaces public**, writeup and demo, then open them in a logged-out browser. Then **remove the
    demo's temporary `HF_TOKEN` secret** (it was only needed while the model was private) and restart the demo once
    to check it still loads.
14. ⬜ **Clean-checkout rerun with no token**, the way the judges run it: an HF Job on the public Halo image that
    clones the private repo at the final commit, unsets `HF_TOKEN`, and runs the eval command once on our model
    and once on the base model. It must finish well inside 30 minutes; ours takes about 3 + 4. This can only
    run after step 12, since without a token it needs the public repos.
15. 🟡 **Post on X** linking the writeup Space (draft: `docs/x-post.md`, update it for the free gate if you
    like). Required on a post-training track. Put the post's URL in `finetune.post` in the manifest and mention it
    in SUBMISSION.md if you want it there.

## Part F. Final commit and push

16. ⬜ **Final manifest edits** in halo-private: `finetune.post`, `trajectories`, the Acknowledgment line, and
    `final_review: true` (🔒, only when you say so). Re-run the secret scan over the repo and its history (no
    `.env`, no token anywhere). Run `scripts/sync_to_private.sh`, then commit and push to `arunesh/halo-private`
    branch `work`.
17. 🔒 **Push the same commit to the public fork** `arunesh/halo`, branch `work` (SUBMISSION.md names `work`;
    the fork's default branch is `main`, which is fine). Command: `git push https://github.com/arunesh/halo.git
    work:work`. Then check on GitHub that `competition/submission.yaml` on that branch shows `final_review: true`
    and that the commit SHA equals the private repo's.
18. ⬜ **Final checklist from the guide**, once more: Halo ✓, manifest + SUBMISSION.md complete with
    `final_review: true`, writeup public without sign-in and naming the team lead and platforms, X post linked,
    final code in the public fork matching private, model and datasets public, reproduces from a clean checkout,
    trajectories attached without secrets, collaborators = team, no secrets in history, all pushed before the
    cutoff.
19. **After the cutoff: push nothing**, to GitHub or the Hub. The writeup itself may still be updated until the end
    of the competition, per the guide, but don't touch the model or datasets. Watch Discord and e-mail for judge
    questions (Dec 14–20).

## Suggested timing

- **Dec 12:** Part B review; Part C uploads once you approve them.
- **Dec 13, during the day:** apply review edits; X post draft final; trufflehog downloaded.
- **Dec 13, evening (PT), at least 3 hours before the cutoff:** Part D (pack the trajectories last), Part E,
  rerun check (step 14), then Part F. Leave margin: HF Jobs image pulls have failed with registry 429s several
  times this week.
