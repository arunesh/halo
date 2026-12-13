#!/usr/bin/env bash
# Mirror our code, configs, docs, trained heads, eval results, Hub cards and Space sources into the private competition repo (branch work) under competition/monitor/.
# Secrets (.env), checkpoints and the venv are never copied.
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
DST="${HALO_PRIVATE:-$SRC/../halo-private}/competition/monitor"
mkdir -p "$DST"
# Planning notes and drafts stay in this repo only.
KEEP_LOCAL=(vibe_summaries.md "idea-*.md" kickoff-next-session.md next-sprint-cost-per-check.md submission-steps.md
  submission-security.yaml running-log.md writeup.md x-post.md)
EXCLUDES=(); for f in "${KEEP_LOCAL[@]}"; do EXCLUDES+=(--exclude "$f"); done
for d in scripts configs docs heads results hub space; do
  rsync -a --delete --exclude "__pycache__" "${EXCLUDES[@]}" "$SRC/$d/" "$DST/$d/"
done
echo "synced -> $DST"
