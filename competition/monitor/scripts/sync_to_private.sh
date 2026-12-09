#!/usr/bin/env bash
# Mirror our code, configs, docs, trained heads, eval results, Hub cards and Space sources into the private competition repo (branch work) under competition/monitor/.
# Secrets (.env), checkpoints and the venv are never copied.
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
DST="${HALO_PRIVATE:-$SRC/../halo-private}/competition/monitor"
mkdir -p "$DST"
for d in scripts configs docs heads results hub space; do
  rsync -a --delete --exclude "__pycache__" --exclude "vibe_summaries.md" "$SRC/$d/" "$DST/$d/"
done
echo "synced -> $DST"
