#!/usr/bin/env bash
# Re-export the Halo Participant Guide from Notion to Markdown and show what changed since our saved copy.
#
#   bash scripts/notion_to_md.sh [OUT_DIR]
#
# Writes OUT_DIR/notion_guide_new.md (whole guide, all subpages) and OUT_DIR/how_to_submit.md (that page alone),
# then diffs the new guide against notion_guide.md. It does not overwrite notion_guide.md; copy it over yourself
# if you want to keep the new version.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-/tmp/claude-1001/s/106837659385/scratchpad}"
mkdir -p "$OUT"
GUIDE=426c3dbe-9790-8133-9184-c8e3efef870d          # Participant Guide (root page)
SUBMIT=426c3dbe-9790-81f7-af37-c3387c946dd8         # How to submit
python3 scripts/notion_dump.py "$GUIDE" "$OUT/notion_guide_new.md"
python3 scripts/notion_dump.py "$SUBMIT" "$OUT/how_to_submit.md"
echo "wrote $OUT/notion_guide_new.md and $OUT/how_to_submit.md"
echo "---- changes since notion_guide.md (empty = none) ----"
diff notion_guide.md "$OUT/notion_guide_new.md" || true
