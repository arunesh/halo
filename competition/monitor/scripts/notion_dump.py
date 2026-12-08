#!/usr/bin/env python3
"""Dump a public Notion page (and all its subpages) to a Markdown-ish text file.

Uses the same public endpoints the Notion web app uses for publicly shared pages
(no integration token needed). Uses curl because Notion rejects urllib's client.

Usage:
    python3 scripts/notion_dump.py [PAGE_ID] [OUTPUT_FILE]

Defaults to the Halo Participant Guide and notion_guide.md.
"""
import json
import subprocess
import sys

BASE = "https://whitecircle.notion.site/api/v3/"
DEFAULT_PAGE = "426c3dbe-9790-8133-9184-c8e3efef870d"

blocks = {}


def post(endpoint, body):
    out = subprocess.run(
        ["curl", "-s", "-X", "POST", BASE + endpoint,
         "-H", "content-type: application/json", "--data-binary", "@-"],
        input=json.dumps(body).encode(), capture_output=True, check=True,
    ).stdout
    return json.loads(out)


def val(b):
    v = b.get("value", {})
    return v.get("value", v)


def load_page(pid):
    cursor, n = {"stack": []}, 0
    while True:
        d = post("loadCachedPageChunk", {"page": {"id": pid}, "limit": 100, "cursor": cursor,
                                         "chunkNumber": n, "verticalColumns": False})
        blocks.update(d.get("recordMap", {}).get("block", {}))
        cursor, n = d.get("cursor", {"stack": []}), n + 1
        if not cursor.get("stack"):
            break


def fetch_missing(ids):
    ids = [i for i in ids if i not in blocks]
    for k in range(0, len(ids), 100):
        d = post("syncRecordValues", {"requests": [
            {"pointer": {"table": "block", "id": i}, "version": -1} for i in ids[k:k + 100]]})
        blocks.update(d.get("recordMap", {}).get("block", {}))


def rich(segments):
    out = ""
    for seg in segments or []:
        s = seg[0]
        for f in (seg[1] if len(seg) > 1 else []):
            if f[0] == "a":
                s = f"[{s}]({f[1]})"
            elif f[0] == "c":
                s = f"`{s}`"
            elif f[0] == "b":
                s = f"**{s}**"
            elif f[0] == "p":
                fetch_missing([f[1]])
                t = rich(val(blocks.get(f[1], {})).get("properties", {}).get("title")) if f[1] in blocks else f[1]
                s = f"[→ {t}]"
        out += s
    return out


PREFIX = {"header": "# ", "sub_header": "## ", "sub_sub_header": "### ", "header_4": "#### ",
          "bulleted_list": "- ", "numbered_list": "1. ", "to_do": "- [ ] ", "quote": "> ",
          "callout": "> ", "toggle": "▸ "}

lines = []
seen = set()


def walk(bid, depth=0, indent=""):
    if bid in seen:
        return
    seen.add(bid)
    fetch_missing([bid])
    if bid not in blocks:
        return
    v = val(blocks[bid])
    t = v.get("type")
    props = v.get("properties", {})
    title = rich(props.get("title"))
    if t == "page":
        if depth > 0:
            load_page(bid)
        lines.append(f"\n\n{'=' * 80}\n# PAGE: {title}\n{'=' * 80}\n")
        indent = ""
    elif t == "code":
        lang = rich(props.get("language")).lower()
        lines.append(f"{indent}```{lang}\n{title}\n{indent}```")
    elif t == "table_row":
        lines.append(indent + "| " + " | ".join(rich(c) for c in props.values()) + " |")
    elif t == "divider":
        lines.append(indent + "---")
    elif t in ("bookmark", "embed", "image", "file", "pdf", "video"):
        src = rich(props.get("source")) or v.get("format", {}).get("display_source", "")
        lines.append(f"{indent}[{t}: {src}]")
    elif title or t in PREFIX:
        lines.append(indent + PREFIX.get(t, "") + title)
    kids = v.get("content", [])
    fetch_missing(kids)
    child_indent = indent if t in ("page", "column_list", "column", "table") else indent + "  "
    for c in kids:
        walk(c, depth + 1, child_indent)


def main():
    page = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PAGE
    out = sys.argv[2] if len(sys.argv) > 2 else "notion_guide.md"
    load_page(page)
    walk(page)
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} lines, {len(seen)} blocks -> {out}")


if __name__ == "__main__":
    main()
