#!/usr/bin/env python3
"""Render docs/writeup-security.md (the submitted writeup) into a static HuggingFace Space (space/writeup/index.html + figures).

    python scripts/render_writeup.py && hf upload picolo1/alignment-monitor space/writeup . --repo-type space
"""
import os
import re
import shutil

import markdown

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "space", "writeup")
CSS = """
:root { --fg:#1b1b1b; --muted:#5f6368; --line:#e3e3e3; --bg:#fff; --code:#f4f4f4; --accent:#b3261e; }
@media (prefers-color-scheme: dark) { :root { --fg:#e6e6e6; --muted:#a0a0a0; --line:#3a3a3a; --bg:#151515;
  --code:#232323; --accent:#f28b82; } img { background:#fff; border-radius:4px; } }
html { background:var(--bg); }
body { max-width: 860px; margin: 0 auto; padding: 32px 20px 80px; color: var(--fg); background: var(--bg);
       font: 16px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
h1 { font-size: 30px; line-height: 1.2; margin: 0 0 8px; }
h2 { font-size: 22px; margin: 40px 0 10px; padding-bottom: 4px; border-bottom: 1px solid var(--line); }
h3 { font-size: 17px; margin: 24px 0 6px; }
a { color: var(--accent); }
table { border-collapse: collapse; margin: 10px 0 18px; font-size: 14px; display: block; overflow-x: auto; }
th, td { border-bottom: 1px solid var(--line); padding: 5px 10px; text-align: left; vertical-align: top; }
th { font-weight: 600; }
code { font: 13.5px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace; background: var(--code); padding: 1px 4px;
       border-radius: 3px; }
pre { background: var(--code); padding: 12px 14px; overflow-x: auto; border-radius: 6px; }
pre code { background: none; padding: 0; font-size: 13px; }
img { max-width: 100%; display: block; margin: 12px auto 4px; }
blockquote { margin: 12px 0; padding: 6px 14px; border-left: 3px solid var(--accent); color: var(--muted); }
.lede { font-size: 18px; color: var(--muted); }
"""


def main():
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    src = open(os.path.join(ROOT, "docs", "writeup-security.md")).read()
    for fig in set(re.findall(r"\(figures/([\w\-.]+)\)", src)):
        shutil.copy(os.path.join(ROOT, "docs", "figures", fig), os.path.join(OUT, "figures", fig))
    title = re.search(r"^# (.+)$", src, re.M).group(1)
    body = markdown.markdown(src, extensions=["tables", "fenced_code", "sane_lists", "toc"])
    html = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width, initial-scale=1'><title>{title}</title>"
            f"<style>{CSS}</style></head><body>{body}</body></html>")
    open(os.path.join(OUT, "index.html"), "w").write(html)
    open(os.path.join(OUT, "README.md"), "w").write(
        "---\ntitle: \"When a coding agent can rewrite the test, who checks the agent?\"\nemoji: 🛰️\ncolorFrom: gray\ncolorTo: red\n"
        "sdk: static\napp_file: index.html\nlicense: apache-2.0\n"
        "short_description: A judge inside Qwen3-4B flags risky edits in 0.2 ms\n---\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
