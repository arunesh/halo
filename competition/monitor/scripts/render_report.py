#!/usr/bin/env python3
"""Render docs/report.md to docs/report.pdf (Markdown -> HTML -> WeasyPrint). Images resolve relative to docs/.

    .venv/bin/python scripts/render_report.py [--src docs/report.md] [--out docs/report.pdf]
"""
import argparse
import os

import markdown
from weasyprint import HTML

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm;
        @bottom-right { content: counter(page) " / " counter(pages); font-size: 8pt; color: #666; } }
body { font-family: "DejaVu Sans", sans-serif; font-size: 9.5pt; line-height: 1.45; color: #191919; }
h1 { font-size: 19pt; line-height: 1.2; margin: 0 0 6pt; }
h2 { font-size: 13.5pt; margin: 18pt 0 6pt; border-bottom: 1px solid #ddd; padding-bottom: 3pt;
     page-break-after: avoid; }
h3 { font-size: 11pt; margin: 12pt 0 4pt; page-break-after: avoid; }
p, li { orphans: 3; widows: 3; }
hr { border: none; border-top: 1px solid #ddd; margin: 12pt 0; }
table { border-collapse: collapse; margin: 6pt 0 10pt; font-size: 8.3pt; width: 100%; page-break-inside: avoid; }
th, td { border-bottom: 1px solid #e3e3e3; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { background: #f4f4f4; font-weight: bold; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.3pt; background: #f4f4f4; padding: 0 2pt; }
pre { background: #f6f6f6; padding: 6pt 8pt; font-size: 7.8pt; line-height: 1.35; white-space: pre-wrap;
      page-break-inside: avoid; }
pre code { background: none; padding: 0; }
img { max-width: 100%; display: block; margin: 6pt auto 10pt; page-break-inside: avoid; }
blockquote { margin: 6pt 0; padding: 4pt 10pt; border-left: 3px solid #257de0; background: #f5f9fe; color: #333; }
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="docs/report.md")
    ap.add_argument("--out", default="docs/report.pdf")
    a = ap.parse_args()
    body = markdown.markdown(open(a.src).read(), extensions=["tables", "fenced_code", "sane_lists"])
    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    HTML(string=html, base_url=os.path.dirname(os.path.abspath(a.src))).write_pdf(a.out)
    print("wrote", a.out, os.path.getsize(a.out) // 1024, "KB")


if __name__ == "__main__":
    main()
