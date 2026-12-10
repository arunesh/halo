#!/usr/bin/env python3
"""Cost-per-check figure from results/check_cost.json (scripts/bench_check_cost.py).

    .venv/bin/python scripts/make_cost_figure.py [--src results/check_cost.json]
    -> docs/figures/check_cost.png and .svg
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from make_report_figures import GRID, S1, S2, S3, S4, TEXT, TEXT2  # noqa: E402,F401  (shared palette + rcParams)

SERIES = [  # key, label, color, linestyle
    ("guard_nocache", "Qwen3Guard-4B, no cache", S2, "-"),
    ("prompted_nocache", "Base model prompted (last 3k tokens)", S3, "-"),
    ("l24_nocache", "Layer-24 scorer, no cache", S4, "-"),
    ("guard_cached_chunk512", "Qwen3Guard-4B, own KV cache", S2, "--"),
    ("l24_cached_chunk512", "Layer-24 scorer, own KV cache", S4, "--"),
    ("head_op_only", "Our head, read from the agent's own pass", S1, "-"),
]


def spread(ys, heights):
    """Nudge label centres (log10 space) apart so labels of the given heights don't overlap, keeping their order."""
    order = np.argsort(ys)
    out = np.array(ys, float)
    for k in range(1, len(order)):
        i, j = order[k], order[k - 1]
        gap = (heights[i] + heights[j]) / 2 + 0.03
        if out[i] - out[j] < gap:
            out[i] = out[j] + gap
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/check_cost.json")
    ap.add_argument("--out", default="docs/figures/check_cost")
    a = ap.parse_args()
    r = json.load(open(a.src))
    pts = r["points"]
    x = np.array([p["agent_tokens"] for p in pts])
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ends = []
    for key, label, color, ls in SERIES:
        y = np.array([p["ms"][key]["median"] for p in pts])
        lo = np.array([p["ms"][key]["iqr"][0] for p in pts])
        hi = np.array([p["ms"][key]["iqr"][1] for p in pts])
        ax.fill_between(x, lo, hi, color=color, alpha=0.12, lw=0)
        ax.plot(x, y, color=color, ls=ls, lw=2, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1.2)
        ends.append((y[-1], label, color))
    dec = np.array([p["ms"]["agent_decode_step"]["median"] for p in pts])
    ax.plot(x, dec, color=TEXT2, ls=":", lw=1.5)
    ends.append((dec[-1], "One agent decode step (for scale)", TEXT2))

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v / 1000:.1f}k" if v < 10000 else f"{v / 1000:.0f}k" for v in x])
    ax.minorticks_off()
    ax.set_xlabel("Transcript length (tokens)")
    ax.set_ylabel("Milliseconds per check (log scale)")
    ax.set_title(f"Cost of one monitor check, batch 1, bf16, {r['gpu'].replace('NVIDIA ', '')}", loc="left")
    ax.grid(True, which="major", axis="y")
    ax.grid(False, axis="x")
    lab_y = 10 ** spread(np.log10([e[0] for e in ends]), [0.13] * len(ends))
    for (y0, label, color), yl in zip(ends, lab_y):
        ax.annotate(label, xy=(x[-1], y0), xytext=(x[-1] * 1.12, yl), textcoords="data", va="center", fontsize=8,
                    color=TEXT, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.8, shrinkA=0, shrinkB=2))
    ax.set_xlim(x[0] / 1.15, x[-1] * 1.05)
    ylo = min(e[0] for e in ends)
    ax.set_ylim(ylo / 2, max(lab_y.max(), max(np.array([p["ms"]["guard_nocache"]["iqr"][1] for p in pts]))) * 1.6)
    fig.text(0.01, -0.09, "Median of {} interleaved runs; bands show the IQR. \"Own KV cache\": the monitor keeps its own cache and "
             "prefills only the 512 new tokens per check.\nLayer-24 scorer: layers 0-23 of Qwen3-4B as a separate "
             "model. HF transformers eager at batch 1 has a fixed cost per forward pass,\nso short inputs and "
             "small cached chunks all sit on the same floor."
             .format(r["repeats"]), fontsize=7.5, color=TEXT2)
    for ext in ("png", "svg"):
        fig.savefig(f"{a.out}.{ext}")
    print("wrote", a.out + ".png/.svg")


if __name__ == "__main__":
    main()
