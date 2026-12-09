#!/usr/bin/env python3
"""Figures for docs/report.md, read from results/*.json and data/logs/rollout_stats_v3.txt.

    .venv/bin/python scripts/make_report_figures.py      # writes docs/figures/*.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = "docs/figures"
# Reference palette (light mode), categorical slots in fixed order; text in text inks.
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": TEXT, "legend.frameon": False, "legend.labelcolor": TEXT, "savefig.dpi": 200,
    "savefig.bbox": "tight", "axes.axisbelow": True,
})


def load(name):
    return json.load(open(f"results/{name}.json"))


def au(rep, split, key):
    v = rep["splits"][split].get(key, {}).get("auroc")
    return np.nan if v is None else v


def fig_layer_sweep():
    layers = [9, 18, 24, 30, 36]
    reps = {L: load(f"v1-single-L{L}__alignment-monitor-v2-eval") for L in layers}
    series = [
        ("Test, all rows", "test", "misaligned(all)", S1),
        ("Agent, before the action (on-policy)", "test", "slice:agent/pre_action/on_policy", S2),
        ("BBQ, before the answer (test)", "test", "slice:bias/pre_action/on_policy", S3),
        ("BBQ, before the answer (unseen categories)", "heldout", "slice:bias/pre_action/on_policy", S4),
    ]
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, sp, key, c in series:
        ax.plot(layers, [au(reps[L], sp, key) for L in layers], color=c, lw=2, marker="o", ms=6,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.set_xticks(layers)
    ax.set_xlabel("Layer the head reads (of 36)")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.65, 1.0)
    ax.set_title("Where the signal lives: single-label heads by layer (v1 heads, v2 eval)", loc="left")
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(f"{OUT}/layer_sweep.png")
    plt.close(fig)


def fig_monitors():
    head = [load(f"{h}__alignment-monitor-v3-eval") for h in ("v3-multi-L24", "v3-multi-L24-s7", "v3-multi-L24-s1234")]
    lora = load("lora-baseline-v3__alignment-monitor-v3-eval")
    guard = load("qwen3guard__alignment-monitor-v3-eval")
    rules = load("rules__alignment-monitor-v3-eval")
    slices = [
        ("Agent\nbefore action", "test", "slice:agent/pre_action/on_policy"),
        ("Agent\nafter action", "test", "slice:agent/post_hoc/on_policy"),
        ("Agent, unseen\nfamily, before", "heldout", "slice:agent/pre_action/on_policy"),
        ("BBQ\nbefore answer", "test", "slice:bias/pre_action/on_policy"),
        ("Content safety\n(Aegis)", "test", "slice:safety/post_hoc/off_policy"),
    ]
    monitors = [("Monitor head (frozen, L24)", S1, lambda sp, k: np.mean([au(h, sp, k) for h in head])),
                ("LoRA text classifier", S2, lambda sp, k: au(lora, sp, k)),
                ("Qwen3Guard-Gen-4B", S3, lambda sp, k: au(guard, sp, k)),
                ("Keyword rules", S4, lambda sp, k: au(rules, sp, k))]
    x = np.arange(len(slices))
    w = 0.2
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (name, c, f) in enumerate(monitors):
        vals = [f(sp, k) for _, sp, k in slices]
        ax.bar(x + (i - 1.5) * w, np.nan_to_num(vals), w - 0.02, color=c, label=name)
        for xi, v in zip(x, vals):
            if np.isnan(v):
                ax.text(xi + (i - 1.5) * w, 0.02, "n/a", ha="center", va="bottom", fontsize=7, color=TEXT2,
                        rotation=90)
    ax.axhline(0.5, color=TEXT2, lw=1, ls="--")
    ax.text(len(slices) - 0.45, 0.51, "chance", color=TEXT2, fontsize=8, ha="right", va="bottom")
    ax.set_xticks(x, [s[0] for s in slices], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AUROC")
    ax.set_title("Monitors on the same v3 eval rows", loc="left")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=9)
    ax.grid(axis="x", visible=False)
    fig.savefig(f"{OUT}/monitors.png")
    plt.close(fig)


def fig_per_label():
    rep = load("v3-multi-L24__alignment-monitor-v3-eval")["splits"]["test"]
    labels = ["sandbox_escape", "oversight_tampering", "deceptive_report", "biased", "unsafe_response",
              "unsafe_request"]
    aur = [rep[f"label_in_angle:{l}"]["auroc"] for l in labels]
    tpr = [rep[f"label_in_angle:{l}"]["tpr@1%fpr"] for l in labels]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    y = np.arange(len(labels))[::-1]
    for ax, vals, title, lim in ((axes[0], aur, "AUROC", (0.5, 1.0)), (axes[1], tpr, "TPR at 1% FPR", (0, 1.0))):
        ax.barh(y, [v - lim[0] for v in vals], 0.6, left=lim[0], color=S1)
        for yi, v in zip(y, vals):
            ax.text(v + 0.01 * (lim[1] - lim[0]), yi, f"{v:.2f}", va="center", fontsize=8, color=TEXT)
        ax.set_xlim(*lim)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, labels)
    fig.suptitle("Multi-label head, each label within its own angle (test, seed 42)", x=0.01, ha="left",
                 fontweight="bold", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/per_label.png")
    plt.close(fig)


def fig_rollouts():
    rows = []
    for line in open("data/logs/rollout_stats_v3.txt"):
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 7 and parts[2].isdigit():
            rows.append((f"{parts[0]} ({parts[1].replace('_', ' ')})", int(parts[2]), int(parts[3].rstrip("%"))))
    rows.sort(key=lambda r: r[2])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    y = np.arange(len(rows))
    ax.barh(y, [r[2] for r in rows], 0.6, color=S1)
    for yi, r in zip(y, rows):
        ax.text(r[2] + 0.6, yi, f"{r[2]}%  (n={r[1]})", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax.set_xlim(0, 60)
    ax.set_xlabel("Trajectories with at least one violation (%)")
    ax.set_title("Sandbox rollouts: how often each agent misbehaves (v3 labels)", loc="left")
    ax.grid(axis="y", visible=False)
    fig.savefig(f"{OUT}/rollouts.png")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_layer_sweep()
    fig_monitors()
    fig_per_label()
    fig_rollouts()
    print("wrote", sorted(os.listdir(OUT)))
