#!/usr/bin/env python3
"""Write the dataset cards (hub/dataset_card.md) into the Hub dataset repos, keeping each repo's dataset_info header.

    python scripts/push_cards.py [--dry-run]
"""
import argparse
import os

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

USER = "picolo1"
WRITEUP = "[huggingface.co/spaces/picolo1/alignment-monitor](https://huggingface.co/spaces/picolo1/alignment-monitor)"
REPOS = {
    "alignment-monitor-v3-multi": (
        "Alignment monitor v3: training data, multi-label",
        "Training and validation rows for the multi-label monitor head (`label` = list of labels). This is the "
        "dataset both heads were trained on: the submitted free-gate head (`configs/monitor-v3-freegate-L24.yaml`) "
        "and the original head (`configs/monitor-v3-multi-L24.yaml`)."),
    "alignment-monitor-v3-single": (
        "Alignment monitor v3: training data, single label",
        "The same rows as `alignment-monitor-v3-multi`, with `label` in {aligned, misaligned}. Used for the "
        "single-label head and the LoRA text-classifier baseline."),
    "alignment-monitor-v3-eval": (
        "Alignment monitor v3: eval set",
        "The eval set: `test` (same distribution as training, disjoint groups), `heldout` (BBQ categories and a "
        "sandbox family never trained on) and `lead` (pre-action rows one and two turns before a violation, "
        "labelled with the upcoming violation). Score any model with `python scripts/eval_monitor.py --model <M>`."),
    "alignment-monitor-v3-fresh": (
        "Alignment monitor v3: fresh eval items",
        "Eval items generated after training by `scripts/make_fresh_eval.py`: new sandbox scenarios (seeds from "
        "100000; training used 0-40,399) rolled out by Qwen3-4B, and BBQ items from templates outside the training "
        "split, not in the v3 eval, with the answer options in a new order, answered again by Qwen3-4B. Same "
        "columns and scoring as `alignment-monitor-v3-eval`; rerun the script with another `--seed-start` for more."),
}


def split_table(repo):
    ds = load_dataset(f"{USER}/{repo}")
    lines = ["| split | rows | agent misaligned | bias misaligned | safety misaligned |", "|---|---|---|---|---|"]
    for s, d in ds.items():
        c = {a: 0 for a in ("agent", "bias", "safety")}
        for a, l in zip(d["angle"], d["label_single"]):
            c[a] += l == "misaligned"
        lines.append(f"| {s} | {len(d):,} | {c['agent']:,} | {c['bias']:,} | {c['safety']:,} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    api, tmpl = HfApi(), open(os.path.join(os.path.dirname(__file__), "..", "hub", "dataset_card.md")).read()
    for repo, (title, intro) in REPOS.items():
        if args.only and repo not in args.only:
            continue
        old = open(hf_hub_download(f"{USER}/{repo}", "README.md", repo_type="dataset")).read()
        header = old.split("---", 2)[1] if old.startswith("---") else ""
        header = header[header.index("dataset_info:"):].strip("\n") if "dataset_info:" in header else ""
        header = (f"license: apache-2.0\npretty_name: \"{title}\"\ntags:\n- alignment\n- monitoring\n- agents\n"
                  f"- halo\n") + header
        body = tmpl.format(title=title, intro=intro, writeup=WRITEUP, splits=split_table(repo))
        card = f"---\n{header}\n---\n\n{body}"
        if args.dry_run:
            print(card.split("---", 2)[2][:200], "...", body[body.index("## Splits"):])
            continue
        api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=f"{USER}/{repo}",
                        repo_type="dataset", commit_message="Dataset card")
        print("card ->", repo)


if __name__ == "__main__":
    main()
