#!/usr/bin/env python3
"""Collect our Claude Code session logs for this project, redact secrets, and pack them for the submission.

    python scripts/pack_trajectories.py --trufflehog /path/to/trufflehog --out trajectories.tar.gz

Redacts: every value in .env (keys, environment ids), every string trufflehog flags (verified or not), API-key-
shaped strings (hf_, sk-, wcus-/wc-, nb-), the user's e-mail addresses and the names of unrelated projects, and account ids.
trufflehog runs with --no-verification, so no candidate key is ever sent to a provider. Then scans the redacted copy again and
refuses to pack if anything is left.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import tarfile

SESS = os.path.expanduser("~/.claude/projects/-home-nash-halo-picolo-halo")
PATTERNS = [r"hf_[A-Za-z0-9]{30,}", r"sk-[A-Za-z0-9_\-]{20,}", r"wcus-[A-Za-z0-9_\-]{16,}", r"\bwc-[A-Za-z0-9_\-]{20,}",
            r"(?i)[A-Za-z0-9._%+-]+@picolo\.(?:network|dev)", r"aruneshm@[A-Za-z0-9.-]+",
            r"-home-nash-(?:snapjev|videoindex[\w-]*)", r"videoindex[\w-]*", r"snapjev",
            r"(?<=accountUuid\":\")[0-9a-f-]{36}", r"(?<=organizationUuid\":\")[0-9a-f-]{36}"]  # unrelated projects


def env_values(path):
    vals = []
    for line in open(path):
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            v = line.split("=", 1)[1].strip().strip("'\"")
            if len(v) >= 8:
                vals.append(v)
    return vals


def trufflehog_hits(bin_, folder):
    out = subprocess.run([bin_, "filesystem", folder, "--no-update", "--no-verification", "--json"], capture_output=True, text=True).stdout
    hits = set()
    for line in out.splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        for k in ("Raw", "RawV2"):
            if d.get(k):
                hits.add(d[k])
    return hits


def redact_folder(folder, secrets):
    n = 0
    for f in glob.glob(os.path.join(folder, "**", "*"), recursive=True):
        if not os.path.isfile(f):
            continue
        t = open(f, encoding="utf-8", errors="replace").read()
        o = t
        for s in sorted(secrets, key=len, reverse=True):
            t = t.replace(s, "[REDACTED]")
        for p in PATTERNS:
            t = re.sub(p, "[REDACTED]", t)
        if t != o:
            n += 1
            open(f, "w", encoding="utf-8").write(t)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trufflehog", required=True)
    ap.add_argument("--work", default="trajectories")
    ap.add_argument("--out", default="trajectories.tar.gz")
    args = ap.parse_args()
    shutil.rmtree(args.work, ignore_errors=True)
    os.makedirs(args.work)
    for p in glob.glob(os.path.join(SESS, "*")):
        if os.path.basename(p) == "memory":
            continue
        dst = os.path.join(args.work, os.path.basename(p))
        shutil.copytree(p, dst) if os.path.isdir(p) else shutil.copy(p, dst)
    secrets = set(env_values(".env")) | trufflehog_hits(args.trufflehog, args.work)
    print(f"redacting {len(secrets)} distinct strings (+ patterns) ...")
    print("files changed:", redact_folder(args.work, secrets))
    left = trufflehog_hits(args.trufflehog, args.work)
    raw = "".join(open(f, errors="replace").read() for f in glob.glob(f"{args.work}/**/*", recursive=True)
                  if os.path.isfile(f))
    leftover_env = [v for v in env_values(".env") if v in raw]
    if left or leftover_env:
        raise SystemExit(f"still found {len(left)} trufflehog hits and {len(leftover_env)} .env values; not packing")
    with tarfile.open(args.out, "w:gz") as tar:
        tar.add(args.work, arcname="trajectories")
    print(f"clean: packed {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
