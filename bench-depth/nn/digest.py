#!/usr/bin/env python3
"""The headline of a bench summary (`run.py summarize` output, as the bench-depth workflow saves it in summary.md): the line saying what was trained
and compared, then the pooled and per-board result rows. With --name/--run/--repo it also prints the command that copies this run's nets into the
repo (PowerShell), for when the net should be kept.  `digest.py summary.md [--name N --run ID --repo OWNER/REPO]`"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("summary")
ap.add_argument("--name", default="")
ap.add_argument("--run", default="")
ap.add_argument("--repo", default="")
a = ap.parse_args()

text = open(a.summary, encoding="utf-8").read().splitlines()
info = text[0] if text and text[0].startswith("exp ") else ""
title = next((l for l in text if l.startswith("# Equal-depth strength test")), "")
rows = []
for i, l in enumerate(text):
    if l.startswith("| | games"):
        rows = text[i:i + 2]
        for r in text[i + 2:]:
            if not r.startswith("|"):
                break
            rows.append(r)
        break
if info:
    print(f"**{info}**\n")
print(title.lstrip("# ").strip() + "\n")
print("\n".join(rows))
if a.name and a.run and a.repo:
    n = a.name
    print(f"\nTo keep this net (run {a.run}), in PowerShell from the repo root, then commit bench-depth/nn/weights/{n}:\n")
    print("```powershell")
    print(f'$d="bench-depth\\nn\\weights\\{n}"; $t="$env:TEMP\\nnw_{n}"; New-Item -ItemType Directory -Force $d | Out-Null; '
          f'gh run download {a.run} -R {a.repo} -p "weights-{n}-*" -D $t; Copy-Item "$t\\*\\nn_*" $d; Remove-Item $t -Recurse -Force')
    print("```")
