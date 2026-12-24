#!/usr/bin/env python3
"""Turns data names into nn-data run ids, and downloads their positions.

    resolve_data.py [--download DIR] [--repo OWNER/REPO] "mix lf15 49887355016"

Each word (separated by spaces or commas) is looked up in this order:
  1. a line `name = ...` in datasets.txt next to this file (its right side is resolved again, so names can refer to names);
  2. a run id (digits only), used as it is;
  3. an nn-data run whose title starts with `data <name> |` (what `nn-data -f name=<name>` gives it): the newest finished one.
Prints the run ids on stdout and where each name came from on stderr. With --download, each run's positions go to DIR/<id>/.
Needs the `gh` CLI for step 3 and for --download."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ALIASES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets.txt")


def read_aliases(path):
    out = {}
    for line in open(path).read().splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def data_runs(repo):
    cmd = ["gh", "run", "list", "-w", "nn-data.yml", "-L", "300", "--json", "databaseId,displayTitle,status,conclusion"]
    if repo:
        cmd += ["-R", repo]
    return json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)


def resolve(words, aliases, repo, runs_cache, trail=()):
    ids = []
    for w in words:
        if re.fullmatch(r"\d+", w):
            ids.append(w)
            print(f"  {w} = run {w}", file=sys.stderr)
        elif w in aliases:
            if w in trail:
                sys.exit(f"the name {w} refers to itself")
            print(f"  {w} = {aliases[w]}", file=sys.stderr)
            ids += resolve(re.split(r"[\s,]+", aliases[w]), aliases, repo, runs_cache, trail + (w,))
        else:
            if "runs" not in runs_cache:
                runs_cache["runs"] = data_runs(repo)
            hits = [r for r in runs_cache["runs"]
                    if r["displayTitle"].startswith(f"data {w} |") and r["status"] == "completed" and r["conclusion"] in ("success", "failure")]
            if not hits:
                sys.exit(f"no data called '{w}': not in the aliases file, not a run id, and no finished nn-data run is titled 'data {w} | ...'")
            r = hits[0]  # gh lists the newest first
            ids.append(str(r["databaseId"]))
            print(f"  {w} = run {r['databaseId']} ({r['displayTitle']})", file=sys.stderr)
    return ids


def download(ids, dest, repo):
    """The data-* artifacts of every run into dest/<id>/. A transient network error must not kill a long job (three tries), and a half
    finished download must not stay behind."""
    for run in ids:
        for attempt in range(3):
            tmp = tempfile.mkdtemp()
            cmd = ["gh", "run", "download", run, "-p", "data-*", "-D", tmp] + (["-R", repo] if repo else [])
            if subprocess.run(cmd).returncode == 0:
                target = os.path.join(dest, run)
                shutil.rmtree(target, ignore_errors=True)
                os.makedirs(dest, exist_ok=True)
                shutil.move(tmp, target)
                break
            shutil.rmtree(tmp, ignore_errors=True)
            if attempt == 2:
                sys.exit(f"could not download the data of run {run} (artifacts expire; GitHub keeps them 90 days by default)")
            time.sleep(30)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    ap.add_argument("--download", default="", metavar="DIR")
    ap.add_argument("words", nargs="+")
    a = ap.parse_args()
    words = [w for x in a.words for w in re.split(r"[\s,]+", x) if w]
    ids = list(dict.fromkeys(resolve(words, read_aliases(ALIASES), a.repo, {})))   # the same run twice would count its positions twice
    if not ids:
        sys.exit("no data given")
    if a.download:
        download(ids, a.download, a.repo)
    print(" ".join(ids))


if __name__ == "__main__":
    main()
