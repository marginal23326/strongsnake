#!/usr/bin/env python3
"""Turn a list of data names into nn-data run ids: `resolve_data.py [--repo OWNER/REPO] [--aliases FILE] "mix lf15 49887355016"`.

Each word (separated by spaces or commas) is looked up in this order:
  1. a line `name = ...` in the aliases file (its right side is resolved again, so names can refer to names);
  2. a run id (digits only), used as it is;
  3. an nn-data run whose title starts with `data <name> |` (that is what `nn-data -f name=<name>` gives it): the newest finished one.
Prints the run ids, space separated, on stdout, and says where each name came from on stderr. Needs the `gh` CLI for step 3.
"""
import argparse
import json
import re
import subprocess
import sys


def read_aliases(path):
    out = {}
    if not path:
        return out
    try:
        lines = open(path).read().splitlines()
    except FileNotFoundError:
        return out
    for line in lines:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="")
    ap.add_argument("--aliases", default="")
    ap.add_argument("words", nargs="+")
    a = ap.parse_args()
    words = [w for x in a.words for w in re.split(r"[\s,]+", x) if w]
    ids = resolve(words, read_aliases(a.aliases), a.repo, {})
    seen = []
    for i in ids:  # the same run twice would count its positions twice
        if i not in seen:
            seen.append(i)
    if not seen:
        sys.exit("no data given")
    print(" ".join(seen))


if __name__ == "__main__":
    main()
