#!/usr/bin/env python3
"""Gives every position under DIR the hand eval of the `base` build of the harness, in place. A net is a correction on the hand eval, so it has
to be trained on the eval it will run with; this way data made with an older one does not have to be made again.

    BASE=<variant> python3 prepare.py && cargo build --release --manifest-path harness/Cargo.toml      (BASE=none: the engine as it is)
    python3 nn/rescore.py DIR
"""
import argparse, glob, gzip, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

BIN = f"{os.path.dirname(os.path.abspath(__file__))}/../harness/target/release/harness"


def rescore(path):
    packed = path.endswith(".gz")
    with open(path, "rb") as f:
        raw = f.read()
    if packed:
        raw = gzip.decompress(raw)
    done = subprocess.run([BIN, "rescore"], input=raw, capture_output=True)
    if done.returncode or len(done.stdout) != len(raw):
        sys.exit(f"{path}: harness rescore failed: {done.stderr.decode()[-2000:]}")
    records, changed = map(int, done.stderr.split()[-2:])
    if changed:
        with open(path, "wb") as f:
            f.write(gzip.compress(done.stdout, 1) if packed else done.stdout)
    return records, changed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", metavar="DIR")
    a = ap.parse_args()
    paths = sorted(glob.glob(f"{a.data}/**/pos_*.bin*", recursive=True))
    if not paths:
        sys.exit(f"no pos_*.bin(.gz) files under {a.data}")
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        records, changed = map(sum, zip(*pool.map(rescore, paths)))
    print(f"hand eval of {records} positions computed again: it differs from the recorded one in {changed}")


if __name__ == "__main__":
    main()
