#!/usr/bin/env python3
"""Runs `harness gen` workers (one per core) for a number of minutes and leaves one gzip file of positions per worker.

  python3 nn/gen.py --shard K --run N --out DIR [--boards 11x11,16x9] [--depth 2] [--teacher 6] ...      (--help for the rest)

The record layout is described at the top of harness/src/datagen.rs. Seeds of worker k of run number R start at 5_000_000 + R * 6_000_000 +
k * 100_000, so no two workers, shards or runs share a game."""
import argparse, gzip, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = f"{HERE}/../harness/target/release/harness"
SEED_STRIDE = 100_000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--boards", default="11x11,16x9")
    p.add_argument("--depth", type=int, default=2, help="search depth of both snakes (their score is recorded too)")
    p.add_argument("--teacher", type=int, default=6, help="depth of the search that labels the sampled positions")
    p.add_argument("--every", type=int, default=12, help="a position is sampled every this many turns")
    p.add_argument("--explore", type=float, default=2.0, help="percent of moves played at random (among moves that do not die at once)")
    p.add_argument("--leaf", type=float, default=1.0, help="tree samples per sampled position (positions a few turns away from it, labelled by the teacher; see datagen.rs)")
    p.add_argument("--leaf-dev", type=float, default=15.0, help="> 0: tree samples are reached by searched moves with one forced random move and this percent of other random moves; 0 = by random play")
    p.add_argument("--close", type=int, default=0, help=">= 4: the snakes start on random squares with an even head distance of 4 to this")
    p.add_argument("--teacher-eat", type=int, default=100, help="eat reward in the teacher's search, percent of the engine's (0 = labels without it)")
    p.add_argument("--minutes", type=int, default=90)
    p.add_argument("--max-turns", type=int, default=1500)
    p.add_argument("--max-games", type=int, default=10_000_000)
    p.add_argument("--run", type=int, default=0, help="number of this data run (nn-data gives the workflow's run number): runs with different numbers play different games")
    p.add_argument("--out", default="data")
    a = p.parse_args()
    boards = [tuple(b.split("x")) for b in a.boards.split(",")]
    os.makedirs(a.out, exist_ok=True)
    # The engine is deterministic: the same seed gives the same game, so two runs with the same seeds only repeat each other. Every run number gets a
    # block of its own (60 workers at most per block; the seeds are 32 bits, so there are 700 blocks, then they start over).
    seed_base = 5_000_000 + (a.run % 700) * 60 * SEED_STRIDE
    if a.shard * a.workers + a.workers > 60:
        sys.exit("more than 60 workers would run into the next run's seeds")
    procs = []
    for i in range(a.workers):
        k = a.shard * a.workers + i
        w, h = boards[k % len(boards)]
        raw = f"{a.out}/pos_{w}x{h}_{k:03d}.bin"
        if os.path.exists(raw):
            os.remove(raw)
        cmd = [BIN, "gen", f"seed={seed_base + k * SEED_STRIDE}", f"games={a.max_games}", f"board={w}x{h}", f"turns={a.max_turns}", f"depth={a.depth}",
               f"teacher={a.teacher}", f"every={a.every}", f"explore={a.explore}", f"leaf={a.leaf}", f"leaf_dev={a.leaf_dev}", f"close={a.close}",
               f"teacher_eat={a.teacher_eat}", f"secs={a.minutes * 60}", f"out={raw}"]
        procs.append((subprocess.Popen(cmd), raw))
    bad = 0
    for proc, raw in procs:
        proc.wait()
        size = os.path.getsize(raw) if os.path.exists(raw) else 0
        if proc.returncode != 0 or size == 0:
            bad += 1
            print(f"{raw}: harness exited with {proc.returncode}, {size} bytes", file=sys.stderr)
            continue
        with open(raw, "rb") as src, gzip.open(raw + ".gz", "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
        os.remove(raw)
    if bad:
        sys.exit(f"{bad} of {len(procs)} workers produced no data")


if __name__ == "__main__":
    main()
