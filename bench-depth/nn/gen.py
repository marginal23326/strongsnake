#!/usr/bin/env python3
"""Runs `harness gen` workers (one per core) for a number of minutes and leaves one gzip file of positions per worker.

  python3 nn/gen.py --shard K [--workers 3] [--boards 11x11,16x9] [--depth 4] [--teacher 0] [--every 12] [--explore 2] [--leaf 0] [--leaf-dev 0] [--weak-depth 0 --weak-pct 50] [--close 0] [--minutes 20] --out data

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
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--teacher", type=int, default=0)
    p.add_argument("--every", type=int, default=12)
    p.add_argument("--explore", type=float, default=2.0, help="percent of moves played at random (among moves that do not die at once)")
    p.add_argument("--leaf", type=float, default=0.0, help="tree samples per sampled position (positions a few random turns away from it, labelled by the teacher; see datagen.rs)")
    p.add_argument("--leaf-dev", type=float, default=0.0, help="> 0: tree samples are reached by searched moves (at --depth) with one forced random move and this percent of other random moves, instead of random play")
    p.add_argument("--weak-depth", type=int, default=0, help="> 0: in --weak-pct percent of the games one snake (chosen at random) searches only to this depth, so the game is a mismatch (the records are as always; see datagen.rs)")
    p.add_argument("--weak-pct", type=float, default=50.0, help="with --weak-depth: percent of the games that have a weak snake")
    p.add_argument("--close", type=int, default=0, help=">= 4: the snakes start on random squares with an even head distance of 4 to this, instead of the standard start")
    p.add_argument("--teacher-eat", type=int, default=100, help="eat reward in the teacher's search, percent of the engine's (0 = labels without it; see datagen.rs)")
    p.add_argument("--minutes", type=int, default=20)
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
        cmd = [BIN, "gen", str(seed_base + k * SEED_STRIDE), str(a.max_games), w, h, str(a.max_turns), str(a.depth), str(a.teacher),
               str(a.every), str(a.explore), str(a.leaf), str(a.minutes * 60), raw, str(a.leaf_dev), str(a.weak_depth), str(a.weak_pct), str(a.close), str(a.teacher_eat)]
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
