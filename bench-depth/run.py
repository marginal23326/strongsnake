#!/usr/bin/env python3
"""Equal-depth strength test of two engine builds (prepare.py makes them; harness/ plays them).

  python3 run.py play --shard K --out DIR [--depth 5] [--depth-cand 4~5] [--boards 11x11,9x9] [--minutes 60] [--max-turns 1500]
                      [--threads-cand 1] [--threads-base 1]
  python3 run.py summarize DIR [--cand NAME --base NAME --max-turns N]      markdown tables from every result file under DIR

`play` runs several harness processes, each on its own seeds and board, until the time is up. Every seed is played twice with the sides
swapped, so a result is a whole pair. A is `cand`, B is `base`."""
import argparse, glob, json, math, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = f"{HERE}/harness/target/release/harness"
SEED_STRIDE = 100_000      # worker k plays seeds 1000 + k*SEED_STRIDE ..., so no two workers (or shards) share a seed


def physical_cores(fallback):
    """Distinct cores, not hyperthreads (Linux)."""
    try:
        cores, chip = set(), "0"
        for line in open("/proc/cpuinfo"):
            key, _, value = line.partition(":")
            if key.strip() == "physical id":
                chip = value.strip()
            elif key.strip() == "core id":
                cores.add((chip, value.strip()))
        return len(cores) or fallback
    except OSError:
        return fallback


def play(a):
    # A game thinks for one side at a time, so a worker never runs more threads than the larger side has. One thread a side: 3 workers.
    # More: only as many workers as have physical cores to themselves, so the threads do not wait for each other and ms/move means something.
    cores = physical_cores(os.cpu_count())
    threads = max(a.threads_cand, a.threads_base)
    workers = a.workers or (3 if threads == 1 else max(1, cores // threads))
    setup = f"SETUP threads={a.threads_cand},{a.threads_base} cpus={os.cpu_count()} cores={cores} workers={workers}"
    print(setup)
    boards = a.boards.split(",")
    os.makedirs(a.out, exist_ok=True)
    procs = []
    for i in range(workers):
        k = a.shard * workers + i
        path = f"{a.out}/w{k:03d}.txt"
        out = open(path, "w")
        out.write(setup + "\n")
        out.flush()
        cmd = [BIN, "match", f"seed={1000 + k * SEED_STRIDE}", f"pairs={a.max_pairs}", f"board={boards[k % len(boards)]}", f"turns={a.max_turns}",
               f"a=cand:{a.depth_cand or a.depth}@{a.threads_cand}", f"b=base:{a.depth}@{a.threads_base}", f"secs={a.minutes * 60}"]
        procs.append((subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT), out, path))
    bad = 0
    for p, out, path in procs:
        p.wait()
        out.close()
        lines = open(path, errors="replace").read().splitlines()
        pairs = sum(1 for l in lines if l.startswith("PAIR"))
        if p.returncode != 0 or pairs == 0:
            # A crashed worker must not leave a green job and an empty result.
            bad += 1
            print(f"{path}: harness exited with {p.returncode} after {pairs} pairs; last lines:\n" + "\n".join(lines[-20:]), file=sys.stderr)
    if bad:
        sys.exit(f"{bad} of {len(procs)} workers produced no result (see above)")


def elo(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return -400 * math.log10(1 / p - 1)


class Tally:
    """Results and thinking statistics of the PAIR lines of one board (or all)."""

    def __init__(self):
        self.pair_scores = []
        self.stats = [[0, 0.0, 0], [0, 0.0, 0]]      # moves, secs, depth sum for A and B
        self.games = self.turns = self.capped = 0
        self.capped_score = 0.0
        self.lengths = [0, 0]
        self.ends = {}

    def add(self, line, max_turns):
        head, ra, rb, ends = line.split("|")
        f = head.split()
        results, turns = (float(f[4]), float(f[5])), (int(f[6]), int(f[7]))
        self.pair_scores.append(sum(results) / 2)
        for side, part in enumerate((ra, rb)):
            moves, secs, depth_sum, _ = part.split()
            s = self.stats[side]
            s[0] += int(moves); s[1] += float(secs); s[2] += int(depth_sum)
        for res, n, end in zip(results, turns, ends.split()):
            death, len_a, len_b = end.split(":")
            self.games += 1
            self.turns += n
            if n >= max_turns:
                self.capped += 1
                self.capped_score += res
            self.lengths[0] += int(len_a); self.lengths[1] += int(len_b)
            key = ("A " + death[0] if death[1] == "-" != death[0] else "B " + death[1] if death[0] == "-" != death[1]
                   else "both died" if "-" not in death else "cap")
            self.ends[key] = self.ends.get(key, 0) + 1

    def elo_row(self, name):
        n = len(self.pair_scores)
        if n < 2:
            return f"| {name} | {2*n} | - | - | - | - |"
        m = sum(self.pair_scores) / n
        ci = 1.96 * math.sqrt(sum((x - m) ** 2 for x in self.pair_scores) / (n - 1) / n)
        lo, hi = m - ci, m + ci
        verdict = "A better" if lo > 0.5 else "B better" if hi < 0.5 else "no difference shown"
        ms = " / ".join(f"{1000 * s[1] / s[0]:.1f}" for s in self.stats)
        depth = " / ".join(f"{s[2] / s[0]:.2f}" for s in self.stats)
        return f"| {name} | {2*n} | {elo(m):+.1f} ({elo(lo):+.1f}…{elo(hi):+.1f}) | {ms} | {depth} | {verdict} |"


DEATHS = [f"{who} {c}" for who in "AB" for c in "WSBH"] + ["both died"]
CAUSES = {"W": "wall", "S": "starved", "B": "body", "H": "head-on"}


def short(n):
    return f"{n / 1e6:.1f}M" if n >= 1e5 else f"{n:,}"


def data_cells(d):
    """The table cells of one net: positions used, tree samples, games, epochs / steps, peak memory."""
    if not d:
        return ["not recorded", "", "", "", ""]
    used = short(d["positions"])
    if d["read"] > d["positions"]:
        used += f" (of {short(d['read'])} read)"
    # a json filled in by hand from a training log may lack some
    return [used, short(d["tree_samples"]) if "tree_samples" in d else "", short(d["games"]) if "games" in d else "",
            f"{d['epochs']} / {d['steps']:,}" if "steps" in d else "", f"{d['peak_mb'] / 1000:.1f} GB" if d.get("peak_mb") else ""]


def print_data(sides, boards):
    """How much data the nets of both sides were trained on, from the nn_<board>.json that train.py writes next to each net."""
    rows, runs = [], []
    for side, variant in sides:
        for tag in (part[3:] for part in variant.split("+") if part.startswith("nn@")):
            for board in sorted(boards):
                path = f"{HERE}/nn/weights/{tag}/nn_{board}.json"
                if not os.path.exists(path):
                    rows.append([f"{side}: {tag}", board, "no net for this board, hand eval alone", "", "", "", ""])
                    continue
                with open(path) as f:
                    d = json.load(f).get("data")
                rows.append([f"{side}: {tag}", board] + data_cells(d))
                if d and "runs" in d:
                    runs.append(f"- {tag} {board}: " + ", ".join(f"{run} {short(n)}" for run, n in d["runs"].items()))
    if not rows:
        return
    print("\n#### What the nets were trained on\n")
    print("| net | board | positions used | of them tree samples | games | epochs / steps | peak memory |\n|---|---|---|---:|---:|---:|---:|")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    if runs:
        print("\nPositions used from each data run (nn-data run id):\n\n" + "\n".join(runs))


def summarize(a):
    boards, pooled, setups = {}, Tally(), set()
    files = sorted(glob.glob(f"{a.dir}/**/w*.txt", recursive=True))
    for fn in files:
        for line in open(fn):
            if line.startswith("SETUP"):
                setups.add(tuple(line.split()[1:]))
            elif line.startswith("PAIR"):
                board = "x".join(line.split("|")[0].split()[2:4])
                boards.setdefault(board, Tally()).add(line, a.max_turns)
                pooled.add(line, a.max_turns)
    if not pooled.pair_scores:
        sys.exit(f"no PAIR lines under {a.dir}")
    setups = [dict(f.split("=") for f in s) for s in sorted(setups)]
    threads = [int(t) for t in setups[0]["threads"].split(",")]
    names = [a.cand, a.base]
    if threads != [1, 1]:
        names = [f"{name} ({t} thread{'s' * (t > 1)})" for name, t in zip(names, threads)]
    print(f"# Equal-depth strength test: A = {names[0]}, B = {names[1]}\n")
    hosts = sorted({f"{s['workers']} game(s) at a time on {s['cpus']} CPUs ({s['cores']} physical cores)" for s in setups})
    print("Runners: " + "; ".join(hosts) + ".\n")
    print(f"{len(files)} worker files, {len(pooled.pair_scores)} seed pairs (each seed is two games with the sides swapped; "
          "the 95% interval is over pairs).\n")
    print("| | games | Elo A−B (95%) | ms/move A / B | depth A / B | verdict |\n|---|---:|---|---:|---:|---|")
    print(pooled.elo_row("**all boards**"))
    for board in sorted(boards):
        print(boards[board].elo_row(board))
    print_data((("A", a.cand), ("B", a.base)), boards)
    odd = sum(1 for x in pooled.pair_scores if x != 0.5)
    check = " (must be 0 for two identical builds)" if threads == [1, 1] else ""      # searches with threads are not deterministic
    print(f"\nPairs not split 1-1: {odd} of {len(pooled.pair_scores)}{check}.\n")
    print("#### How the games ended (share of games; a column is who lost and how)\n")
    print("| board | games | mean turns | final length A / B | " + " | ".join(f"{k[0]} {CAUSES[k[2]]}" if k != "both died" else k for k in DEATHS) + " |")
    print("|---|---:|---:|---:|" + "---:|" * len(DEATHS))
    for board, t in sorted(boards.items()):
        cells = " | ".join(f"{100 * t.ends.get(k, 0) / t.games:.1f}%" for k in DEATHS)
        print(f"| {board} | {t.games} | {t.turns / t.games:.0f} | {t.lengths[0] / t.games:.1f} / {t.lengths[1] / t.games:.1f} | {cells} |")
    for board, t in sorted(boards.items()):
        if t.capped:
            print(f"\n{board}: {100 * t.capped / t.games:.1f}% of games hit the turn cap (A scored {100 * t.capped_score / t.capped:.1f}% in them).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--workers", type=int, default=0, help="games at a time; 0 = chosen from the thread counts and the machine")
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--depth-cand", default="", help="depth of side A when it should differ: 7, or 7~8 for a time-matched mix")
    p.add_argument("--threads-cand", type=int, default=1)
    p.add_argument("--threads-base", type=int, default=1)
    p.add_argument("--boards", default="11x11,9x9")
    p.add_argument("--minutes", type=int, default=60, help="stop starting new pairs after this long")
    p.add_argument("--max-pairs", type=int, default=50000)
    p.add_argument("--max-turns", type=int, default=1500)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=play)
    s = sub.add_parser("summarize")
    s.add_argument("dir")
    s.add_argument("--cand", default="cand")
    s.add_argument("--base", default="base")
    s.add_argument("--max-turns", type=int, default=1500)
    s.set_defaults(fn=summarize)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
