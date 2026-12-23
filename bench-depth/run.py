#!/usr/bin/env python3
"""Equal-depth strength test: two variants of the engine (prepare.sh builds them), both at the same fixed depth.

  python3 run.py play --shard K [--workers 0] [--depth 8] [--boards 11x11,16x9] [--minutes 240]
                      [--threads-cand 1] [--threads-base 1]
  python3 run.py summarize DIR [--cand NAME --base NAME]
  python3 run.py analyze DIR [--max-turns N]

`play` runs several worker processes (by default as many as the threads leave room for), each on its own seeds and board, until the time is up. Every seed is played twice
with the sides swapped, so a result is a whole pair. `summarize` reads every PAIR line in DIR and prints markdown tables."""
import argparse, glob, math, os, subprocess, sys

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
    # A game thinks for one side at a time, so a worker never runs more threads than the larger side has. One thread a side: 3
    # workers, as always. More: only as many workers as have physical cores to themselves, so the threads do not wait for each
    # other and ms/move means something (an equal-depth run is read for it, to pick the range of --depth-cand).
    cores = physical_cores(os.cpu_count())
    threads = max(a.threads_cand, a.threads_base)
    workers = a.workers or (3 if threads == 1 else max(1, cores // threads))
    setup = f"SETUP threads={a.threads_cand},{a.threads_base} cpus={os.cpu_count()} cores={cores} workers={workers}"
    print(setup)
    boards = [tuple(b.split("x")) for b in a.boards.split(",")]   # trailing f / p: older fixed starts (see harness)
    os.makedirs(a.out, exist_ok=True)
    procs = []
    for i in range(workers):
        k = a.shard * workers + i
        w, h = boards[k % len(boards)]
        path = f"{a.out}/w{k:03d}.txt"
        out = open(path, "w")
        out.write(setup + "\n")
        out.flush()
        cmd = [BIN, "match", str(1000 + k * SEED_STRIDE), str(a.max_pairs), w, h, str(a.max_turns),
               "cand", f"{a.depth_cand or a.depth}@{a.threads_cand}", "base", f"{a.depth}@{a.threads_base}", str(a.minutes * 60)]
        procs.append((subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT), out, path))
    bad = 0
    for p, out, path in procs:
        p.wait()
        out.close()
        lines = open(path, errors="replace").read().splitlines()
        pairs = sum(1 for l in lines if l.startswith("PAIR"))
        if p.returncode != 0 or pairs == 0:
            # A crashed worker used to leave a green job and an empty result; say what happened instead.
            bad += 1
            print(f"{path}: harness exited with {p.returncode} after {pairs} pairs; last lines:\n" + "\n".join(lines[-20:]), file=sys.stderr)
    if bad:
        sys.exit(f"{bad} of {len(procs)} workers produced no result (see above)")


def elo(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return -400 * math.log10(1 / p - 1)


class Tally:
    def __init__(self):
        self.pair_scores = []
        self.w = self.l = self.d = 0
        self.stats = [[0, 0.0, 0, 0.0], [0, 0.0, 0, 0.0]]   # moves, secs, depth sum, max secs  for A and B

    def add(self, line):
        left, ra, rb = line.split("|")[:3]
        f = left.split()
        r1, r2 = float(f[4]), float(f[5])
        self.pair_scores.append((r1 + r2) / 2)
        for r in (r1, r2):
            if r == 1.0: self.w += 1
            elif r == 0.0: self.l += 1
            else: self.d += 1
        for side, part in ((0, ra), (1, rb)):
            n, secs, dsum, mx = part.split()
            s = self.stats[side]
            s[0] += int(n); s[1] += float(secs); s[2] += int(dsum); s[3] = max(s[3], float(mx))

    def row(self, name):
        n = len(self.pair_scores)
        if n < 2:
            return f"| {name} | {2*n} | - | - | - | - |"
        m = sum(self.pair_scores) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in self.pair_scores) / (n - 1))
        ci = 1.96 * sd / math.sqrt(n)
        lo, hi = m - ci, m + ci
        verdict = "A better" if lo > 0.5 else "B better" if hi < 0.5 else "no difference shown"
        a, b = self.stats
        ms = lambda s: 1000 * s[1] / s[0]
        dp = lambda s: s[2] / s[0]
        return (f"| {name} | {2*n} | {elo(m):+.1f} ({elo(lo):+.1f}…{elo(hi):+.1f}) | {ms(a):.1f} / {ms(b):.1f} | "
                f"{dp(a):.2f} / {dp(b):.2f} | {verdict} |")


def summarize(a):
    per_board, pooled = {}, Tally()
    files = sorted(glob.glob(f"{a.dir}/**/w*.txt", recursive=True))
    setups = set()
    for fn in files:
        for line in open(fn):
            if line.startswith("SETUP"):
                setups.add(tuple(line.split()[1:]))
            if not line.startswith("PAIR"):
                continue
            board = "x".join(line.split("|")[0].split()[2:4])
            per_board.setdefault(board, Tally()).add(line)
            pooled.add(line)
    # Result files without a SETUP line are from before there was one: one thread a side.
    setups = [dict(f.split("=") for f in s) for s in sorted(setups)] or [{"threads": "1,1"}]
    ta, tb = (int(t) for t in setups[0]["threads"].split(","))
    plural = lambda n: f"{n} thread" + ("s" if n > 1 else "")
    names = (a.cand, a.base) if (ta, tb) == (1, 1) else (f"{a.cand} ({plural(ta)})", f"{a.base} ({plural(tb)})")
    print(f"# Equal-depth strength test: A = {names[0]}, B = {names[1]}\n")
    if "cpus" in setups[0]:
        hosts = sorted({f"{s['workers']} game(s) at a time on {s['cpus']} CPUs ({s['cores']} physical cores)" for s in setups})
        print("Runners: " + "; ".join(hosts) + ".\n")
    print(f"{len(files)} worker files, {len(pooled.pair_scores)} seed pairs (each seed is two games with the sides swapped; "
          "the 95% interval is over pairs).\n")
    head = ("| | games | Elo A−B (95%) | ms/move A / B | depth A / B | verdict |\n"
            "|---|---:|---|---:|---:|---|")
    print(head)
    print(pooled.row("**all boards**"))
    for board in sorted(per_board):
        print(per_board[board].row(board))
    odd = sum(1 for x in pooled.pair_scores if x != 0.5)
    check = " (must be 0 for `none` against `none`)" if (ta, tb) == (1, 1) else ""  # threads are not deterministic
    print(f"\nPairs not split 1-1: {odd} of {len(pooled.pair_scores)}{check}.")


def analyze_endings(a):
    """How the games ended, per board, from A's side: mean length of the game, the final lengths, and who died of what."""
    rows = {}
    for fn in sorted(glob.glob(f"{a.dir}/**/w*.txt", recursive=True)):
        for line in open(fn):
            if not line.startswith("PAIR"):
                continue
            parts = line.split("|")
            f = parts[0].split()
            board = f"{f[2]}x{f[3]}"
            r = rows.setdefault(board, {"n": 0, "slot": [[0.0, 0], [0.0, 0]], "cap": [[0.0, 0], [0.0, 0]], "turns": 0,
                                        "end": {}, "len": [0, 0, 0]})
            ends = parts[3].split() if len(parts) > 3 else [None, None]
            for slot, (res, turns) in enumerate(((float(f[4]), int(f[6])), (float(f[5]), int(f[7])))):
                capped = turns >= a.max_turns
                r["slot"][slot][0] += res; r["slot"][slot][1] += 1
                r["cap"][capped][0] += res; r["cap"][capped][1] += 1
                r["turns"] += turns; r["n"] += 1
                if ends[slot]:
                    codes, la, lb = ends[slot].split(":")[:3]
                    key = "A died: " + codes[0] if codes[0] != "-" and codes[1] == "-" else \
                          "B died: " + codes[1] if codes[1] != "-" and codes[0] == "-" else \
                          "both died" if codes != "--" else "neither (cap)"
                    r["end"][key] = r["end"].get(key, 0) + 1
                    r["len"][0] += int(la); r["len"][1] += int(lb); r["len"][2] += 1
    names = {"W": "wall", "S": "starved", "B": "body", "H": "head-on"}
    keys = [f"{who} died: {c}" for who in "AB" for c in "WSBH"] + ["both died"]
    label = lambda k: f"{k[0]} {names[k[-1]]}" if ": " in k else k
    print("#### How the games ended (share of games; a column is who lost and how)\n")
    print("| board | games | mean turns | final length A / B | " + " | ".join(label(k) for k in keys) + " |")
    print("|---|---:|---:|---:|" + "---:|" * len(keys))
    for board, r in sorted(rows.items()):
        n = r["n"]
        tot = sum(r["end"].values())
        ln = f"{r['len'][0]/r['len'][2]:.1f} / {r['len'][1]/r['len'][2]:.1f}" if r["len"][2] else "-"
        cells = [f"{100*r['end'].get(k, 0)/tot:.1f}%" if tot else "-" for k in keys]
        print(f"| {board} | {n} | {r['turns']/n:.0f} | {ln} | " + " | ".join(cells) + " |")
    for board, r in sorted(rows.items()):
        if r["cap"][1][1]:
            print(f"\n{board}: {100*r['cap'][1][1]/r['n']:.1f}% of games hit the turn cap (A scored {100*r['cap'][1][0]/r['cap'][1][1]:.1f}% in them).")
    if a.full:
        pct = lambda x: f"{100*x[0]/x[1]:.1f}% (n={x[1]})" if x[1] else "-"
        print("\n#### By start corner\n")
        print("| board | A score as snake 0 (bottom-left start) | A score as snake 1 (top-right start) |")
        print("|---|---:|---:|")
        for board, r in sorted(rows.items()):
            print(f"| {board} | {pct(r['slot'][0])} | {pct(r['slot'][1])} |")


def decided(a):
    """Proven wins and losses. A side's search reports a proven win or loss when it sees a forced result inside its depth.
    A proven win is a proof against every reply, so the game has to be won afterwards (anything else points at a wrong
    proof: a stale table entry, a reduced search, a depth horizon). After a proven loss the side can only hope the
    opponent errs, so how often it still wins measures how well it plays lost positions."""
    rows = {}
    for fn in sorted(glob.glob(f"{a.dir}/**/w*.txt", recursive=True)):
        for line in open(fn):
            if not line.startswith("PAIR"):
                continue
            parts = line.split("|")
            f = parts[0].split()
            board = f"{f[2]}x{f[3]}"
            r = rows.setdefault(board, {})
            ends = parts[3].split() if len(parts) > 3 else []
            for slot, (res_a, turns) in enumerate(((float(f[4]), int(f[6])), (float(f[5]), int(f[7])))):
                e = ends[slot].split(":") if len(ends) > slot else []
                if len(e) < 10:
                    continue
                first, ft = e[3], (int(e[4]), int(e[5]))
                moves = (int(e[6]), int(e[7]), int(e[8]), int(e[9]))     # A wins, A losses, B wins, B losses
                for side, res in ((0, res_a), (1, 1 - res_a)):
                    c = r.setdefault(side, {"games": 0, "turns": 0, "win_moves": 0, "loss_moves": 0,
                                            "W": [0, 0, 0, 0], "L": [0, 0, 0, 0], "-": [0, 0, 0, 0],
                                            "cf": {"n": 0, "real_won": 0, "nf_won": 0, "nf_drew": 0, "kept": 0, "broke": 0,
                                                   "gap_ok": [0, 0], "gap_bad": [0, 0]}})
                    if first[side] == "W" and len(e) >= 13:
                        cf = c["cf"]
                        cf["n"] += 1
                        cf["real_won"] += res == 1
                        cf["nf_won"] += e[10][side] == "W"
                        cf["nf_drew"] += e[10][side] == "D"
                        # the interesting cases: lost in the real game but won without spawns, and the reverse
                        cf["kept"] += res < 1 and e[10][side] == "W"
                        cf["broke"] += res == 1 and e[10][side] != "W"
                        g = cf["gap_ok" if res == 1 else "gap_bad"]
                        g[0] += int(e[11 + side]); g[1] += 1
                    c["games"] += 1; c["turns"] += turns
                    c["win_moves"] += moves[2 * side]; c["loss_moves"] += moves[2 * side + 1]
                    k = c[first[side]]
                    k[0] += 1; k[1] += res == 1; k[2] += res == 0.5
                    if first[side] != "-":
                        k[3] += turns - ft[side]
    pct = lambda n, d: f"{100 * n / d:.1f}%" if d else "-"
    print("#### Proven results (what a side's own search reported, and how the game then went)\n")
    print("| board | side | first proof was a win: games | ... then won | ... drew | first proof was a loss: games | ... then won | ... drew | never proved: games | ... won | moves reported as proven win | moves reported as proven loss | turns left after first win proof | turns left after first loss proof |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for board in sorted(rows):
        for side, name in ((0, "A"), (1, "B")):
            c = rows[board].get(side)
            if not c:
                continue
            w, l, n = c["W"], c["L"], c["-"]
            left = lambda k: f"{k[3] / k[0]:.0f}" if k[0] else "-"
            print(f"| {board} | {name} | {w[0]} | {pct(w[1], w[0])} | {pct(w[2], w[0])} | {l[0]} | {pct(l[1], l[0])} | {pct(l[2], l[0])} | "
                  f"{n[0]} | {pct(n[1], n[0])} | {pct(c['win_moves'], c['turns'])} | {pct(c['loss_moves'], c['turns'])} | {left(w)} | {left(l)} |")


    print("\n#### Proven wins: the real game against the same position replayed with no new food (the search cannot see spawns)\n")
    print("| board | side | proven-win games | won in the real game | won in the no-spawn replay | drawn in the replay | not won for real but won in the replay | won for real but not in the replay | mean distance below the top score, proof held / proof failed |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for board in sorted(rows):
        for side, name in ((0, "A"), (1, "B")):
            c = rows[board].get(side)
            if not c or not c["cf"]["n"]:
                continue
            k = c["cf"]
            mean = lambda g: f"{g[0] / g[1]:.0f}" if g[1] else "-"
            print(f"| {board} | {name} | {k['n']} | {pct(k['real_won'], k['n'])} | {pct(k['nf_won'], k['n'])} | {pct(k['nf_drew'], k['n'])} | "
                  f"{pct(k['kept'], k['n'])} | {pct(k['broke'], k['n'])} | {mean(k['gap_ok'])} / {mean(k['gap_bad'])} |")


def analyze_positions(a):
    """The position some turns before each lost game ended (harness trace.rs; `LOSS` lines). Per board and look-back: were the two
    snakes already in separate rooms, how close were the heads, and, when the loser sat in a sealed room with no way to chase its
    own tail and a room at least the winner's, how much of that room it used up before it died ((turns survived) / (free cells it
    could reach); about 100% means no room wasted)."""
    AHEAD = [24, 16, 10, 5]
    shown = AHEAD if a.full else [24, 10]
    rows = {}
    for fn in sorted(glob.glob(f"{a.dir}/**/w*.txt", recursive=True)):
        for line in open(fn, errors="replace"):
            if not line.startswith("LOSS"):
                continue
            f = line.split()
            board, fields = f[3], f[7:7 + len(AHEAD)]
            for k, fld in zip(AHEAD, fields):
                if fld == "-":
                    continue
                sep, shared, al, aw, tail, hd, free, ll, lw = (int(x) for x in fld.split(":"))
                rows.setdefault((board, k), []).append((sep, shared, al, aw, tail, hd, free, ll - lw))
    if not rows:
        return
    print("\n#### The position before each lost game ended (rooms = the free cells a head can walk to)\n")
    extra = " mean free cells | mean loser length minus winner length |" if a.full else ""
    print("| board | turns before the end | games | sealed, loser's room smaller | sealed, loser's room equal or bigger | one room | heads within 4 | loser's tail reachable | "
          "room used by a sealed loser with an equal or bigger room, no tail (median) |" + extra)
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|" + ("---:|---:|" if a.full else ""))
    for (board, k), R in sorted(rows.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
        if k not in shown:
            continue
        n = len(R)
        pc = lambda c: f"{100 * sum(1 for r in R if c(r)) / n:.0f}%"
        used = sorted((k - 1) / r[2] for r in R if r[0] and not r[4] and r[2] >= r[3] and r[2] > 0)
        used = f"{100 * used[len(used) // 2]:.0f}% (n={len(used)})" if used else "-"
        tail = f" {sum(r[6] for r in R) / n:.0f} | {sum(r[7] for r in R) / n:+.1f} |" if a.full else ""
        print(f"| {board} | {k} | {n} | {pc(lambda r: r[0] and r[2] < r[3])} | {pc(lambda r: r[0] and r[2] >= r[3])} | "
              f"{pc(lambda r: not r[0])} | {pc(lambda r: r[5] <= 4)} | {pc(lambda r: r[4])} | {used} |" + tail)


def analyze(a):
    analyze_endings(a)
    analyze_positions(a)
    if a.full:
        print()
        decided(a)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--workers", type=int, default=0, help="games at a time; 0 = chosen from the thread counts and the machine")
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--depth-cand", default=None, help="depth of side A when it should differ: 7, or 7~8 for a time-matched mix of 7 and 8 (a random share of the moves at 8, set from the measured average times)")
    p.add_argument("--threads-cand", type=int, default=1, help="search threads of side A")
    p.add_argument("--threads-base", type=int, default=1, help="search threads of side B")
    p.add_argument("--boards", default="11x11,16x9")
    p.add_argument("--minutes", type=int, default=240, help="stop starting new pairs after this long")
    p.add_argument("--max-pairs", type=int, default=50000)
    p.add_argument("--max-turns", type=int, default=500)
    p.add_argument("--out", default=f"{HERE}/results")
    s = sub.add_parser("summarize")
    s.add_argument("dir")
    s.add_argument("--cand", default="cand")
    s.add_argument("--base", default="base")
    n = sub.add_parser("analyze")
    n.add_argument("dir")
    n.add_argument("--max-turns", type=int, default=500)
    n.add_argument("--full", action="store_true", help="also the start-corner split, the proof tables and every look-back of the loss positions")
    a = ap.parse_args()
    {"play": play, "summarize": summarize, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
