#!/usr/bin/env python3
"""Tunes eval weights on game results (SPSA): every step plays theta+delta against theta-delta and moves theta towards the winner.

  python3 spsa.py run --out state.json [--depth 4] [--minutes 90] [--workers 3] [--boards 11x11,16x9]
                      [--start name=v,...] [--only name,...] [--rate 0.3]
  python3 spsa.py merge DIR_OR_FILES...      average the states of independent runs and print the result
  python3 spsa.py ab "name=v,..." ["name=v,..."] [--depth 4] [--minutes 10]     quick A vs B match, Elo with 95% interval

The tuner binary is bench-depth/tune (cargo build --release). `run` resumes from --out if it exists. A single run is noisy: the
result worth using is the merge of many (the spsa workflow runs one per runner), started again from itself if it is still moving."""
import argparse, glob, json, math, os, random, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
TUNE = os.environ.get("TUNE", f"{HERE}/tune/target/release/tune")
PAIRS = 8          # seed pairs per step (16 games)
AVERAGE = 500      # the reported value is a running average over about this many steps
# The parameters that exist only with patches/eval.patch applied, which the variant therefore has to start with.
SHAPE = ("lead_late", "lead_two", "center_late", "no_tail_early", "no_tail_late", "hungry", "sealed")


def params():
    out = subprocess.check_output([TUNE, "info"], text=True).split("\n")
    return {f[0]: (float(f[1]), float(f[2])) for f in (l.split() for l in out if l)}


def parse(text):
    return {k.strip(): float(v) for k, v in (p.split("=") for p in text.split(",") if p.strip())}


def spec(values):
    return ",".join(f"{k}={v:.4f}" for k, v in values.items())


class Worker:
    def __init__(self):
        self.p = subprocess.Popen([TUNE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def match(self, depth, boards, a, b):
        self.p.stdin.write(f"{depth} {random.SystemRandom().getrandbits(31)} {PAIRS} {boards} | {spec(a)} | {spec(b)}\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            sys.exit("the tuner binary died")
        return tuple(map(int, line.split()))

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def parallel(n, body):
    threads = [threading.Thread(target=body) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def report(table, values):
    print(f"| parameter | default | tuned | moved (steps) |\n|---|---|---|---|")
    for name, (default, step) in table.items():
        print(f"| {name} | {default:g} | {values[name]:.4g} | {(values[name] - default) / step:+.2f} |")
    fmt = lambda n, v: f"{v:.4f}" if n in ("intensity", "threshold", "exponent") else f"{round(v)}"
    changed = [f"set_{n}_{fmt(n, values[n])}" for n, (d, s) in table.items() if abs(values[n] - d) > 0.05 * s]
    if any(f"set_{n}_" in c for n in SHAPE for c in changed):
        changed.insert(0, "eval")
    print(f"\nbench-depth variant: `{'+'.join(changed) or 'none'}`")
    print(f"start of a next round: `{','.join(f'{n}={fmt(n, values[n])}' for n in table)}`")


def run(a):
    table = params()
    theta = {n: d for n, (d, _) in table.items()}
    theta.update(parse(a.start))
    avg, steps = dict(theta), 0
    if os.path.exists(a.out):
        saved = json.load(open(a.out))
        theta.update(saved["theta"]); avg.update(saved["avg"]); steps = saved["steps"]
    tuned = [n for n in table if not a.only or n in a.only.split(",")]
    lock = threading.Lock()
    deadline = time.time() + 60 * a.minutes

    def save():
        with open(a.out + ".tmp", "w") as f:
            json.dump({"steps": steps, "depth": a.depth, "theta": theta, "avg": avg}, f)
        os.replace(a.out + ".tmp", a.out)

    def loop():
        nonlocal steps
        worker = Worker()
        while time.time() < deadline:
            with lock:
                base, k = dict(theta), steps
            decay = (1 + k / 2000) ** -0.3
            delta = {n: random.choice((-1, 1)) for n in tuned}
            plus, minus = dict(base), dict(base)
            for n in tuned:
                plus[n] += decay * table[n][1] * delta[n]
                minus[n] -= decay * table[n][1] * delta[n]
            w, d, l = worker.match(a.depth, a.boards, plus, minus)
            score = (w - l) / (w + d + l)
            with lock:
                for n in tuned:
                    theta[n] += a.rate * decay * decay * table[n][1] * score * delta[n]
                steps += 1
                weight = max(1 / (steps + 1), 1 / AVERAGE)
                for n in tuned:
                    avg[n] += weight * (theta[n] - avg[n])
                if steps % 20 == 0:
                    save()
        worker.close()

    parallel(a.workers, loop)
    save()
    print(f"{steps} steps, {steps * PAIRS * 2} games at depth {a.depth}\n")
    report(table, avg)


def merge(a):
    files = []
    for path in a.paths:
        files += sorted(glob.glob(f"{path}/**/*.json", recursive=True)) if os.path.isdir(path) else [path]
    states = [json.load(open(f)) for f in files]
    if not states:
        sys.exit("no state files")
    table = params()
    total = sum(s["steps"] for s in states)
    values = {n: sum(s["avg"][n] * s["steps"] for s in states) / total for n in table}
    print(f"{len(states)} runs, {total} steps, {total * PAIRS * 2} games\n")
    report(table, values)


def ab(a):
    A, B = parse(a.a), parse(a.b)
    results, lock = [], threading.Lock()
    deadline = time.time() + 60 * a.minutes

    def loop():
        worker = Worker()
        while time.time() < deadline:
            r = worker.match(a.depth, a.boards, A, B)
            with lock:
                results.append(r)
        worker.close()

    parallel(a.workers, loop)
    scores = [(w + d / 2) / (w + d + l) for w, d, l in results]
    n, mean = len(scores), sum(scores) / len(scores)
    ci = 1.96 * math.sqrt(sum((x - mean) ** 2 for x in scores) / max(n - 1, 1) / n)
    elo = lambda p: -400 * math.log10(1 / min(max(p, 1e-4), 1 - 1e-4) - 1)
    print(f"games {sum(map(sum, results))}  Elo {elo(mean):+.1f} ({elo(mean - ci):+.1f}..{elo(mean + ci):+.1f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--depth", type=int, default=4)
    common.add_argument("--minutes", type=float, default=90)
    common.add_argument("--workers", type=int, default=3)
    common.add_argument("--boards", default="11x11,16x9")
    r = sub.add_parser("run", parents=[common])
    r.add_argument("--out", required=True)
    r.add_argument("--start", default="")
    r.add_argument("--only", default="")
    r.add_argument("--rate", type=float, default=0.3)
    r.set_defaults(fn=run)
    m = sub.add_parser("merge")
    m.add_argument("paths", nargs="+")
    m.set_defaults(fn=merge)
    b = sub.add_parser("ab", parents=[common])
    b.add_argument("a")
    b.add_argument("b", nargs="?", default="")
    b.set_defaults(fn=ab)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
