#!/usr/bin/env python3
"""Scores nets on a fixed yardstick: positions that no net was trained on, labelled by a deeper search than the training data.

    python3 nn/score.py --data yard_data --board 16x9 --net t5it2all=path/nn_16x9.bin --net t5c=other/nn_16x9.bin ...

For every net the engine's evaluation (hand eval plus the net's correction) is turned into a win probability with one scale fitted for that net, and
compared with the deep search's verdict on the same position. So only the ordering and shape of the evaluation count, not its overall size. The number
is the KL divergence from the teacher's probability (lower is better; 0 = the same). Differences to the first net are paired (same positions), with a
95% interval that counts the positions of one game as one cluster. It takes minutes; whether it predicts Elo has to be checked against benches."""
import argparse, glob, sys

import numpy as np
import torch
import torch.nn.functional as F

import train as T


def outputs(path, a, cells, w, h, chunk=20000):
    """The engine's evaluation in eval units, both points of view: (2, positions)."""
    start = T.read_net(path)
    assert start["board"] == (w, h), f"{path} is a net for {start['board']}"
    planes = T.enabled_planes(start["groups"])
    net = T.Net(len(planes) * w * h + T.near_inputs(start["near"]), start["h1"], start["h2"], start["scalars"], start["edges"], False, start["contact"])
    with torch.no_grad():
        for key, value in start.items():
            if "." in key:
                net.get_parameter(key).copy_(torch.from_numpy(np.ascontiguousarray(value)))
    net.eval()
    out = torch.empty(2, len(a), dtype=torch.float64)
    with torch.no_grad():
        for s in range(0, len(a), chunk):
            idx = np.arange(s, min(s + chunk, len(a)))
            f = T.view(a, idx, "cpu")
            dense = T.unpack_cells(cells[s: s + len(idx)], f["len0"], f["len1"])
            for pv in (0, 1):
                p = torch.full((len(idx),), pv, dtype=torch.long)
                x, sc = T.build(dense, p, f, 0, w, h, start["groups"], planes, start["scalars"], start["contact"] > 0, None, start["canon"], start["near"])
                ev = f["e1" if pv else "e0"].double().clamp(-1e6, 1e6)
                out[pv, s: s + len(idx)] = ev + net(x, sc).double() / start["a_eval"]
    return out


def clustered(diff, game_ids, mask):
    """Mean of `diff` over `mask` and the half width of its 95% interval, a game being one cluster."""
    d, g = diff[mask], game_ids[mask]
    if len(d) < 2:
        return float("nan"), float("nan")
    mean = d.mean()
    sums = np.bincount(g, weights=d - mean)
    return float(mean), float(1.96 * np.sqrt((sums ** 2).sum()) / len(d))


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory with the yardstick's pos_<w>x<h>_*.bin(.gz) files")
    ap.add_argument("--board", required=True)
    ap.add_argument("--net", action="append", required=True, help="name=file; the first one is the reference")
    ap.add_argument("--max-pos", type=int, default=600000)
    ap.add_argument("--temp", type=float, default=1.0, help="multiplies the teacher's logit scale (1 = calibrated to the game results)")
    a_ = ap.parse_args()
    w, h = map(int, a_.board.split("x"))
    paths = sorted(glob.glob(f"{a_.data}/**/pos_{a_.board}_*.bin*", recursive=True))
    if not paths:
        sys.exit(f"no pos_{a_.board}_*.bin(.gz) files under {a_.data}")
    a, game, _ = T.load(paths, w, h, a_.max_pos, val_every=10**12, dedup=True, root=a_.data)
    cells = torch.as_tensor(a["cells"])
    _, gid = np.unique(game, return_inverse=True)
    leaf = (a["flags"] & 2) != 0
    teacher = torch.from_numpy(np.stack([a["t0"], a["t1"]]).astype(np.float64)).clamp(-1e6, 1e6)
    res = torch.from_numpy(a["res"].astype(np.float64))
    z = torch.stack([(res + 1) / 2, (1 - res) / 2])
    own = torch.from_numpy(np.flatnonzero(~leaf))
    a_teach = T.fit_scale(teacher[:, own].reshape(-1), z[:, own].reshape(-1)) * a_.temp
    q = torch.sigmoid(a_teach * teacher)
    entropy = F.binary_cross_entropy(q, q, reduction="none")
    print(f"{len(a)} positions ({int(leaf.sum())} of them tree samples), {gid.max() + 1} games; teacher logit per eval unit {a_teach:.3g}")

    # Slices: all, the game's own positions, tree samples, the heads near each other, short and long snakes.
    n = w * h
    heads = [np.zeros(len(a), dtype=np.int64), np.zeros(len(a), dtype=np.int64)]
    for s in range(0, len(a), 50000):
        rows = a[s: s + 50000]
        dense = T.unpack_cells(cells[s: s + 50000], torch.from_numpy(rows["len0"].astype(np.int32)), torch.from_numpy(rows["len1"].astype(np.int32))).numpy() & 0xFFF
        heads[0][s: s + len(rows)] = (dense == 0x100).argmax(1)
        heads[1][s: s + len(rows)] = (dense == 0x200).argmax(1)
    dist = np.abs(heads[0] % w - heads[1] % w) + np.abs(heads[0] // w - heads[1] // w)
    total = a["len0"].astype(np.int64) + a["len1"]
    third = np.quantile(total, [1 / 3, 2 / 3])
    slices = {"all": np.ones(len(a), bool), "game": ~leaf, "tree": leaf, "heads<=2": dist <= 2,
              "short": total <= third[0], "long": total > third[1]}

    ref = None
    lines, csv = [], []
    for spec in a_.net:
        name, path = spec.split("=", 1)
        ev = outputs(path, a, cells, w, h)
        k = T.fit_scale(ev.reshape(-1), q.reshape(-1))
        ce = F.binary_cross_entropy_with_logits(k * ev, q, reduction="none")
        kl = (ce - entropy).mean(0).numpy()
        vs_result = float(F.binary_cross_entropy_with_logits(k * ev[:, own], z[:, own]))
        if ref is None:
            ref = kl
        mean, half = clustered(kl - ref, gid, slices["all"])
        by = {key: clustered(kl - ref, gid, mask)[0] for key, mask in slices.items()}
        lines.append(f"| {name} | {kl.mean() * 1000:.2f} | {mean * 1000:+.2f} ± {half * 1000:.2f} | "
                     + " | ".join(f"{by[key] * 1000:+.2f}" for key in list(slices)[1:]) + f" | {vs_result:.4f} |")
        csv.append(f"SCORE,{a_.board},{name},{kl.mean() * 1000:.3f},{mean * 1000:+.3f},{half * 1000:.3f}")
        print(f"scored {name}")
    print(f"\n### Yardstick {a_.board}: KL from the deep search, x1000, lower is better; differences are to {a_.net[0].split('=')[0]}\n")
    print("| net | KL | difference (95%) | " + " | ".join(list(slices)[1:]) + " | log-loss vs result |")
    print("|---|---:|---:|" + "---:|" * len(slices))
    print("\n".join(lines))
    print("\n```\n" + "\n".join(csv) + "\n```")


if __name__ == "__main__":
    main()
