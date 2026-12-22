#!/usr/bin/env python3
"""Trains the learned evaluation on positions from `harness gen` (bench-depth/harness/src/datagen.rs; the nn-data workflow makes them).

    python3 nn/train.py --data nn_data --board 11x11 --out nn/weights [--hidden 128] [--epochs 6] [--lam 0.5] [--groups 15]

What the net is. It does not replace the hand-written eval, it corrects it: the logit that the snake "me" wins is
    z = a * hand_eval + net(position)
with `a` fitted once (hand eval alone as a logistic predictor) and the net's last layer starting at zero, so training can only improve on
the eval the engine has now. At play time the engine adds `net / a` to its score (`nn.rs`). The net is an NNUE-style one: sparse one-hot
cell features -> `--hidden` units (clipped to 0..1) -> 32 -> 1, plus a few dense numbers (lengths, health, territory sizes, ...).

Inputs (17 planes of w*h one-hot cells, from the point of view of "me"; groups switch them on, `--groups` is the sum of the bits):
    1  heads         my head, enemy head
    2  bodies        my body by turns until each segment frees its cell (1, 2, 3-4, 5-7, 8-12, 13+), the same for the enemy; heads excluded
    4  food
    8  territory     the cells of my / the enemy's Voronoi territory, as the eval computes it
Targets: the game result (win 1, draw 0.5, loss 0) mixed with the squashed score of the deeper `teacher` search that the data holds:
    target = lam * result + (1 - lam) * sigmoid(a_t * teacher_score).
Each position is used from both snakes' points of view, with random mirror images of the board. Games, not positions, are split into
training and validation (so the validation numbers are not flattered by neighbouring positions of the same game).

Prints the validation log-loss of the net against the game result next to three baselines that need no net: the hand eval, the score
of the search at the depth that played, and the teacher's score; then writes `<out>/nn_<w>x<h>.bin` (read by nn.rs) and
`<out>/nn_<w>x<h>.test` (positions with the outputs, which the Rust test compares against)."""
import argparse, copy, glob, gzip, json, math, os, struct, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import fastcells

HEADER = 44
N_PLANES = 17
N_SCALARS = 12                          # feature set 1; feature set 2 adds four more (see build)
N_SCALARS_2 = 16
UNIT_SCALE = 65300.0                    # 20 territory cells (the eval's unit is 3265)
BODY_EDGES = [2, 3, 5, 8, 13]           # ttl 1 | 2 | 3-4 | 5-7 | 8-12 | 13+
GROUP_PLANES = {1: [0, 1], 2: list(range(2, 14)), 4: [14], 8: [15, 16]}
# --near R: the (2R+1) x (2R+1) cells around my head and around the enemy's, as inputs of their own, numbered by their place relative to that head.
# What is in such a cell: 0-5 my body by its bucket, 6-11 the enemy's, 12 food, 13 the other head, 14 off the board. nn.rs builds the same list.
NEAR_CLASSES = 15


def near_inputs(near):
    return 2 * NEAR_CLASSES * (2 * near + 1) ** 2 if near else 0
MAGIC = b"SNN1"                         # one set of dense layers, no linear path
MAGIC2 = b"SNN2"                        # output buckets and/or the linear path (see nn.rs for the layout)


def rec_dtype(n):
    return np.dtype([("w", "u1"), ("h", "u1"), ("turn", "<u2"), ("left", "<u2"), ("res", "i1"), ("flags", "u1"), ("hp0", "u1"), ("hp1", "u1"),
                     ("len0", "<u2"), ("len1", "<u2"), ("nfood", "<u2"), ("s0", "<i4"), ("s1", "<i4"), ("e0", "<i4"), ("e1", "<i4"),
                     ("t0", "<i4"), ("t1", "<i4"), ("ft0", "<i2"), ("ft1", "<i2"), ("cells", "<u2", (n,))])


def mem_dtype(n):
    """A record as `load` keeps it: the same header, and one byte per cell instead of two (see `pack_cells`)."""
    return np.dtype([(name, rec_dtype(n).fields[name][0]) for name in rec_dtype(n).names if name != "cells"] + [("cells", "u1", (n,))])


# One byte per cell holds everything the trainer reads from a cell: the low 4 bits are what is in it (0 nothing, 1 food, 2/3 the head of snake
# 0/1, 4..9 and 10..15 a body segment of snake 0/1 in body bucket 0..5 of BODY_EDGES), the next 2 bits the territory. The exact segment number
# is not kept: nothing uses more of it than the bucket (and "frees its cell this turn", which is bucket 0).
BUCKET_TTL = [1] + BODY_EDGES                       # the smallest number of turns left in each body bucket
CELL_BASE = [0, 1, 1 << 8, 2 << 8] + [(snake << 8) - ttl for snake in (1, 2) for ttl in BUCKET_TTL]    # + the snake's length for a body


def pack_cells(a, dt):
    """Records as they are in a file -> records as they are kept (mem_dtype)."""
    out = np.empty(len(a), dtype=dt)
    for name in dt.names:
        if name != "cells":
            out[name] = a[name]
    # What a cell turns into depends only on its 12 bits of content and its snake's length minus its segment number, so both are table look-ups.
    content_code = np.zeros(4096, dtype=np.uint8)
    content_code[1] = 1
    content_code[[1 << 8, 2 << 8]] = 2, 3                                            # the heads
    bucket = np.searchsorted(BODY_EDGES, np.arange(512), side="right").astype(np.uint8)
    for s in range(0, len(a), 16384):                # in chunks, so the temporary arrays stay small
        c = a["cells"][s: s + 16384]
        content = c & 0xFFF
        code = content_code.take(content)
        body = np.nonzero((content >= 256) & ((content & 0xFF) != 0))
        cell = content[body]
        snake = cell >> 8
        ln = np.where(snake == 1, a["len0"][s: s + 16384][body[0]], a["len1"][s: s + 16384][body[0]]).astype(np.int32)
        code[body] = (4 + 6 * (snake.astype(np.int32) - 1)) + bucket.take(np.clip(ln - (cell & 0xFF), 0, 511))
        out["cells"][s: s + 16384] = code | ((c >> 12) & 3).astype(np.uint8) << 4
    return out


def unpack_cells(codes, len0, len1):
    """Kept cells (B, N) -> the u16 cells of the files as int32, except that a body segment's number is the one that gives its bucket."""
    c = codes.int()
    code = c & 15
    base = torch.tensor(CELL_BASE, dtype=torch.int32, device=c.device)
    content = torch.index_select(base, 0, code.reshape(-1)).view_as(c)
    content = content + torch.where(code >= 10, len1.int()[:, None], torch.where(code >= 4, len0.int()[:, None], 0))
    return content | (c >> 4) << 12


def enabled_planes(groups, bands=None):
    planes = [p for bit, planes in sorted(GROUP_PLANES.items()) if groups & bit for p in planes]
    return planes + [17, 18] if bands and groups & 8 else planes     # the territory cells the band rule picks have planes of their own


def parse_bands(text):
    """`--bands margin:T` or `dist:T` -> ("margin" | "dist", T), or None. A territory cell is "special" (its own plane, apart from the plain
    territory ones) when, by Manhattan distance, the owner is at most T cells nearer to it than the other head (margin: the cells near the
    border between the territories), or at least T cells from its own head (dist: the far ones). nn.rs makes the same split."""
    if not text:
        return None
    kind, _, t = text.partition(":")
    assert kind in ("margin", "dist") and t.lstrip("-").isdigit(), "--bands wants margin:T or dist:T"
    return kind, int(t)


def read_records(path, dt, base, tree_only):
    """The records of one file and the number of the game each belongs to (`base` = the games counted so far); see `load`."""
    raw = gzip.open(path).read() if path.endswith(".gz") else open(path, "rb").read()
    if len(raw) % dt.itemsize:
        raw = raw[: len(raw) - len(raw) % dt.itemsize]
    a = np.frombuffer(raw, dtype=dt)
    turn = a["turn"].astype(np.int64)
    leaf = (a["flags"] & 2) != 0
    new = np.concatenate([[True], ~leaf[1:] & (leaf[:-1] | (turn[1:] <= turn[:-1]))])
    gid = base + np.cumsum(new)
    base += int(new.sum()) + 1
    if tree_only and leaf.any():
        a, gid = a[leaf], gid[leaf]
    return a, gid, base


class Seen:
    """The positions met so far, as 64-bit hashes in a few sorted arrays (8 bytes a position, merged as they grow)."""

    def __init__(self, n):
        rng = np.random.default_rng(987654321)                  # fixed: the same files give the same result
        self.mult = rng.integers(1, 2**63, n + 5, dtype=np.uint64) * 2 + 1
        self.parts = []

    def keys(self, a):
        """A hash of what the net is given: the cells, the healths, the lengths and the food count."""
        n = len(self.mult) - 5
        k = np.zeros(len(a), dtype=np.uint64)
        for s in range(0, len(a), 20000):                       # in chunks: 8 bytes a cell
            k[s: s + 20000] = (a["cells"][s: s + 20000].astype(np.uint64) * self.mult[:n]).sum(1, dtype=np.uint64)
        for i, name in enumerate(("hp0", "hp1", "len0", "len1", "nfood")):
            k += a[name].astype(np.uint64) * self.mult[n + i]
        return k

    def new(self, a):
        """Mask of the records whose position was not met before (the first of equal ones counts), which are remembered."""
        k = self.keys(a)
        uniq, first = np.unique(k, return_index=True)
        fresh = np.ones(len(uniq), dtype=bool)
        for part in self.parts:
            at = np.minimum(np.searchsorted(part, uniq), len(part) - 1)
            fresh &= part[at] != uniq
        if fresh.any():
            self.parts.append(uniq[fresh])
            while len(self.parts) > 1 and len(self.parts[-2]) <= 2 * len(self.parts[-1]):
                last = self.parts.pop()
                self.parts[-1] = np.sort(np.concatenate([self.parts[-1], last]), kind="mergesort")
        mask = np.zeros(len(a), dtype=bool)
        mask[first[fresh]] = True
        return mask


def data_name(path, root):
    """The folder of a data file directly under `root` (nn-train downloads each run into a folder named by its id)."""
    rel = os.path.relpath(path, root) if root else path
    return rel.split(os.sep)[0] if os.sep in rel else "."


def load(paths, w, h, max_pos, tree_only=False, tree_keep=1.0, seed=1, subsample=1.0, val_every=25, dedup=False, root=""):
    """All the positions of the files (kept as `mem_dtype`: the cells packed), the number of the game each belongs to, and the records as they are
    in the files of the validation positions only (the test file needs those; in the order of the positions). A game's own records come first (the turn goes up), then its tree
    samples (flag bit 1; see datagen.rs), which belong to the same game. With `tree_only`, a file that has tree samples gives only those.
    With `tree_keep` < 1, each tree sample is kept with that probability (the draws come from one stream over the positions in file order).
    With `dedup`, a position that an earlier file (or this one) already holds is dropped: the same seed gives the same game, so data runs of the same
    engine and depth repeat each other.
    With `subsample` < 1, each game (its records and its tree samples together) is kept with that probability, before anything else is thinned.
    The files are thinned and packed one by one, so that the whole data never exists twice in memory."""
    n = w * h
    dt = rec_dtype(n)
    assert dt.itemsize == HEADER + 2 * n
    rng = np.random.default_rng(seed + 12345)
    rng_games = np.random.default_rng(seed + 54321)
    return_freed_memory_to_os()

    def pick_games(a, gid):
        if subsample >= 1.0:
            return a, gid
        games, inv = np.unique(gid, return_inverse=True)
        mask = (rng_games.random(len(games)) < subsample)[inv]
        return a[mask], gid[mask]

    mdt = mem_dtype(n)
    parts, game, originals, base = [], [], [], 0
    total = 0
    seen = Seen(n) if dedup else None
    counts = {}                                             # data folder -> [positions, duplicates]
    for path in paths:
        a, gid, base = read_records(path, dt, base, tree_only)
        if seen is not None:
            mask = seen.new(a)
            c = counts.setdefault(data_name(path, root), [0, 0])
            c[0] += len(a)
            c[1] += len(a) - int(mask.sum())
            if not mask.all():
                a, gid = a[mask], gid[mask]
        a, gid = pick_games(a, gid)
        if not max_pos and tree_keep < 1.0:
            keep = ((a["flags"] & 2) == 0) | (rng.random(len(a)) < tree_keep)
            a, gid = a[keep], gid[keep]
        originals.append(a[(gid % val_every == 0) & ((a["flags"] & 2) == 0)])     # a copy, so that the file's own bytes can go
        parts.append(pack_cells(a, mdt))
        game.append(gid)
        total += len(a)
        del a, gid
        if max_pos and total >= max_pos:
            break
    a = np.empty(total, dtype=mdt)
    pos = 0
    for i in range(len(parts)):                  # moved one by one, each part freed once it is in place
        p, parts[i] = parts[i], None
        a[pos: pos + len(p)] = p
        pos += len(p)
        del p
    game = np.concatenate(game)
    originals = np.concatenate(originals)
    if counts:
        dups, out_of = sum(c[1] for c in counts.values()), sum(c[0] for c in counts.values())
        print(f"duplicates: {dups} of {out_of} positions read were already there and are dropped. Per data folder: "
              + ", ".join(f"{k} {c[1]}/{c[0]}" for k, c in counts.items()))
    if max_pos:
        if len(a) > max_pos:
            a, game = a[:max_pos], game[:max_pos]
        originals = originals[: int(np.count_nonzero((game % val_every == 0) & ((a["flags"] & 2) == 0)))]
        leaf = (a["flags"] & 2) != 0
        if tree_keep < 1.0 and leaf.any():
            keep = ~leaf | (rng.random(len(a)) < tree_keep)
            a, game = a[keep], game[keep]
    return a, game, originals


def return_freed_memory_to_os():
    """glibc keeps freed blocks of up to 32 MB in its own heap once it has seen some freed (the file by file reading in `load` frees many), which
    makes the process look about twice as large as its data. A fixed threshold makes every block of 64 KB or more its own mapping, given back
    the moment it is freed. Only changes where memory is taken from; no value changes."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").mallopt(-3, 65536)      # M_MMAP_THRESHOLD
    except (OSError, AttributeError):
        pass


def rss_mb():
    """Memory of this process in MB: now and at its peak (Linux; zeros elsewhere)."""
    now = peak = 0
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                now = int(line.split()[1]) // 1024
            elif line.startswith("VmHWM:"):
                peak = int(line.split()[1]) // 1024
    except OSError:
        pass
    return now, peak


def sealed_of(cells, len0, len1, w, h):
    """True where the two snakes are in separate rooms: no cell that a head can step into next turn is reachable from the other head through
    such cells (a cell is closed when it holds a head or a body segment that stays; a segment that frees its cell this turn does not close it).
    Both snakes see the same answer. `cells` is (B, N) int, `len0` and `len1` are (B,). nn.rs computes the same thing."""
    B = cells.shape[0]
    content = cells.int() & 0xFFF
    snake, k = content >> 8, content & 0xFF
    ln = torch.where(snake == 1, len0[:, None], len1[:, None]).int()
    free = (~((snake > 0) & ((k == 0) | (ln - k > 1)))).view(B, h, w)

    def grow(m):
        d = m.clone()
        d[:, 1:, :] |= m[:, :-1, :]
        d[:, :-1, :] |= m[:, 1:, :]
        d[:, :, 1:] |= m[:, :, :-1]
        d[:, :, :-1] |= m[:, :, 1:]
        return d

    reach = grow(((snake == 1) & (k == 0)).view(B, h, w)) & free
    goal = grow(((snake == 2) & (k == 0)).view(B, h, w)) & free
    for _ in range(w * h):
        nxt = grow(reach) & free
        stop = (nxt == reach).flatten(1).all(1) | (nxt & goal).flatten(1).any(1)
        reach = nxt
        if bool(stop.all()):
            break
    return ~(reach & goal).flatten(1).any(1)


def dense_numbers(p0, f, my_len, en_len, my_t, en_t, n):
    """The 12 dense numbers, (B, 12). `my_t` and `en_t` are the territory cell counts, `p0` says that snake 0 is "me"."""
    ev = torch.where(p0, f["e0"], f["e1"]).float()
    ft_my = torch.where(p0, f["ft0"], f["ft1"]).float()
    ft_en = torch.where(p0, f["ft1"], f["ft0"]).float()
    never = lambda t: torch.where(t == 0, torch.full_like(t, 20.0), t.clamp(max=20.0)) / 20.0
    return torch.stack([
        my_len / 50.0, en_len / 50.0, ((my_len - en_len) / 10.0).clamp(-3, 3),
        torch.where(p0, f["hp0"], f["hp1"]).float() / 100.0, torch.where(p0, f["hp1"], f["hp0"]).float() / 100.0,
        my_t / n, en_t / n, (my_t - en_t) / n, never(ft_my), never(ft_en),
        (ev / UNIT_SCALE).clamp(-6, 6) / 6.0, f["nfood"].float() / 10.0,
    ], 1)


def build_near(planes, near, w, h):
    """The --near inputs (B, near_inputs(near)) from the planes of `build`: first the window around my head, then the one around the enemy's, each
    class by class, the cells of a window row by row from the lower left."""
    B, side_len = planes[0].shape[0], 2 * near + 1
    offsets = torch.arange(side_len, device=planes[0].device)
    out = []
    for head, other in ((planes[0], planes[1]), (planes[1], planes[0])):
        maps = torch.stack(planes[2:15] + [other], 1).float().view(B, NEAR_CLASSES - 1, h, w)
        maps = F.pad(maps, (near, near, near, near))
        wall = F.pad(maps.new_zeros(B, 1, h, w), (near, near, near, near), value=1.0)
        maps = torch.cat([maps, wall], 1).flatten(2)                               # (B, classes, padded cells)
        at = head.int().argmax(1)
        window = ((at // w)[:, None, None] + offsets[None, :, None]) * (w + 2 * near) + (at % w)[:, None, None] + offsets[None, None, :]
        seen = maps.gather(2, window.reshape(B, 1, -1).expand(-1, NEAR_CLASSES, -1))
        out.append(seen.reshape(B, -1) * head.any(1)[:, None])
    return torch.cat(out, 1)


def build_sparse(fast, rows, p, f, flip, w, h, with_dist=False, canon=False):
    """What `build` gives for the records `rows` of the default recipe, with x as the list of active inputs (fastcells.py)."""
    x, info = fast.features(rows, p.numpy(), flip, canon)
    info = torch.from_numpy(info)
    p0 = p == 0
    my_len = torch.where(p0, f["len0"], f["len1"]).int()
    en_len = torch.where(p0, f["len1"], f["len0"]).int()
    sc = dense_numbers(p0, f, my_len, en_len, info[:, 0].float(), info[:, 1].float(), w * h)
    if with_dist:
        me, en = info[:, 2], info[:, 3]
        dist = (me % w - en % w).abs() + (me // w - en // w).abs()
        sc = torch.cat([sc, dist[:, None].float()], 1)
    return x, sc


def mirror_tables(w, h, device="cpu"):
    """[4 or 8][cells]: the source cell of each cell when the board is mirrored left-right (bit 0) and/or up-down (bit 1), and then, on a
    square board, across the diagonal (bit 2)."""
    grid = torch.arange(w * h, device=device).view(h, w)
    flips = [grid, grid.flip(1), grid.flip(0), grid.flip(0, 1)]
    if w == h:
        flips += [g.t() for g in flips]
    return torch.stack(flips).reshape(len(flips), -1)


def build(cells, p, f, flip, w, h, groups, planes_on, n_scalars=N_SCALARS, with_dist=False, bands=None, canon=False, near=0):
    """Input planes and scalars for a batch. `cells` is (B, N) int; `p` (B,) is 0 when snake 0 is "me", 1 otherwise; `f` holds the header columns."""
    B = cells.shape[0]
    n = w * h
    c = cells.int()
    if flip:
        c = c.view(B, h, w)
        if flip & 1:
            c = c.flip(2)
        if flip & 2:
            c = c.flip(1)
        if flip & 4:
            c = c.transpose(1, 2)
        c = c.reshape(B, n)
    if canon:           # --canon: mirror each board so that my head is in the low-left quarter (the middle row or column stays). nn.rs does the same
        head = ((c & 0xFFF) == ((p + 1) << 8).int()[:, None]).int().argmax(1)
        fx, fy = 2 * (head % w) > w - 1, 2 * (head // w) > h - 1
        which = fx.long() + 2 * fy.long()
        if canon == 2 and w == h:     # --canon-diag: then across the diagonal, so that my head is not above it
            x, y = torch.where(fx, w - 1 - head % w, head % w), torch.where(fy, h - 1 - head // w, head // w)
            which += 4 * (y > x).long()
        c = c.gather(1, mirror_tables(w, h, c.device)[which])
    content = c & 0xFFF
    terr = (c >> 12) & 3
    me_id = (p + 1).int()[:, None]
    en_id = (2 - p).int()[:, None]
    snake = content >> 8
    k = content & 0xFF
    mine, theirs = snake == me_id, snake == en_id
    p0 = p == 0
    my_len = torch.where(p0, f["len0"], f["len1"]).int()
    en_len = torch.where(p0, f["len1"], f["len0"]).int()
    edges = torch.tensor(BODY_EDGES, device=c.device, dtype=torch.int32)
    my_b = torch.bucketize(my_len[:, None] - k, edges, right=True)
    en_b = torch.bucketize(en_len[:, None] - k, edges, right=True)
    my_body, en_body = mine & (k > 0), theirs & (k > 0)
    planes = [mine & (k == 0), theirs & (k == 0)]
    planes += [my_body & (my_b == b) for b in range(6)]
    planes += [en_body & (en_b == b) for b in range(6)]
    own, ene = terr == me_id, terr == en_id
    if bands:
        kind, limit = bands
        xs_, ys_ = (torch.arange(n, device=c.device) % w).float(), (torch.arange(n, device=c.device) // w).float()
        head_xy = [((pl.float() * xs_).sum(1, keepdim=True), (pl.float() * ys_).sum(1, keepdim=True)) for pl in planes[:2]]
        dm, de = [(xs_[None] - hx).abs() + (ys_[None] - hy).abs() for hx, hy in head_xy]
        sp_me, sp_en = ((de - dm) <= limit, (dm - de) <= limit) if kind == "margin" else (dm >= limit, de >= limit)
        planes += [content == 1, own & ~sp_me, ene & ~sp_en, own & sp_me, ene & sp_en]
    else:
        planes += [content == 1, own, ene]
    x = torch.stack(planes, 1)[:, planes_on].float().reshape(B, -1)
    if near:
        x = torch.cat([x, build_near(planes, near, w, h)], 1)
    my_t = (terr == me_id).sum(1).float()
    en_t = (terr == en_id).sum(1).float()
    sc = dense_numbers(p0, f, my_len, en_len, my_t, en_t, n)
    if n_scalars > N_SCALARS or with_dist:
        xs = (torch.arange(n, device=c.device) % w).float()
        ys = (torch.arange(n, device=c.device) // w).float()
        hm, he = planes[0].float(), planes[1].float()
        dist = ((hm * xs).sum(1) - (he * xs).sum(1)).abs() + ((hm * ys).sum(1) - (he * ys).sum(1)).abs()
    if n_scalars > N_SCALARS:
        # Feature set 2: distance between the heads, safe moves of each head (a neighbour that is on the board and holds no segment that
        # stays), and the cells that hold no snake and belong to neither territory (pockets nobody can reach). nn.rs computes the same numbers.
        ttl_my, ttl_en = my_len[:, None] - k, en_len[:, None] - k
        blocked = (mine & (ttl_my > 1)) | (theirs & (ttl_en > 1))
        pad = F.pad(blocked.float().view(B, h, w), (1, 1, 1, 1), value=1.0)
        free_map = (4.0 - pad[:, 1:-1, :-2] - pad[:, 1:-1, 2:] - pad[:, :-2, 1:-1] - pad[:, 2:, 1:-1]).reshape(B, n)
        extra = torch.stack([dist / (w + h - 2), (hm * free_map).sum(1) / 3.0, (he * free_map).sum(1) / 3.0,
                             ((snake == 0) & (terr == 0)).sum(1).float() / n], 1)
        sc = torch.cat([sc, extra], 1)
    if with_dist:
        sc = torch.cat([sc, dist[:, None]], 1)       # only the bucket choice reads this last column (Net slices it off)
    return x, sc


class Factor(nn.Module):
    """Shared weights for the first layer that exist only while training (`--factor`), as Stockfish's factorised features do. A position's cell
    features are rare one by one (one plane on one cell), so each weight learns from few positions; a shared weight learns from all the positions
    that have any of the features it stands for, and the single weights only have to learn what differs. At the end the shared weights are added
    into the single ones (`Net.coalesce`), so the exported net and the engine are unchanged. Kinds:
      plane  one row per plane, for that plane on every cell ("a cell of my territory is worth this")
      body   one row per side and cell, for a body segment there whatever its bucket
      line   one row per plane and board row, and per plane and column (distance to a wall, without learning it cell by cell)"""

    def __init__(self, kinds, planes, w, h, h1):
        super().__init__()
        self.kinds, self.planes, self.w, self.h = kinds, planes, w, h
        assert set(kinds) <= {"plane", "body", "line"} and kinds, "--factor takes a comma list of plane, body, line"
        zeros = lambda *shape: nn.Parameter(torch.zeros(*shape))
        if "plane" in kinds:
            self.plane = zeros(h1, len(planes))
        if "body" in kinds:
            self.body = zeros(h1, 2, w * h)
            self.register_buffer("side", torch.tensor([0 if 2 <= q <= 7 else 1 if 8 <= q <= 13 else 2 for q in planes]))
        if "line" in kinds:
            self.row = zeros(h1, len(planes), h)
            self.col = zeros(h1, len(planes), w)

    def forward(self, weight):
        """`weight` [h1][planes * cells] plus the shared weights."""
        h1, n = weight.shape[0], self.w * self.h
        out = weight.view(h1, len(self.planes), n)
        if "plane" in self.kinds:
            out = out + self.plane[:, :, None]
        if "body" in self.kinds:
            both = torch.cat([self.body, self.body.new_zeros(h1, 1, n)], 1)       # side 2 = not a body plane
            out = out + both.index_select(1, self.side)
        if "line" in self.kinds:
            out = out + (self.row[:, :, :, None] + self.col[:, :, None, :]).reshape(h1, len(self.planes), n)
        return out.reshape(h1, -1)


class Net(nn.Module):
    """Sparse cells and dense numbers -> h1 clipped units (shared) -> h2 clipped units -> 1. With `edges` (the game phase: the total length of
    the two snakes, cut at these values) there is one set of the two upper layers per phase bucket, and the phase picks the set, as Stockfish's
    layer stacks do by piece count. With `linear` the output also gets a plain sum of per-cell weights and per-number weights (one set per bucket),
    which lets the net say simple additive things without squeezing them through the h1 units (Stockfish's PSQT skip)."""

    def __init__(self, nin, h1, h2, n_scalars=N_SCALARS, edges=(), linear=False, contact=0, sealed=False, lead=False, drop=0.0, init_out=0.0):
        super().__init__()
        self.ns, self.contact, self.sealed, self.lead, self.drop = n_scalars, contact, sealed, lead, drop
        self.nb, self.h2, self.linear = (len(edges) + 1) * ((4 if lead else 2) if contact else 1) * (2 if sealed else 1), h2, linear
        self.register_buffer("edges", torch.tensor(list(edges), dtype=torch.float32))
        self.factor = None
        self.l1 = nn.Linear(nin, h1)
        self.ls = nn.Linear(n_scalars, h1, bias=False)
        self.l2 = nn.Linear(h1, self.nb * h2)
        self.l3 = nn.Linear(h2, self.nb)                    # weight[bucket][h2], bias[bucket]
        nn.init.constant_(self.l1.bias, 0.5)
        nn.init.zeros_(self.l3.weight)
        nn.init.zeros_(self.l3.bias)
        if init_out > 0:                                    # --init-out: start from a small random correction instead of none
            nn.init.normal_(self.l3.weight, 0.0, init_out)
        if linear:
            self.lin = nn.Linear(nin, self.nb, bias=False)
            self.lins = nn.Linear(n_scalars, self.nb, bias=False)
            nn.init.zeros_(self.lin.weight)
            nn.init.zeros_(self.lins.weight)

    def first_weight(self):
        if self.factor is None:
            return self.l1.weight
        board = len(self.factor.planes) * self.factor.w * self.factor.h      # the --near columns come after the board's and have no shared weights
        weight = self.l1.weight
        return torch.cat([self.factor(weight[:, :board]), weight[:, board:]], 1)

    def coalesce(self):
        """Adds the shared weights of --factor into the first layer's own and drops them."""
        if self.factor is not None:
            with torch.no_grad():
                self.l1.weight.copy_(self.first_weight())
            self.factor = None

    def bucket(self, sc):
        """Bucket of each position: the number of edges the total length is at or above (sc[:, 0] and sc[:, 1] are the lengths over 50); with
        `contact`, twice that, plus one when the heads are at most that many steps apart (the column of sc after the numbers); with `sealed`,
        twice that again, plus one when the two snakes are in separate rooms (the last column of sc). With `lead`, a phase has four buckets instead of
        two: 0 when the heads are not that close, else 1, 2 or 3 as this snake is shorter than, as long as, or longer than the other (the one that is
        longer wins a head-on clash, and equal lengths kill both)."""
        total = ((sc[:, 0] + sc[:, 1]) * 50.0).round()
        bk = (total[:, None] >= self.edges[None, :]).sum(1)
        if self.contact:
            close = (sc[:, self.ns].round() <= self.contact).long()
            if self.lead:
                d = ((sc[:, 0] - sc[:, 1]) * 50.0).round()
                bk = bk * 4 + close * (2 + (d > 0).long() - (d < 0).long())
            else:
                bk = bk * 2 + close
        if self.sealed:
            bk = bk * 2 + (sc[:, -1] > 0.5).long()
        return bk

    def forward(self, x, sc):
        bk_all = self.bucket(sc) if (self.nb > 1 or self.linear) else None
        sc = sc[:, :self.ns]
        weight = self.first_weight()
        first = x.fast.first_layer(weight, self.l1.bias, x) if isinstance(x, fastcells.Sparse) else F.linear(x, weight, self.l1.bias)
        a1 = (first + self.ls(sc)).clamp(0, 1)
        if self.drop > 0 and self.training:                 # --dropout: only while training (validation, the export and the engine see all units)
            a1 = nn.functional.dropout(a1, self.drop, True)
        a2 = self.l2(a1).clamp(0, 1)
        if self.nb == 1 and not self.linear:
            return self.l3(a2).squeeze(-1)
        bk = bk_all[:, None]
        out = ((a2.view(-1, self.nb, self.h2) * self.l3.weight).sum(2) + self.l3.bias).gather(1, bk).squeeze(1)
        if self.linear:
            out = out + (self.lin(x) + self.lins(sc)).gather(1, bk).squeeze(1)
        return out


def first_layer(net):
    """The rows the engine rounds to 16 bits together: the h1 units and, with the linear path, one more row per bucket. (rows, features)"""
    return torch.cat([net.l1.weight, net.lin.weight]) if net.linear else net.l1.weight


def read_net(path):
    """A net file written by `export` (without the linear path and bands), as the numbers and arrays that `start_from` puts into a Net."""
    raw = open(path, "rb").read()
    magic, w, h, h1, h2, groups, scalars, per_logit = struct.unpack_from("<4sHHHHHHf", raw)
    at, nb, flags = 20, 1, 0
    if magic == MAGIC2:
        nb, flags = struct.unpack_from("<HH", raw, at)
        at += 4
    canon = (2 if flags & 0x0080 else 1) if flags & 0x0800 else 0
    assert magic in (MAGIC, MAGIC2) and not flags & (1 | 0x4000 | 0x1000 | 0x8000), f"{path}: only a net without --linear, --bands, --lead and --sealed can be continued"
    contact, near = (flags & 0x007F) >> 1, (flags >> 8) & 7
    edges = list(struct.unpack_from(f"<{nb // (2 if contact else 1) - 1}H", raw, at))
    at += 2 * len(edges)
    planes = len(enabled_planes(groups))

    def take(*shape):
        nonlocal at
        count = int(np.prod(shape))
        out = np.frombuffer(raw, "<f4", count, at).reshape(shape)
        at += 4 * count
        return out.copy()

    net = {"canon": canon, "board": (w, h), "h1": h1, "h2": h2, "groups": groups, "scalars": scalars, "contact": contact, "near": near, "edges": edges, "a_eval": 1.0 / per_logit}
    net["l1.bias"] = take(h1)
    net["ls.weight"] = take(scalars, h1).T
    net["l1.weight"] = take(planes * w * h + near_inputs(near), h1).T
    net["l2.bias"] = take(nb * h2)
    net["l2.weight"] = take(nb, h1, h2).transpose(0, 2, 1).reshape(nb * h2, h1)
    net["l3.weight"] = take(nb, h2)
    net["l3.bias"] = take(nb)
    assert at == len(raw), f"{path}: unexpected size"
    return net


def fit_scale(score, z):
    """The `a` in sigmoid(a * score) that fits the results best (cross-entropy), by 1-D LBFGS."""
    score = score.clamp(-1e6, 1e6).double()
    z = z.double()
    la = torch.tensor([math.log(3e-5)], dtype=torch.double, requires_grad=True)
    opt = torch.optim.LBFGS([la], lr=0.5, max_iter=60)

    def closure():
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(la.exp() * score, z)
        loss.backward()
        return loss

    opt.step(closure)
    return float(la.exp().detach())


def view(a, idx, dev):
    f = {k: torch.as_tensor(a[k][idx].astype(np.int32 if a[k].dtype.kind in "iu" else np.float32), device=dev)
         for k in ("len0", "len1", "hp0", "hp1", "nfood", "e0", "e1", "s0", "s1", "t0", "t1", "ft0", "ft1", "res", "left")}
    return f


def main():
    sys.stdout.reconfigure(line_buffering=True)      # the log is read while the job runs, so every line goes out at once (piped output is otherwise held back)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory with pos_<w>x<h>_*.bin(.gz) files (searched recursively)")
    ap.add_argument("--board", required=True, help="e.g. 11x11")
    ap.add_argument("--out", default="nn/weights")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--hidden2", type=int, default=32)
    ap.add_argument("--groups", type=int, default=15, help="input groups (sum of: 1 heads, 2 bodies, 4 food, 8 territory)")
    ap.add_argument("--features", type=int, default=1, choices=[1, 2], help="dense numbers: 1 = the original 12, 2 = 16 (+ head distance, safe moves, unreachable cells)")
    ap.add_argument("--buckets", type=int, default=4, help="phase buckets, each with its own two upper layers; the edges are quantiles of the total length of the two snakes (1 = one set; 4 won against 2, 8 and 16)")
    ap.add_argument("--contact", type=int, default=2, help="also split every bucket by whether the heads are at most this many steps apart (0 = no split; doubles the buckets; 2 won against 4 and 6)")
    ap.add_argument("--linear", action="store_true", help="add a direct linear path from the cells and the dense numbers to the output")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-3, help="peak learning rate of the one-cycle schedule (1e-3 won over 2e-3 by 6 Elo on two seeds; 5e-4 and 4e-3 lost)")
    ap.add_argument("--lam", type=float, default=0.1, help="weight of the game result against the teacher score in the target (with --label-temp 0.5: 0.1 won; 0.05 about equal, 0.0 lost 5, 0.2 lost 14, 0.35 lost 31)")
    ap.add_argument("--td", type=float, default=0.0,
                    help="share of the teacher part of the target that comes from the teacher score of the same snake --td-steps samples later in the "
                         "same game (about 12 turns each) instead of from this position; a game that ends first uses its result there (0 = off)")
    ap.add_argument("--td-steps", type=int, default=1, help="how many samples ahead --td looks")
    ap.add_argument("--loss-exp", type=float, default=0.0,
                    help="0 = cross-entropy (the default). P > 0: train on the mean of |p - q|^P instead, with p the net's win probability and q the target (Stockfish uses 2.43). "
                         "Its steps are smaller where the net is sure, so the best --lr may differ. Validation always prints the cross-entropy against the result, so runs stay comparable")
    ap.add_argument("--label-temp", type=float, default=0.5,
                    help="multiplies the logit scale of the teacher's score before it becomes a target: above 1 the teacher's labels are sharper (closer to 0 or 1), below 1 softer (0.5 won: 1.5 lost 41 Elo, 0.8 won 20, 0.65 won 27, 0.4 won 26, 0.3 won 5)")
    ap.add_argument("--dropout", type=float, default=0.0, help="dropout on the first-layer units while training (0 = off)")
    ap.add_argument("--init-out", type=float, default=0.0,
                    help="0 = the output layer starts at zero, so training starts from the hand eval (the default). S > 0: its weights start random normal with this standard deviation")
    ap.add_argument("--max-pos", type=int, default=0, help="use at most this many positions (0 = all)")
    ap.add_argument("--subsample", type=float, default=1.0, help="keep this fraction of the games, chosen at random from all the files (1 = all). Memory is about 0.2 KB per position (a 16 GB runner holds about 70 million) and the time is in proportion to the positions")
    ap.add_argument("--tree-keep", type=float, default=0.5,
                    help="use only this random share of the tree samples (0.1 = a tenth): they are a share of the data that changes how the net is spent, so it has to be tuned (0.5 won; 0.25 and 1.0 about equal; no effect on data without tree samples)")
    ap.add_argument("--tree-only", action="store_true",
                    help="from a data file that holds tree samples (`gen --leaf`), use only the tree samples, not the game's own positions (files without any are used whole)")
    ap.add_argument("--one-side", action="store_true", help="a measurement: use the label of only one snake of each position (a fixed one, at random), at the same number of training steps. Shows what the second teacher search of a position is worth")
    ap.add_argument("--label", default="teacher", choices=["teacher", "score"], help="a measurement: `score` takes the target of the game positions from the search the game was played with (free) instead of the deeper teacher; tree samples have only the teacher's")
    ap.add_argument("--teach-scale", type=float, default=0.0, help="logit per eval unit of the teacher's score, before --label-temp (0 = fitted on this run's data, so it differs between data mixes, and with it how soft the targets are)")
    ap.add_argument("--keep-duplicates", action="store_true", help="train on every record, also when the same position is there several times (data runs before the seeds differed per run repeat each other's games)")
    ap.add_argument("--val-every", type=int, default=25, help="every this many games, one goes to validation")
    ap.add_argument("--init", default="", help="start from the weights of an earlier net instead of from nothing: a tag (nn/weights/<tag>/nn_<board>.bin) or a file name, where {board} stands for the board. Its hidden sizes, groups, buckets and eval scale are used. Give a lower --lr and fewer --epochs with it")
    ap.add_argument("--canon", action="store_true", help="mirror every position so that my head is in the low-left quarter of the board; the net learns one orientation instead of four (the engine does the same, at no cost per position)")
    ap.add_argument("--canon-diag", action="store_true", help="--canon, and on a square board also mirror across the diagonal so that my head is not above it: one orientation of eight (on other boards the same as --canon)")
    ap.add_argument("--keep", default="best", choices=["best", "last"], help="which epoch's net to write: the one with the lowest validation log-loss against the game result (which is not what the training aims at: that is mostly the softened teacher), or the last one")
    ap.add_argument("--factor", default="", help="shared first-layer weights while training, added into the net at the end: a comma list of plane, body, line (see Factor)")
    ap.add_argument("--no-fast", action="store_true", help="build dense inputs in torch instead of using fastcells.c (same mathematics, several times slower)")
    ap.add_argument("--near", type=int, default=0, help="R > 0: the (2R+1) x (2R+1) cells around each head are inputs of their own too, numbered by where they are relative to the head, so that what lies next to a head is learned once and not once per square of the board (1 to 5; costs a little time per evaluation)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bands", default="",
                    help="territory cells near the border (margin:T) or far from their owner (dist:T) get planes of their own, at no extra cost per cell (see parse_bands)")
    ap.add_argument("--lead", action="store_true",
                    help="with --contact, split the close-heads buckets again by whether this snake is shorter than, as long as, or longer than the other (4 buckets per phase instead of 2)")
    ap.add_argument("--sealed", action="store_true", help="also split every bucket by whether the two snakes are already in separate rooms (doubles the buckets)")
    a_ = ap.parse_args()
    torch.manual_seed(a_.seed)
    np.random.seed(a_.seed)
    w, h = map(int, a_.board.split("x"))
    n = w * h
    a_.canon = (2 if w == h else 1) if a_.canon_diag else int(a_.canon)      # 0 none, 1 the quarter, 2 the eighth (square boards)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(glob.glob(f"{a_.data}/**/pos_{a_.board}_*.bin*", recursive=True))
    if not paths:
        sys.exit(f"no pos_{a_.board}_*.bin(.gz) files under {a_.data}")
    t0 = time.time()
    a, game, originals = load(paths, w, h, a_.max_pos, a_.tree_only, a_.tree_keep, a_.seed, a_.subsample, a_.val_every, not a_.keep_duplicates, a_.data)
    leaf = (a["flags"] & 2) != 0
    print(f"{len(a)} positions from {len(paths)} files, {len(np.unique(game))} games, loaded in {time.time() - t0:.0f} s; device {dev}")
    print("memory after loading: %d MB, peak %d MB" % rss_mb(), flush=True)
    if leaf.any():
        print(f"{int(leaf.sum())} of the positions are tree samples: labelled by the teacher alone, never used for validation")
        assert a_.td == 0, "--td does not work with tree samples"
    is_val = (game % a_.val_every) == 0
    tr_idx, va_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val & ~leaf)
    tr_main = tr_idx[~leaf[tr_idx]]
    assert len(tr_main) > 0 and len(va_idx) > 0, "no game positions to fit the scales on and to validate with"
    leaf_t = torch.as_tensor(leaf, device=dev)
    cells = torch.as_tensor(a["cells"], device=dev)          # packed; `unpack_cells` per batch. Shares the memory of `a` on a CPU
    assert len(originals) == len(va_idx)
    bands = parse_bands(a_.bands)
    planes_on = enabled_planes(a_.groups, bands)
    assert 0 <= a_.near <= 5, "--near is 0 (off) to 5"
    nin = len(planes_on) * n + near_inputs(a_.near)
    n_scalars = N_SCALARS_2 if a_.features == 2 else N_SCALARS
    can_transpose = w == h
    sealed_all = None
    if a_.sealed:
        t0 = time.time()
        def sealed_chunk(s):
            f = view(a, np.arange(s, min(s + 50000, len(a))), dev)
            return sealed_of(unpack_cells(cells[s: s + 50000], f["len0"], f["len1"]), f["len0"], f["len1"], w, h)

        sealed_all = torch.cat([sealed_chunk(s) for s in range(0, len(a), 50000)])
        print(f"--sealed: the snakes are in separate rooms in {float(sealed_all.float().mean()) * 100:.1f}% of the positions ({time.time() - t0:.0f} s to find out)")

    fast = None
    if not a_.no_fast and dev == "cpu" and not a_.linear and not bands and a_.features == 1 and a_.hidden % 8 == 0:
        fast = fastcells.load(a, w, h, planes_on, a_.near)
    print(f"inputs: {'lists of active cells (fastcells.c)' if fast else 'dense, in torch'}")

    def batch(idx, p, flip):
        idx_t = torch.as_tensor(idx, device=dev)
        f = view(a, idx, dev)
        if fast:
            x, sc = build_sparse(fast, idx, p, f, flip, w, h, a_.contact > 0, a_.canon)
        else:
            x, sc = build(unpack_cells(cells[idx_t], f["len0"], f["len1"]), p, f, flip, w, h, a_.groups, planes_on, n_scalars, a_.contact > 0, bands, a_.canon, a_.near)
        if a_.sealed:
            sc = torch.cat([sc, sealed_all[idx_t][:, None].float()], 1)       # only the bucket choice reads this last column
        p0 = p == 0
        sign = torch.where(p0, 1.0, -1.0)
        z = (f["res"].float() * sign + 1.0) / 2.0
        ev = torch.where(p0, f["e0"], f["e1"]).float()
        sd = torch.where(p0, f["s0"], f["s1"]).float()
        te = torch.where(p0, f["t0"], f["t1"]).float()
        return x, sc, z, ev, sd, te, f["left"].float()

    # Scales that turn each score into a logit, fitted on a sample of the training positions (both points of view).
    probe = tr_main[np.random.permutation(len(tr_main))[:200_000]]
    pr = np.concatenate([probe, probe])
    pp = torch.as_tensor(np.concatenate([np.zeros(len(probe)), np.ones(len(probe))]), device=dev).long()
    parts = [batch(pr[s: s + 20000], pp[s: s + 20000], 0)[2:6] for s in range(0, len(pr), 20000)]    # in chunks: the inputs of 400k positions would not fit in memory
    z, ev, sd, te = (torch.cat([part[i] for part in parts]) for i in range(4))
    a_eval, a_search, a_teach = fit_scale(ev, z), fit_scale(sd, z), fit_scale(te, z)
    print(f"logit per eval unit: hand eval {a_eval:.3g} (1 logit = {1 / a_eval / 3265:.1f} territory cells), search score {a_search:.3g}, teacher {a_teach:.3g}")

    edges = []
    if a_.buckets > 1:
        total = (a["len0"][tr_main].astype(np.int64) + a["len1"][tr_main]).astype(np.float64)
        edges = sorted(set(int(v) for v in np.quantile(total, [k / a_.buckets for k in range(1, a_.buckets)]).round()))
        edges = [e for e in edges if e > total.min()]
        print(f"--buckets {a_.buckets}: total snake length cut at {edges}")
    start = None
    if a_.init:
        name = a_.init if a_.init.endswith(".bin") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", a_.init, "nn_{board}.bin")
        start = read_net(name.replace("{board}", a_.board))
        assert start["board"] == (w, h) and not a_.linear and not bands and not a_.lead and not a_.sealed, "--init: the net does not fit these options"
        a_.hidden, a_.hidden2, a_.groups, a_.contact = start["h1"], start["h2"], start["groups"], start["contact"]
        a_.features = 2 if start["scalars"] == N_SCALARS_2 else 1
        assert start["canon"] == a_.canon, "--init: a net trained with --canon needs --canon here, and one trained without must not have it"
        assert enabled_planes(a_.groups) == planes_on and a_.features == (2 if n_scalars == N_SCALARS_2 else 1), "--init: give the same --groups and --features as the net has"
        assert start["near"] in (0, a_.near), f"--init: that net was trained with --near {start['near']}"
        if start["near"] != a_.near:
            start["l1.weight"] = np.concatenate([start["l1.weight"], np.zeros((start["h1"], near_inputs(a_.near)), "<f4")], 1)
        edges, a_eval = start["edges"], start["a_eval"]          # its output is a correction on the hand eval at its own scale
        a_.buckets = len(edges) + 1
        print(f"--init {a_.init}: continuing that net; logit per eval unit {a_eval:.3g}, lengths cut at {edges}")
    assert 0 <= a_.contact < 64, "--contact is at most 63"
    assert not a_.lead or (a_.contact > 0 and not a_.sealed), "--lead needs --contact and does not go with --sealed"
    assert (a_.buckets if a_.buckets > 1 else 1) * ((4 if a_.lead else 2) if a_.contact else 1) * (2 if a_.sealed else 1) <= 16, "the engine has room for 16 buckets"
    if a_.contact:
        print(f"--contact {a_.contact}: every bucket is split by heads at most {a_.contact} steps apart or not; {(len(edges) + 1) * 2} buckets")
    if a_.lead:
        print(f"--lead: the close-heads buckets are split by this snake being shorter, as long or longer; {(len(edges) + 1) * 4} buckets")
    if a_.sealed:
        print(f"--sealed: every bucket is split by the snakes being in separate rooms or not; {(len(edges) + 1) * (2 if a_.contact else 1) * 2} buckets")
    net = Net(nin, a_.hidden, a_.hidden2, n_scalars, edges, a_.linear, a_.contact, a_.sealed, a_.lead, a_.dropout, a_.init_out).to(dev)
    if start:
        with torch.no_grad():
            for key, value in start.items():
                if "." in key:
                    net.get_parameter(key).copy_(torch.from_numpy(np.ascontiguousarray(value)))
    if a_.factor:
        net.factor = Factor(a_.factor.split(","), planes_on, w, h, a_.hidden).to(dev)
        print(f"--factor {a_.factor}: shared first-layer weights while training")
    opt = torch.optim.Adam(net.parameters(), lr=a_.lr)
    steps_per_epoch = max(1, (2 * len(tr_idx)) // a_.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a_.lr, total_steps=a_.epochs * steps_per_epoch, pct_start=0.1)
    bce = nn.functional.binary_cross_entropy_with_logits

    def validate(model):
        """Mean log-loss against the game result by turns left, for the net and the baselines."""
        rows = {"net": [], "hand eval": [], "search score": [], "teacher": []}
        lefts = []
        model.eval()
        with torch.no_grad():
            for s in range(0, len(va_idx), a_.batch // 2):
                idx = va_idx[s: s + a_.batch // 2]
                for pv in (0, 1):
                    p = torch.full((len(idx),), pv, device=dev, dtype=torch.long)
                    x, sc, z, ev, sd, te, left = batch(idx, p, 0)
                    base = a_eval * ev.clamp(-1e6, 1e6)
                    out = {"net": base + model(x, sc), "hand eval": base, "search score": a_search * sd.clamp(-1e6, 1e6),
                           "teacher": a_teach * te.clamp(-1e6, 1e6)}
                    for key, lg in out.items():
                        rows[key].append(bce(lg, z, reduction="none"))
                    lefts.append(left)
        model.train()
        lefts = torch.cat(lefts)
        res = {}
        for key, v in rows.items():
            v = torch.cat(v)
            res[key] = [float(v.mean())] + [float(v[m].mean()) for m in (lefts <= 20, (lefts > 20) & (lefts <= 60), (lefts > 60) & (lefts <= 150), lefts > 150)]
        return res

    def report(res, title):
        print(f"\n{title}\n| log-loss vs result | all | <=20 turns left | 21-60 | 61-150 | >150 |\n|---|---:|---:|---:|---:|---:|")
        for key, v in res.items():
            print(f"| {key} | " + " | ".join(f"{x:.4f}" for x in v) + " |")

    used = a_.teach_scale or a_teach
    teach_scale = used if a_.label_temp == 1.0 else used * a_.label_temp
    print(f"targets: teacher logit per eval unit {used:.3g} x label temperature {a_.label_temp}")
    report(validate(net), "validation before training" + (" (the net given by --init)" if start else " (the net adds 0, so `net` = hand eval)"))
    best, best_state = 1e9, None
    t_run = time.time()
    side = np.random.default_rng(a_.seed + 999).integers(0, 2, len(a), dtype=np.int8) if a_.one_side else None
    for epoch in range(a_.epochs):
        perm = np.arange(2 * len(tr_idx), dtype=np.int32)      # the same order as np.random.permutation, in half the memory
        np.random.shuffle(perm)
        t0, tot = time.time(), 0.0
        for s in range(steps_per_epoch):
            sel = perm[s * a_.batch: (s + 1) * a_.batch]
            idx = tr_idx[sel // 2]
            p = torch.as_tensor(sel % 2 if side is None else side[idx], device=dev).long()
            flip = int(np.random.randint(8 if can_transpose else 4))
            x, sc, z, ev, sd, te, _ = batch(idx, p, flip)
            if a_.label == "score":
                te = torch.where(leaf_t[torch.as_tensor(idx, device=dev)], te, sd)
            teach = torch.sigmoid(teach_scale * te.clamp(-1e6, 1e6))
            if a_.td > 0:
                # The teacher's verdict a few turns later says more about this position than the verdict now: it saw further and knows how the game went.
                jdx = np.minimum(idx + a_.td_steps, len(a) - 1)
                ok = torch.as_tensor((idx + a_.td_steps < len(a)) & (game[jdx] == game[idx]), device=dev)
                te2 = torch.where(p == 0, torch.as_tensor(a["t0"][jdx], device=dev), torch.as_tensor(a["t1"][jdx], device=dev)).float()
                teach = (1 - a_.td) * teach + a_.td * torch.where(ok, torch.sigmoid(teach_scale * te2.clamp(-1e6, 1e6)), z)
            lam = a_.lam * (1.0 - leaf_t[torch.as_tensor(idx, device=dev)].float())      # a tree sample has no result of its own: the teacher alone
            target = lam * z + (1 - lam) * teach
            logit = a_eval * ev.clamp(-1e6, 1e6) + net(x, sc)
            loss = bce(logit, target) if a_.loss_exp <= 0 else (torch.sigmoid(logit) - target).abs().pow(a_.loss_exp).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach())
            done = epoch * steps_per_epoch + s + 1
            if done % 1000 == 0:
                el = time.time() - t_run
                print(f"  step {done}/{a_.epochs * steps_per_epoch}: {el / 60:.0f} min so far, about {el / done * (a_.epochs * steps_per_epoch - done) / 60:.0f} min to go, memory {rss_mb()[0]} MB")
        res = validate(net)
        print(f"epoch {epoch + 1}/{a_.epochs}: train loss {tot / steps_per_epoch:.4f}, validation log-loss vs result: net {res['net'][0]:.4f} "
              f"(hand eval {res['hand eval'][0]:.4f}), {time.time() - t0:.0f} s, memory {rss_mb()[0]} MB (peak {rss_mb()[1]})")
        if res["net"][0] < best or a_.keep == "last":
            kept = epoch + 1
            best, best_state = res["net"][0], {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.coalesce()
    print(f"kept the net of epoch {kept} of {a_.epochs} (--keep {a_.keep})")
    report(validate(net), "validation, kept epoch")

    # What the engine will do to the first layer (nn.rs `quantize`): round it to 16 bits with a scale that keeps the 2 * cells largest weights of
    # a unit from overflowing. Large weights mean a coarse scale and so a noisier net.
    with torch.no_grad():
        w1 = first_layer(net).abs().cpu().double()
        bound = w1.topk(min(2 * n + near_inputs(a_.near) // NEAR_CLASSES, w1.shape[1]), dim=1).values.sum(1).max().clamp(min=1e-6)
        scale = min(32000.0 / float(bound), 4096.0)
        g = (net.l2.weight.view(net.nb, net.h2, -1).abs() * net.l3.weight.abs()[:, :, None]).sum(1).cpu().double().max(0).values    # the worst bucket
        noise = float(((g * math.sqrt(1 / 12) * math.sqrt(n) / scale) ** 2).sum().sqrt())
        if net.linear:
            noise = math.sqrt(noise ** 2 + (math.sqrt(1 / 12) * math.sqrt(n) / scale) ** 2)
    print(f"engine rounding of the first layer: largest weight {float(w1.max()):.2f}, scale {scale:.0f}, worst-case output noise about {noise:.4f} logits (1 sigma; "
          f"measured on real positions it is about a tenth of that)")

    os.makedirs(a_.out, exist_ok=True)
    export(net, a_, w, h, nin, a_eval, originals, va_idx, dev, batch, scale)


def export(net, args, w, h, nin, a_eval, originals, va_idx, dev, batch, w1_scale):
    sd = {k: v.detach().cpu().double().numpy().astype("<f4") for k, v in net.state_dict().items()}
    path = f"{args.out}/nn_{w}x{h}.bin"
    nb, h1, h2 = net.nb, args.hidden, args.hidden2
    with open(path, "wb") as f:
        bands = parse_bands(args.bands)
        new = nb > 1 or net.linear or bool(bands) or args.canon or args.near > 0
        f.write(struct.pack("<4sHHHHHHf", MAGIC2 if new else MAGIC, w, h, h1, h2, args.groups, N_SCALARS_2 if args.features == 2 else N_SCALARS, 1.0 / a_eval))
        if new:
            flags = int(net.linear) + 2 * net.contact + (args.near << 8) + (0x0800 if args.canon else 0) + (0x0080 if args.canon == 2 else 0) + (0x1000 if net.lead else 0) + (0x8000 if net.sealed else 0) + (0x4000 + (0x2000 if bands[0] == "dist" else 0) if bands else 0)
            f.write(struct.pack("<HH", nb, flags))          # flags: bit 0 the linear path, bit 15 the sealed split, bit 14 the territory bands (bit 13: dist, else margin), bit 11 --canon, bit 7 --canon-diag, bits 8-10 --near, bits 1-6 the contact distance
            f.write(struct.pack(f"<{net.edges.numel()}H", *[int(e) for e in net.edges.tolist()]))
            if bands:
                f.write(struct.pack("<h", bands[1]))
        f.write(sd["l1.bias"].tobytes())
        f.write(np.ascontiguousarray(sd["ls.weight"].T).tobytes())     # [scalar][h1]
        first = torch.cat([net.l1.weight, net.lin.weight]) if net.linear else net.l1.weight
        f.write(np.ascontiguousarray(first.detach().cpu().double().numpy().astype("<f4").T).tobytes())     # [feature][h1 (+ nb with the linear path)]
        if net.linear:
            f.write(np.ascontiguousarray(sd["lins.weight"].T).tobytes())                                   # [scalar][bucket]
        f.write(sd["l2.bias"].tobytes())                                                                   # [bucket][h2]
        f.write(np.ascontiguousarray(sd["l2.weight"].reshape(nb, h2, h1).transpose(0, 2, 1)).tobytes())  # [bucket][h1][h2]
        f.write(sd["l3.weight"].reshape(-1).tobytes())                 # [bucket][h2]
        f.write(sd["l3.bias"].reshape(-1).tobytes())                   # [bucket]
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.2f} MB)")

    # Test positions: records whose body cells account for both bodies (stacked segments hide cells), with the net's output (no mirroring).
    n = w * h
    c = originals["cells"]
    ok = ((c >> 8 & 3) == 1).sum(1) == originals["len0"]
    ok &= ((c >> 8 & 3) == 2).sum(1) == originals["len1"]
    ok &= ((c & 0xFFF) == 1).sum(1) == originals["nfood"]
    ok &= (originals["len0"] > 1) & (originals["len1"] > 1)
    good = np.flatnonzero(ok)
    at = good[np.linspace(0, len(good) - 1, min(64, len(good))).astype(int)] if len(good) else np.arange(0)     # spread over all the validation games
    pick = va_idx[at]
    # The engine rounds the first layer to 16 bits (nn.rs `quantize`), so the expected outputs are those of the rounded net: the test then differs
    # only by float rounding, and a net with large weights (coarse rounding) cannot trip it.
    qnet = copy.deepcopy(net).eval()
    with torch.no_grad():
        qnet.l1.weight.copy_((qnet.l1.weight * w1_scale).round() / w1_scale)
        if qnet.linear:
            qnet.lin.weight.copy_((qnet.lin.weight * w1_scale).round() / w1_scale)
        out = []
        for pv in (0, 1):
            p = torch.full((len(pick),), pv, device=dev, dtype=torch.long)
            x, sc, *_ = batch(pick, p, 0)
            out.append(qnet(x, sc).cpu().numpy())
    dt = rec_dtype(n)
    with open(f"{args.out}/nn_{w}x{h}.test", "wb") as f:
        for pv in (0, 1):
            for i, rec in enumerate(at):
                f.write(struct.pack("<Bf", pv, float(out[pv][i])))
                f.write(originals[rec: rec + 1].tobytes())
    json.dump({"board": f"{w}x{h}", "canon": args.canon, "near": args.near, "buckets": nb, "contact": net.contact, "lead": net.lead, "sealed": net.sealed, "bands": args.bands, "linear": net.linear, "hidden": args.hidden, "hidden2": args.hidden2, "groups": args.groups, "features": args.features, "eval_per_logit": 1.0 / a_eval,
               "test_positions": int(len(pick))}, open(f"{args.out}/nn_{w}x{h}.json", "w"))


if __name__ == "__main__":
    main()
