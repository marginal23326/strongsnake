#!/usr/bin/env python3
"""Trains the learned evaluation on positions from `harness gen` (bench-depth/harness/src/datagen.rs; the nn-data workflow makes them).

    python3 nn/train.py --data nn_data --board 11x11 --out nn/weights/<tag>     (see --help; the defaults are the recipe in use)

What the net is. It is the engine's whole static eval on its board: the logit that the snake "me" wins, which the engine scales to eval units
(`crates/snake-ai/src/nn.rs`). The scale comes from `a`, the hand eval alone fitted once as a logistic predictor (or --unit-from). The net is
an NNUE-style one: sparse one-hot
cell features -> `--hidden` units (clipped to 0..1) -> 32 -> 1, plus a few dense numbers (lengths, health, territory sizes, ...).

Inputs (17 planes of w*h one-hot cells, from the point of view of "me"): my head, the enemy's; my body by turns until each segment frees its
cell (1, 2, 3-4, 5-7, 8-12, 13+, heads excluded), the same for the enemy; food; the cells of my / the enemy's Voronoi territory, as the eval
computes it. nn.rs and fastcells.c define the same features a second and third time.
Targets: the game result (win 1, draw 0.5, loss 0) mixed with the squashed score of the deeper `teacher` search that the data holds:
    target = lam * result + (1 - lam) * sigmoid(a_t * teacher_score).
Each position is used from both snakes' points of view, with random mirror images of the board (and by default mirrored again into one orientation, --canon). Games, not positions, are split into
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
N_SCALARS = 12
H2 = 32                                 # units of the second layer
GROUPS = 15                             # written into the file header: all 17 planes
UNIT_SCALE = 65300.0                    # 20 territory cells (the eval's unit is 3265)
BODY_EDGES = [2, 3, 5, 8, 13]           # ttl 1 | 2 | 3-4 | 5-7 | 8-12 | 13+
# --near R: the (2R+1) x (2R+1) cells around my head and around the enemy's, as inputs of their own, numbered by their place relative to that head.
# What is in such a cell: 0-5 my body by its bucket, 6-11 the enemy's, 12 food, 13 the other head, 14 off the board. nn.rs builds the same list.
NEAR_CLASSES = 15


def near_inputs(near):
    return 2 * NEAR_CLASSES * (2 * near + 1) ** 2 if near else 0
MAGIC = b"SNN1"                         # one set of dense layers, no linear path
MAGIC2 = b"SNN2"                        # output buckets, --canon, --near (see nn.rs for the layout)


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


def read_records(path, dt, base):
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


def count_records(path, itemsize):
    """Records in a data file, without reading it: a .gz file (one member) ends with its unpacked size."""
    if not path.endswith(".gz"):
        return os.path.getsize(path) // itemsize
    with open(path, "rb") as f:
        f.seek(-4, os.SEEK_END)
        return int.from_bytes(f.read(4), "little") // itemsize


def load(paths, w, h, val_every, tree_keep=1.0, seed=1, subsample=1.0, max_pos=0, root="", counts=None, thin=1.0):
    """All the positions of the files (kept as `mem_dtype`: the cells packed), the number of the game each belongs to, and the records as they are
    in the files of the validation positions only (the test file needs those; in the order of the positions). A game's own records come first
    (the turn goes up), then its tree samples (flag bit 1; see datagen.rs), which belong to the same game.
    A position that an earlier file (or this one) already holds is dropped: the same seed gives the same game, so data runs of the same engine and
    depth can repeat each other.
    With `subsample` < 1, each game (its records and its tree samples together) is kept with that probability, before anything else is thinned.
    With `thin` < 1, each position is kept with that probability, on its own: as much data as `subsample` of the same value, but from all games.
    With `tree_keep` < 1, each tree sample is kept with that probability (the draws come from one stream over the positions in file order).
    With `max_pos`, only the first that many positions are used (score.py).
    `counts`, if given, gets for every data folder [positions read, duplicates among them, positions kept].
    The files are thinned and packed one by one, so that the whole data never exists twice in memory."""
    n = w * h
    dt = rec_dtype(n)
    assert dt.itemsize == HEADER + 2 * n
    rng = np.random.default_rng(seed + 12345)
    rng_games = np.random.default_rng(seed + 54321)
    rng_thin = np.random.default_rng(seed + 24680)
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
    seen = Seen(n)
    counts = {} if counts is None else counts               # data folder -> [positions, duplicates, kept]
    for path in paths:
        a, gid, base = read_records(path, dt, base)
        mask = seen.new(a)
        c = counts.setdefault(data_name(path, root), [0, 0, 0])
        c[0] += len(a)
        c[1] += len(a) - int(mask.sum())
        if not mask.all():
            a, gid = a[mask], gid[mask]
        a, gid = pick_games(a, gid)
        if thin < 1.0:
            keep = rng_thin.random(len(a)) < thin
            a, gid = a[keep], gid[keep]
        if tree_keep < 1.0:
            keep = ((a["flags"] & 2) == 0) | (rng.random(len(a)) < tree_keep)
            a, gid = a[keep], gid[keep]
        c[2] += len(a)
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
    dups, out_of = sum(c[1] for c in counts.values()), sum(c[0] for c in counts.values())
    print(f"duplicates: {dups} of {out_of} positions read were already there and are dropped. Per data folder: "
          + ", ".join(f"{k} {c[1]}/{c[0]}" for k, c in counts.items()))
    if max_pos and len(a) > max_pos:
        a, game = a[:max_pos], game[:max_pos]
        originals = originals[: int(np.count_nonzero((game % val_every == 0) & ((a["flags"] & 2) == 0)))]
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


def build_sparse(fast, rows, p, f, flip, w, h, with_dist, canon):
    """What `build` gives for the records `rows`, with x as the list of active inputs (fastcells.py)."""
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


def build(cells, p, f, flip, w, h, with_dist=False, canon=0, near=0):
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
    planes += [content == 1, terr == me_id, terr == en_id]
    x = torch.stack(planes, 1).float().reshape(B, -1)
    if near:
        x = torch.cat([x, build_near(planes, near, w, h)], 1)
    my_t = (terr == me_id).sum(1).float()
    en_t = (terr == en_id).sum(1).float()
    sc = dense_numbers(p0, f, my_len, en_len, my_t, en_t, n)
    if with_dist:       # only the bucket choice reads this last column (Net slices it off)
        xs = (torch.arange(n, device=c.device) % w).float()
        ys = (torch.arange(n, device=c.device) // w).float()
        hm, he = planes[0].float(), planes[1].float()
        dist = ((hm * xs).sum(1) - (he * xs).sum(1)).abs() + ((hm * ys).sum(1) - (he * ys).sum(1)).abs()
        sc = torch.cat([sc, dist[:, None]], 1)
    return x, sc


class Net(nn.Module):
    """Sparse cells and dense numbers -> h1 clipped units (shared) -> H2 clipped units -> 1. With `edges` (the game phase: the total length of
    the two snakes, cut at these values) there is one set of the two upper layers per phase bucket, and the phase picks the set, as Stockfish's
    layer stacks do by piece count. With `square` (--square) the two upper layers get every clipped number and its square."""

    def __init__(self, nin, h1, edges=(), contact=0, square=False):
        super().__init__()
        self.contact = contact
        self.square = square
        wide = 2 if square else 1
        self.nb = (len(edges) + 1) * (2 if contact else 1)
        self.register_buffer("edges", torch.tensor(list(edges), dtype=torch.float32))
        self.l1 = nn.Linear(nin, h1)
        self.ls = nn.Linear(N_SCALARS, h1, bias=False)
        self.l2 = nn.Linear(wide * h1, self.nb * H2)
        self.l3 = nn.Linear(wide * H2, self.nb)                    # weight[bucket][H2], bias[bucket]
        nn.init.constant_(self.l1.bias, 0.5)
        nn.init.zeros_(self.l3.weight)
        nn.init.zeros_(self.l3.bias)

    def bucket(self, sc):
        """Bucket of each position: the number of edges the total length is at or above (sc[:, 0] and sc[:, 1] are the lengths over 50); with
        `contact`, twice that, plus one when the heads are at most that many steps apart (the column of sc after the numbers)."""
        total = ((sc[:, 0] + sc[:, 1]) * 50.0).round()
        bk = (total[:, None] >= self.edges[None, :]).sum(1)
        if self.contact:
            bk = bk * 2 + (sc[:, N_SCALARS].round() <= self.contact).long()
        return bk

    def forward(self, x, sc):
        bk = self.bucket(sc)[:, None] if self.nb > 1 else None
        sc = sc[:, :N_SCALARS]
        first = x.fast.first_layer(self.l1.weight, self.l1.bias, x) if isinstance(x, fastcells.Sparse) else F.linear(x, self.l1.weight, self.l1.bias)
        a1 = (first + self.ls(sc)).clamp(0, 1)
        if self.square:
            a1 = torch.cat([a1, a1 * a1], 1)
        a2 = self.l2(a1).clamp(0, 1).view(-1, self.nb, H2)
        if self.square:
            a2 = torch.cat([a2, a2 * a2], 2)
        if self.nb == 1:
            return self.l3(a2.squeeze(1)).squeeze(-1)
        return ((a2 * self.l3.weight).sum(2) + self.l3.bias).gather(1, bk).squeeze(1)


def read_net(path):
    """A net file written by `export`, as the numbers and arrays that --init and score.py put into a Net."""
    raw = open(path, "rb").read()
    magic, w, h, h1, h2, groups, scalars, per_logit = struct.unpack_from("<4sHHHHHHf", raw)
    at, nb, flags = 20, 1, 0
    if magic == MAGIC2:
        nb, flags = struct.unpack_from("<HH", raw, at)
        at += 4
    assert magic in (MAGIC, MAGIC2) and groups == GROUPS and scalars == N_SCALARS and h2 == H2 and not flags & ~0x3FFE, f"{path}: uses an option that was removed"
    canon = (2 if flags & 0x0080 else 1) if flags & 0x0800 else 0
    contact, near = (flags & 0x007F) >> 1, (flags >> 8) & 7
    wide = 2 if flags & 0x2000 else 1
    edges = list(struct.unpack_from(f"<{nb // (2 if contact else 1) - 1}H", raw, at))
    at += 2 * len(edges)

    def take(*shape):
        nonlocal at
        count = int(np.prod(shape))
        out = np.frombuffer(raw, "<f4", count, at).reshape(shape)
        at += 4 * count
        return out.copy()

    net = {"canon": canon, "board": (w, h), "h1": h1, "contact": contact, "near": near, "edges": edges, "a_eval": 1.0 / per_logit,
           "no_hand": bool(flags & 0x1000), "square": wide == 2}
    net["l1.bias"] = take(h1)
    net["ls.weight"] = take(N_SCALARS, h1).T
    net["l1.weight"] = take(N_PLANES * w * h + near_inputs(near), h1).T
    net["l2.bias"] = take(nb * H2)
    net["l2.weight"] = take(nb, wide * h1, H2).transpose(0, 2, 1).reshape(nb * H2, wide * h1)
    net["l3.weight"] = take(nb, wide * H2)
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
    ap.add_argument("--out", required=True, help="directory for the net: nn/weights/<tag> makes it the engine variant nn@<tag>")
    ap.add_argument("--hidden", type=int, default=64, help="units of the first layer (a multiple of 8; the cost per leaf grows with it)")
    ap.add_argument("--buckets", type=int, default=4, help="phase buckets, each with its own two upper layers; the edges are quantiles of the total length of the two snakes (1 = one set; 4 won against 2, 8 and 16)")
    ap.add_argument("--contact", type=int, default=2, help="also split every bucket by whether the heads are at most this many steps apart (0 = no split; doubles the buckets; 2 won against 4 and 6)")
    ap.add_argument("--canon", action=argparse.BooleanOptionalAction, default=True, help="mirror every position so that my head is in the low-left quarter of the board; the net learns one orientation instead of four (the engine does the same, at no cost per position)")
    ap.add_argument("--canon-diag", action="store_true", help="--canon, and on a square board also mirror across the diagonal so that my head is not above it: one orientation of eight (on other boards the same as --canon)")
    ap.add_argument("--near", type=int, default=0, help="R > 0: the (2R+1) x (2R+1) cells around each head are inputs of their own too, numbered by where they are relative to the head, so that what lies next to a head is learned once and not once per square of the board (1 to 5; costs a little time per evaluation)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-3, help="peak learning rate of the one-cycle schedule (1e-3 won over 2e-3 by 6 Elo on two seeds; 5e-4 and 4e-3 lost)")
    ap.add_argument("--lam", type=float, default=0.1, help="weight of the game result against the teacher score in the target (with --label-temp 0.5: 0.1 won; 0.05 about equal, 0.0 lost 5, 0.2 lost 14, 0.35 lost 31)")
    ap.add_argument("--label-temp", type=float, default=0.5,
                    help="multiplies the logit scale of the teacher's score before it becomes a target: above 1 the teacher's labels are sharper (closer to 0 or 1), below 1 softer (0.5 won: 1.5 lost 41 Elo, 0.8 won 20, 0.65 won 27, 0.4 won 26, 0.3 won 5)")
    ap.add_argument("--subsample", type=float, default=1.0, help="keep this fraction of the games, chosen at random from all the files (1 = all). Memory is about 0.2 KB per position (a 16 GB runner holds about 70 million) and the time is in proportion to the positions")
    ap.add_argument("--thin", type=float, default=1.0, help="a measurement for data efficiency: keep this share of the positions, picked one by one (--subsample picks whole games)")
    ap.add_argument("--tree-keep", type=float, default=0.5,
                    help="use only this random share of the tree samples (0.1 = a tenth): they are a share of the data that changes how the net is spent, so it has to be tuned (0.5 won; 0.25 and 1.0 about equal; no effect on data without tree samples)")
    ap.add_argument("--one-side", action="store_true", help="a measurement for data efficiency: use the label of only one snake of each position (a fixed one, at random), at the same number of training steps")
    ap.add_argument("--label", default="teacher", choices=["teacher", "score"], help="a measurement for data efficiency: `score` takes the target of the game positions from the search the game was played with (free) instead of the deeper teacher; tree samples have only the teacher's")
    ap.add_argument("--val-every", type=int, default=25, help="every this many games, one goes to validation")
    ap.add_argument("--init", default="", help="start from the weights of an earlier net instead of from nothing: a tag (nn/weights/<tag>/nn_<board>.bin) or a file name, where {board} stands for the board. Its hidden size, buckets and eval scale are used. Give a lower --lr and fewer --epochs with it")
    ap.add_argument("--no-fast", action="store_true", help="build dense inputs in torch instead of using fastcells.c (same mathematics, several times slower)")
    ap.add_argument("--no-hand", action="store_true", help="no effect: every net is the whole eval now (kept so that old commands run)")
    ap.add_argument("--square", action="store_true", help="the two upper layers get the square of every clipped number beside the number itself (Stockfish's layers do); they cost a little more per evaluation")
    ap.add_argument("--unit-from", default="", help="where the output scale (eval units per logit) written into the net file comes from. By default the engine's net for this board (crates/snake-ai/nets): the eat reward is a fixed number of units, so its value only carries over between nets of one scale. A tag or a .bin file takes that net's scale; `fit` the one fitted on this data, which is also used for a board the engine has no net for. Training is unaffected")
    ap.add_argument("--certain", type=float, help="the most certain a teacher's score may make a target: its probability is cut off at this and at 1 minus this. Default 0.71 on 11x11, 0.75 on 9x9. The logit scale behind the probability is fitted on each data folder by itself, so this means the same whatever net labelled the data")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--muon", type=float, default=0.0, help="train the weight matrices with Muon at this peak learning rate (the biases stay with Adam at --lr). 0 = Adam for everything")
    ap.add_argument("--positions", type=int, default=0, help="sets --subsample so that about this many records are taken from the files (all if there are fewer). It counts before --tree-keep drops tree samples, so fewer positions than this are used. 0 = use --subsample")
    ap.add_argument("--steps", type=int, default=0, help="train for about this many optimiser steps: sets --epochs (a whole number, at least 1) from the data size, so that nets on data of different sizes get the same amount of training. 0 = use --epochs")
    a_ = ap.parse_args()
    if a_.certain is None:
        a_.certain = 0.75 if a_.board == "9x9" else 0.71
    assert 0.5 < a_.certain < 1, "--certain is a probability above 0.5 and below 1"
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
    if a_.positions:
        total = sum(count_records(p, rec_dtype(n).itemsize) for p in paths)
        a_.subsample = min(1.0, a_.positions / total)
        print(f"--positions {a_.positions}: the files hold {total}, --subsample {a_.subsample:.4f}")
    counts = {}
    a, game, originals = load(paths, w, h, a_.val_every, a_.tree_keep, a_.seed, a_.subsample, root=a_.data, counts=counts, thin=a_.thin)
    leaf = (a["flags"] & 2) != 0
    games = len(np.unique(game))
    print(f"{len(a)} positions from {len(paths)} files, {games} games, loaded in {time.time() - t0:.0f} s; device {dev}")
    print("memory after loading: %d MB, peak %d MB" % rss_mb(), flush=True)
    if leaf.any():
        print(f"{int(leaf.sum())} of the positions are tree samples: labelled by the teacher alone, never used for validation")
    is_val = (game % a_.val_every) == 0
    tr_idx, va_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val & ~leaf)
    tr_main = tr_idx[~leaf[tr_idx]]
    assert len(tr_main) > 0 and len(va_idx) > 0, "no game positions to fit the scales on and to validate with"
    leaf_t = torch.as_tensor(leaf, device=dev)
    cells = torch.as_tensor(a["cells"], device=dev)          # packed; `unpack_cells` per batch. Shares the memory of `a` on a CPU
    assert len(originals) == len(va_idx)
    assert 0 <= a_.near <= 5, "--near is 0 (off) to 5"
    nin = N_PLANES * n + near_inputs(a_.near)
    can_transpose = w == h

    fast = None
    if not a_.no_fast and dev == "cpu" and a_.hidden % 8 == 0:
        fast = fastcells.load(a, w, h, range(N_PLANES), a_.near)
    print(f"inputs: {'lists of active cells (fastcells.c)' if fast else 'dense, in torch'}")

    def batch(idx, p, flip):
        idx_t = torch.as_tensor(idx, device=dev)
        f = view(a, idx, dev)
        if fast:
            x, sc = build_sparse(fast, idx, p, f, flip, w, h, a_.contact > 0, a_.canon)
        else:
            x, sc = build(unpack_cells(cells[idx_t], f["len0"], f["len1"]), p, f, flip, w, h, a_.contact > 0, a_.canon, a_.near)
        sc[:, 10] = 0.0                     # where the hand eval was among the dense numbers; nn.rs does the same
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
        assert start["board"] == (w, h), "--init: that net is for another board"
        assert start["no_hand"], "--init: that net corrects the hand eval; a net is the whole eval now"
        a_.hidden, a_.contact = start["h1"], start["contact"]
        assert start["square"] == a_.square, "--init: a net trained with --square needs it here, and one trained without must not have it"
        assert start["canon"] == a_.canon, "--init: a net trained with --canon needs --canon here, and one trained without needs --no-canon"
        assert start["near"] in (0, a_.near), f"--init: that net was trained with --near {start['near']}"
        if start["near"] != a_.near:
            start["l1.weight"] = np.concatenate([start["l1.weight"], np.zeros((start["h1"], near_inputs(a_.near)), "<f4")], 1)
        edges, a_eval = start["edges"], start["a_eval"]          # its output is at its own scale
        a_.buckets = len(edges) + 1
        print(f"--init {a_.init}: continuing that net; logit per eval unit {a_eval:.3g}, lengths cut at {edges}")
    # The output scale of the net file, read now so that a wrong name fails before the training and not after it. Training does not use it.
    here = os.path.dirname(os.path.abspath(__file__))
    unit, source = None, a_.unit_from
    if not source:
        engine = os.path.join(here, "..", "..", "crates", "snake-ai", "nets", f"nn_{a_.board}.bin")
        source = engine if os.path.exists(engine) else "fit"
    if source != "fit":
        unit = read_net(source if source.endswith(".bin") else os.path.join(here, "weights", source, f"nn_{a_.board}.bin"))["a_eval"]
    assert 0 <= a_.contact < 64, "--contact is at most 63"
    assert (a_.buckets if a_.buckets > 1 else 1) * (2 if a_.contact else 1) <= 16, "the engine has room for 16 buckets"
    if a_.contact:
        print(f"--contact {a_.contact}: every bucket is split by heads at most {a_.contact} steps apart or not; {(len(edges) + 1) * 2} buckets")
    net = Net(nin, a_.hidden, edges, a_.contact, a_.square).to(dev)
    if start:
        with torch.no_grad():
            for key, value in start.items():
                if "." in key:
                    net.get_parameter(key).copy_(torch.from_numpy(np.ascontiguousarray(value)))
    if a_.muon:
        matrices = [p for p in net.parameters() if p.ndim == 2]
        opts = [torch.optim.Muon(matrices, lr=a_.muon, weight_decay=0.0), torch.optim.Adam([p for p in net.parameters() if p.ndim != 2], lr=a_.lr)]
    else:
        opts = [torch.optim.Adam(net.parameters(), lr=a_.lr)]
    steps_per_epoch = max(1, (2 * len(tr_idx)) // a_.batch)
    if a_.steps:
        a_.epochs = max(1, round(a_.steps / steps_per_epoch))
        print(f"--steps {a_.steps}: {a_.epochs} epochs of {steps_per_epoch} steps")
    scheds = [torch.optim.lr_scheduler.OneCycleLR(o, max_lr=o.defaults["lr"], total_steps=a_.epochs * steps_per_epoch, pct_start=0.1) for o in opts]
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
                    out = {"net": model(x, sc), "hand eval": base, "search score": a_search * sd.clamp(-1e6, 1e6),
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

    # The teacher's scores are in the units of whatever eval labelled them, and nets of different make are differently sure of themselves,
    # so every data folder gets the scale that fits its own results. `load` keeps the folders' positions together and in the order of `counts`.
    folder = np.repeat(np.arange(len(counts), dtype=np.int16), [c[2] for c in counts.values()])
    assert len(folder) == len(a)
    scales = []
    for k, name in enumerate(counts):
        mine = torch.as_tensor(folder[pr] == k, device=dev)
        scales.append(fit_scale(te[mine], z[mine]) if len(counts) > 1 else a_teach)
        print(f"targets: data folder {name}: teacher logit per eval unit {scales[-1]:.3g}")
    print(f"targets: x label temperature {a_.label_temp}, no more certain than {a_.certain}")
    teach_scale = torch.tensor(scales, dtype=torch.float32, device=dev) * a_.label_temp
    bound = math.log(a_.certain / (1 - a_.certain))
    folder = torch.as_tensor(folder, device=dev)
    report(validate(net), "validation before training" + (" (the net given by --init)" if start else " (the net outputs 0)"))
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
            scale_here = teach_scale[folder[torch.as_tensor(idx, device=dev)].long()]
            teach = torch.sigmoid((scale_here * te).clamp(-bound, bound))
            lam = a_.lam * (1.0 - leaf_t[torch.as_tensor(idx, device=dev)].float())      # a tree sample has no result of its own: the teacher alone
            target = lam * z + (1 - lam) * teach
            logit = net(x, sc)
            loss = bce(logit, target)
            net.zero_grad(set_to_none=True)
            loss.backward()
            for o in (*opts, *scheds):          # every optimiser steps before its schedule does
                o.step()
            tot += float(loss.detach())
            done = epoch * steps_per_epoch + s + 1
            if done % 1000 == 0:
                el = time.time() - t_run
                print(f"  step {done}/{a_.epochs * steps_per_epoch}: {el / 60:.0f} min so far, about {el / done * (a_.epochs * steps_per_epoch - done) / 60:.0f} min to go, memory {rss_mb()[0]} MB")
        res = validate(net)
        print(f"epoch {epoch + 1}/{a_.epochs}: train loss {tot / steps_per_epoch:.4f}, validation log-loss vs result: net {res['net'][0]:.4f} "
              f"(hand eval {res['hand eval'][0]:.4f}), {time.time() - t0:.0f} s, memory {rss_mb()[0]} MB (peak {rss_mb()[1]})")
        if res["net"][0] < best:
            kept = epoch + 1
            best, best_state = res["net"][0], {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    print(f"kept the net of epoch {kept} of {a_.epochs} (the lowest validation loss)")
    report(validate(net), "validation, kept epoch")

    # What the engine will do to the first layer (nn.rs `quantize`): round it to 16 bits with a scale that keeps the 2 * cells largest weights of
    # a unit from overflowing. Large weights mean a coarse scale and so a noisier net.
    with torch.no_grad():
        w1 = net.l1.weight.abs().cpu().double()
        bound = w1.topk(min(2 * n + near_inputs(a_.near) // NEAR_CLASSES, w1.shape[1]), dim=1).values.sum(1).max().clamp(min=1e-6)
        scale = min(32000.0 / float(bound), 4096.0)
        w2, w3 = net.l2.weight.view(net.nb, H2, -1).abs(), net.l3.weight.abs()
        if net.square:                  # a square's slope is at most 2
            w2, w3 = w2[..., :a_.hidden] + 2 * w2[..., a_.hidden:], w3[:, :H2] + 2 * w3[:, H2:]
        g = (w2 * w3[:, :, None]).sum(1).cpu().double().max(0).values    # the worst bucket
        noise = float(((g * math.sqrt(1 / 12) * math.sqrt(n) / scale) ** 2).sum().sqrt())
    print(f"engine rounding of the first layer: largest weight {float(w1.max()):.2f}, scale {scale:.0f}, worst-case output noise about {noise:.4f} logits (1 sigma; "
          f"measured on real positions it is about a tenth of that)")

    os.makedirs(a_.out, exist_ok=True)
    # How much went into this net; the bench summary prints it (run.py), so that nets are not compared without knowing it.
    data = {"positions": len(a), "read": sum(c[0] for c in counts.values()), "games": games, "tree_samples": int(leaf.sum()),
            "epochs": a_.epochs, "steps": a_.epochs * steps_per_epoch, "batch": a_.batch, "peak_mb": rss_mb()[1],
            "runs": {folder: c[2] for folder, c in counts.items()}}
    if unit is None:
        unit = a_eval
    else:
        print(f"--unit-from {a_.unit_from or 'the engine net'}: {1 / unit:.0f} eval units per logit (this data would have given {1 / a_eval:.0f})")
    export(net, a_, w, h, unit, originals, va_idx, dev, batch, scale, data)


def export(net, args, w, h, a_eval, originals, va_idx, dev, batch, w1_scale, data):
    sd = {k: v.detach().cpu().double().numpy().astype("<f4") for k, v in net.state_dict().items()}
    path = f"{args.out}/nn_{w}x{h}.bin"
    nb, h1 = net.nb, args.hidden
    with open(path, "wb") as f:
        f.write(struct.pack("<4sHHHHHHf", MAGIC2, w, h, h1, H2, GROUPS, N_SCALARS, 1.0 / a_eval))
        # flags: bits 1-6 the contact distance, bit 7 --canon-diag, bits 8-10 --near, bit 11 --canon, bit 12 always (nn.rs: the net is the whole
        # eval), bit 13 --square
        flags = 2 * net.contact + (args.near << 8) + (0x0800 if args.canon else 0) + (0x0080 if args.canon == 2 else 0) + 0x1000 + (0x2000 if args.square else 0)
        f.write(struct.pack("<HH", nb, flags))
        f.write(struct.pack(f"<{net.edges.numel()}H", *[int(e) for e in net.edges.tolist()]))
        f.write(sd["l1.bias"].tobytes())
        f.write(np.ascontiguousarray(sd["ls.weight"].T).tobytes())     # [scalar][h1]
        f.write(np.ascontiguousarray(sd["l1.weight"].T).tobytes())     # [feature][h1]
        f.write(sd["l2.bias"].tobytes())                                                                  # [bucket][H2]
        f.write(np.ascontiguousarray(sd["l2.weight"].reshape(nb, H2, -1).transpose(0, 2, 1)).tobytes())  # [bucket][h1][H2], with --square [2 h1]
        f.write(sd["l3.weight"].reshape(-1).tobytes())                 # [bucket][H2], with --square [2 H2]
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
    json.dump({"board": f"{w}x{h}", "canon": args.canon, "near": args.near, "buckets": nb, "contact": net.contact, "hidden": args.hidden,
               "eval_per_logit": 1.0 / a_eval, "test_positions": int(len(pick)),
               "data": data}, open(f"{args.out}/nn_{w}x{h}.json", "w"))

if __name__ == "__main__":
    main()
