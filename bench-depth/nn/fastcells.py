"""Faster training on a CPU: compiles fastcells.c (with the machine's C compiler, at run time) and wraps it for train.py. A position goes to the
net as the list of its active inputs (`Sparse`) instead of a dense vector, and `first_layer` is the net's first layer over such lists, with its
gradient. `load()` returns None where there is no compiler; train.py then builds dense inputs as before."""
import ctypes, os, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

PARTS = 4       # a batch is cut in this many parts, on every machine (the backward sums depend on the cut, so it must not follow the core count)
POINTER, I64 = ctypes.c_void_p, ctypes.c_int64


def pointer(array):
    return array.ctypes.data_as(POINTER)


def compile_library():
    compiler = shutil.which(os.environ.get("CC") or "cc") or shutil.which("gcc")
    if not compiler:
        return None
    out = os.path.join(tempfile.mkdtemp(prefix="fastcells-"), "fastcells.so")
    source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fastcells.c")
    done = subprocess.run([compiler, "-O3", "-march=native", "-shared", "-fPIC", "-o", out, source], capture_output=True, text=True)
    if done.returncode != 0:
        print(f"fastcells.c did not compile:\n{done.stderr[:2000]}", file=sys.stderr)
        return None
    return ctypes.CDLL(out)


class Sparse:
    """The active inputs of a batch: idx [B][cap], of which the first len[b] of row b count."""

    def __init__(self, idx, length, fast):
        self.idx, self.len, self.fast = idx, length, fast


class Fast:
    def __init__(self, lib, records, w, h, groups_planes, near=0):
        """`records` are train.py's packed records (a structured array; its `cells` field is read in place)."""
        self.lib, self.records, self.n, self.w, self.h = lib, records, w * h, w, h
        self.stride = records.dtype.itemsize
        self.cells = records.ctypes.data + records.dtype.fields["cells"][1]
        self.off = np.full(18, -1, np.int32)
        for rank, plane in enumerate(groups_planes):
            self.off[plane] = rank * self.n
        self.near, self.near_base = near, len(groups_planes) * self.n       # train.py --near: its inputs come after the board's
        # The mirror images of train.py `build`, as "which source cell": bit 0 left-right, bit 1 up-down, bit 2 the diagonal (square boards).
        grid = np.arange(self.n, dtype=np.int32).reshape(h, w)
        self.perm = np.zeros((8, self.n), np.int32)
        for v in range(8 if w == h else 4):
            g = grid
            if v & 1:
                g = g[:, ::-1]
            if v & 2:
                g = g[::-1, :]
            if v & 4:
                g = g.T
            self.perm[v] = g.reshape(-1)
        self.pool = ThreadPoolExecutor(min(PARTS, os.cpu_count() or 1))

    def each_part(self, size, work):
        cuts = [size * i // PARTS for i in range(PARTS + 1)]
        list(self.pool.map(lambda i: work(i, cuts[i], cuts[i + 1]), range(PARTS)))

    def features(self, rows, p, flip, canon=0):
        """The inputs of the records `rows` from the view `p` (0 or 1 per position), mirrored by `flip`; and per position my and the enemy's
        territory cells and head cells. With `canon` 1 each board is then mirrored so that my head is in the low-left quarter, with 2 also not above the diagonal (square boards)."""
        rows = np.ascontiguousarray(rows, np.int64)
        p = np.ascontiguousarray(p, np.int64)
        size, cap = len(rows), 2 * self.n + 2 * (2 * self.near + 1) ** 2
        idx = np.empty((size, cap), np.int32)
        length = np.empty(size, np.int32)
        info = np.empty((size, 4), np.int32)
        self.each_part(size, lambda i, b0, b1: self.lib.features(
            POINTER(self.cells), I64(self.stride), pointer(rows), pointer(p), I64(b0), I64(b1), I64(self.n), pointer(self.perm), I64(flip),
            pointer(self.off), pointer(idx), pointer(length), pointer(info),
            I64(canon), I64(self.w), I64(self.h), I64(cap), I64(self.near), I64(self.near_base)))
        return Sparse(idx, length, self), info

    def first_layer(self, weight, bias, x):
        return _First.apply(weight, bias, self, x)


class _First(torch.autograd.Function):
    """bias + weight @ dense(x), with `weight` [units][inputs] as nn.Linear has it."""

    @staticmethod
    def forward(ctx, weight, bias, fast, x):
        rows = np.ascontiguousarray(weight.detach().t().contiguous().numpy())      # [inputs][units]
        b = np.ascontiguousarray(bias.detach().numpy())
        size, cap, units = len(x.len), x.idx.shape[1], rows.shape[1]
        out = np.empty((size, units), np.float32)
        fast.each_part(size, lambda i, b0, b1: fast.lib.first_forward(
            pointer(rows), pointer(b), I64(units), pointer(x.idx), pointer(x.len), I64(cap), I64(b0), I64(b1), pointer(out)))
        ctx.fast, ctx.x, ctx.shape = fast, x, rows.shape
        return torch.from_numpy(out)

    @staticmethod
    def backward(ctx, grad):
        fast, x = ctx.fast, ctx.x
        g = np.ascontiguousarray(grad.detach().numpy(), np.float32)
        cap, units = x.idx.shape[1], ctx.shape[1]
        parts = [np.zeros(ctx.shape, np.float32) for _ in range(PARTS)]
        fast.each_part(len(x.len), lambda i, b0, b1: fast.lib.first_backward(
            pointer(g), I64(units), pointer(x.idx), pointer(x.len), I64(cap), I64(b0), I64(b1), pointer(parts[i])))
        total = parts[0]
        for part in parts[1:]:
            total += part
        return torch.from_numpy(total).t(), grad.sum(0), None, None


def load(records, w, h, planes, near=0):
    lib = compile_library()
    return Fast(lib, records, w, h, planes, near) if lib else None
