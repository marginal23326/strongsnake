//! A learned correction to the static eval (train.py trains it; ../prepare.py puts this file into an engine copy as `src/nn.rs`).
//!
//! The net sees the position through sparse one-hot cell features and 12 dense numbers, and says by how much the hand-written eval is off in
//! terms of win probability (a logit); `delta` turns that into eval units. One net per board size, baked into the binary (`WEIGHTS`); a
//! board without a net gets 0, so the engine plays exactly as it did.
//!
//! The features are defined a second time in train.py (`build`, and fastcells.c): the three must stay in step. The test at the bottom feeds
//! positions that train.py wrote, with the outputs it computed, through the code below and compares.
//!
//! The first layer is the cost (rows of the weight matrix are summed per position, which is memory bound), so its weights are rounded to 16
//! bits when the file is loaded and summed in 16 bits, at a scale where even the largest possible number of active weights of a unit cannot
//! overflow. The files stay in f32. The territory planes, which hold most of the active cells, are summed 4 cells per row through tiles built
//! at load time (`with_tiles`); the sums are wrapping integer sums, so the order and grouping do not change them. The float parts keep their
//! order of operations, so a change here should not change any output bit:
//! `cargo test --release -p snake-ai-cand nn::tests::bench_forward -- --ignored --nocapture` (in bench-depth/cand after
//! `CAND=nn@<tag> python3 prepare.py`) times the net alone and prints a hash of its output bits.
//!
//! File layout (little endian): magic `SNN1`, u16 w, h, hidden1, hidden2, groups (15), scalars (12), f32 eval_per_logit; then f32 arrays
//! b1[h1], scalar_w[12][h1], w1[feature][h1], b2[nb][h2], w2[nb][h1][h2], w3[nb][h2], b3[nb]. `SNN1` has one bucket (nb = 1). With `--square`, w2 is [nb][2 h1][h2] and w3 [nb][2 h2].
//! `SNN2` has, between the header and the arrays, u16 nb, u16 flags and the u16 phase edges (nb / m - 1 of them, m = 2 with a contact
//! distance, else 1). Flags: bits 1-6 the contact distance (0 = none), bit 7 `--canon-diag`, bits 8-10 the radius R of `--near`, bit 11
//! `--canon`, bit 12 `--no-hand`, bit 13 `--square`. The other bits belonged to removed options and must be 0.
//!
//! Buckets: each has its own two upper layers. A position's bucket is the number of edges its total snake length is at or above; with a
//! contact distance, twice that, plus one when the heads are at most that many steps apart.
//! `--canon`: the net saw every position mirrored so that `me`'s head is in the low-left quarter (the middle row or column is not mirrored).
//! The first layer's table is built once per mirroring and the head picks the copy: no extra work per position, only memory.
//! `--canon-diag` (square boards): also across the diagonal, so that the head is not above it: eight copies.
//! `--near R`: the (2R+1) x (2R+1) cells around each head are inputs too, numbered by their place relative to that head; their rows of w1
//! come after the board's. The cells off the board are summed into one row per head square when the net is loaded.
use std::{arch::x86_64::*, cell::Cell, mem::MaybeUninit, sync::OnceLock};

use crate::{bitboard::BitBoard, config::AiConfig, grid::Grid, model::AgentState, voronoi::VoronoiResult};

/// The correction is never more than this many logits, whatever the scale of the hand eval. train.py has no limit, so this only guards against
/// wild outputs. (A limit of 100 territory cells, about 0.65 logits on 11x11, cost 15 Elo there.)
const NN_CAP_LOGITS: f32 = 2.0;
/// The same for a net that is the whole eval (train.py --no-hand): its output stands in for the hand eval, so it must reach near-certainty.
const PURE_CAP_LOGITS: f32 = 12.0;

/// The eat reward on a board with a net, in percent of the engine's: the net already values length, and the search adds the reward on top.
/// Benched with `t11fresh`: the best values differ a lot between the boards (+24 Elo on 11x11, +10 on 9x9 over 100 percent).
const EAT_PERCENT_11X11: i64 = 35;
const EAT_PERCENT_9X9: i64 = 160;

/// Dense numbers fed to the net.
const N_SCALARS: usize = 12;
/// Planes of w*h one-hot cells: 0 my head, 1 the enemy's, 2-7 my body by turns until the segment frees its cell, 8-13 the enemy's, 14 food,
/// 15 my territory, 16 the enemy's.
const N_PLANES: usize = 17;
const UNIT_SCALE: f32 = 65_300.0;
/// Turns until a body segment frees its cell: 1 | 2 | 3-4 | 5-7 | 8-12 | 13+ (bucket = number of edges <= ttl).
const BODY_EDGES: [i32; 5] = [2, 3, 5, 8, 13];
/// `BODY_EDGES.iter().filter(|&&e| e <= ttl).count()` for ttl 0..=13 (more than 13 is the same as 13).
const TTL_BUCKET: [u8; 14] = {
    let mut t = [0u8; 14];
    let mut ttl = 0;
    while ttl < 14 {
        let mut e = 0;
        while e < BODY_EDGES.len() {
            if BODY_EDGES[e] <= ttl as i32 {
                t[ttl] += 1;
            }
            e += 1;
        }
        ttl += 1;
    }
    t
};
const MAX_H1: usize = 512;
const MAX_H2: usize = 64;
const MAX_NB: usize = 16;
/// Room for the active features of one position (boards up to 400 cells).
const MAX_FEATS: usize = 1600;
/// The most body cells a --near net lists (both snakes on a 400 cell board).
const MAX_SEEN: usize = 512;
/// What a cell of a --near window holds: 0-5 my body by bucket, 6-11 the enemy's, 12 food, 13 the other head, 14 off the board (train.py `build_near`).
const NEAR_CLASSES: usize = 15;

/// (width, height, file) of every net the engine knows. Filled in by ../prepare.py.
const WEIGHTS: &[(i32, i32, &[u8])] = &[
    /*WEIGHTS*/
];

/// A table whose first element is on a 64-byte cache line: a row of the first layer is 128 bytes, and from an arbitrary address it
/// would touch three lines instead of two (and every vector load of it would be a split one).
struct Aligned<T> {
    data: Vec<T>,
    off: usize,
}

impl<T: Copy + Default> Aligned<T> {
    fn new(src: Vec<T>) -> Self {
        let pad = 64 / std::mem::size_of::<T>();
        let mut data = vec![T::default(); src.len() + pad];
        let off = (data.as_ptr().align_offset(64)).min(pad);
        data[off..off + src.len()].copy_from_slice(&src);
        data.truncate(off + src.len());
        Self { data, off }
    }
}

impl<T> std::ops::Deref for Aligned<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        &self.data[self.off..]
    }
}

struct Net {
    w: i32,
    h: i32,
    h1: usize,
    h2: usize,
    /// The total length at which each phase bucket after the first starts.
    edges: Vec<i32>,
    /// Heads at most this far apart (Manhattan) pick the odd bucket of their phase; 0 = no such split.
    contact: i32,
    eval_per_logit: f32,
    b1: Vec<f32>,
    scalar_w: Vec<f32>,
    /// `--canon` nets: `w1` holds one copy of this many rows per mirroring (bit 0 left-right, bit 1 up-down, bit 2 then across the diagonal);
    /// 0 for a net without.
    mirror_rows: usize,
    diag: bool,
    /// `--near`: the window radius (0 = off), the row where the windows' rows start, and the row of the summed off-board rows ([side][head cell]).
    near: usize,
    near_base: usize,
    wall_base: usize,
    /// For a mirroring, a head square and a cell, at [(mirror * n + head) * n + cell]: the cell's place in the window around that head
    /// ((dy + R) * (2R+1) + dx + R, after mirroring both), or `OUTSIDE`.
    window: Vec<u16>,
    /// The first layer's weights, [feature][h1], rounded to i16: weight = value / w1_scale.
    w1: Aligned<i16>,
    w1_scale: f32,
    /// Row of `w1` where the territory tiles start, and how many tiles (groups of 4 cells) a territory plane has (see `with_tiles`).
    tile_base: usize,
    tile_groups: usize,
    b2: Vec<f32>,
    w2: Aligned<f32>,
    w3: Vec<f32>,
    b3: Vec<f32>,
    /// The output is the whole eval, not a correction on the hand eval, which the net then does not get as an input either.
    pure: bool,
    /// `--square`: the upper layers get every clipped number and its square, so `w2` has `2 * h1` inputs and `w3` `2 * h2`.
    square: bool,
}

fn parse(bytes: &[u8]) -> Net {
    let new = &bytes[0..4] == b"SNN2";
    assert!(new || &bytes[0..4] == b"SNN1", "bad net file");
    let u16_at = |o: usize| u16::from_le_bytes([bytes[o], bytes[o + 1]]) as usize;
    let (w, h, h1, h2, groups, scalars) = (u16_at(4), u16_at(6), u16_at(8), u16_at(10), u16_at(12), u16_at(14));
    let flags = if new { u16_at(22) } else { 0 };
    assert!(groups == 15 && scalars == N_SCALARS && flags & !0x3FFE == 0, "net file uses an option that was removed");
    assert!(h1 % 8 == 0 && h1 <= MAX_H1 && h2 % 8 == 0 && h2 <= MAX_H2, "net file does not fit this engine");
    let eval_per_logit = f32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let (mut nb, mut contact, mut edges, mut at) = (1, 0, vec![], 20);
    if new {
        nb = u16_at(20);
        contact = ((flags & 0x007F) >> 1) as i32;
        let n_edges = nb / (if contact > 0 { 2 } else { 1 }) - 1;
        edges = (0..n_edges).map(|i| u16_at(24 + 2 * i) as i32).collect();
        at = 24 + 2 * n_edges;
    }
    let near = (flags >> 8) & 7;
    let canon = flags & 0x0800 != 0;
    let diag = canon && flags & 0x0080 != 0;
    let pure = flags & 0x1000 != 0;
    let square = flags & 0x2000 != 0;
    let wide = if square { 2 } else { 1 };
    assert!(near <= 5 && nb >= 1 && nb <= MAX_NB && (!diag || w == h), "net file does not fit this engine");
    let side_len = 2 * near + 1;
    let board_inputs = N_PLANES * w * h;
    let inputs = board_inputs + if near > 0 { 2 * NEAR_CLASSES * side_len * side_len } else { 0 };
    let mut take = |count: usize| {
        let v: Vec<f32> = bytes[at..at + 4 * count].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        at += 4 * count;
        v
    };
    let b1 = take(h1);
    let scalar_w = take(N_SCALARS * h1);
    let w1_f32 = take(inputs * h1);
    let (w1, w1_scale) = quantize(&w1_f32, h1, 2 * (w * h) + if near > 0 { 2 * side_len * side_len } else { 0 });
    // Everything that is built from the rows (tiles, wall sums) is built once per mirroring.
    let copies = if diag { 8 } else if canon { 4 } else { 1 };
    let (mut tables, mut tile_base, mut tile_groups, mut wall_base) = (Vec::new(), 0, 0, 0);
    for mirror in 0..copies {
        let plain = if mirror == 0 { w1.clone() } else { mirrored(&w1, h1, w, h, board_inputs, mirror) };
        let mut rows;
        (rows, tile_base, tile_groups) = with_tiles(plain, h1, w * h);
        if near > 0 {
            (rows, wall_base) = with_walls(rows, h1, w, h, board_inputs, near);
        }
        tables.extend(rows);
    }
    let mirror_rows = if canon { tables.len() / (copies * h1) } else { 0 };
    let b2 = take(nb * h2);
    let w2 = take(nb * h2 * wide * h1);
    let w3 = take(nb * wide * h2);
    let b3 = take(nb);
    assert_eq!(at, bytes.len(), "net file has the wrong size");
    Net { w: w as i32, h: h as i32, pure, square, h1, h2, edges, contact, eval_per_logit, b1, scalar_w, mirror_rows, diag, near, near_base: board_inputs, wall_base, window: window_table(w, h, near, copies), w1: Aligned::new(tables), w1_scale, tile_base, tile_groups, b2, w2: Aligned::new(w2), w3, b3 }
}

/// Where the square (x, y) is on the board mirrored by `mirror` (bit 0 left-right, bit 1 up-down, bit 2 then across the diagonal, which only
/// square boards use).
#[inline(always)]
fn oriented(x: usize, y: usize, w: usize, h: usize, mirror: usize) -> (usize, usize) {
    let x = if mirror & 1 != 0 { w - 1 - x } else { x };
    let y = if mirror & 2 != 0 { h - 1 - y } else { y };
    if mirror & 4 != 0 { (y, x) } else { (x, y) }
}

/// The rows of the first layer as they are read when the board is mirrored (see `oriented`): the row of a plane's cell
/// is the net's row for the same plane at the mirrored cell.
/// Only the first `board` rows are planes of board cells; the rows after them (the windows of --near) are copied as they are, and the caller
/// mirrors the offsets instead.
fn mirrored(w1: &[i16], stride: usize, w: usize, h: usize, board: usize, mirror: usize) -> Vec<i16> {
    let n = w * h;
    let mut out = w1.to_vec();
    for (f, row) in out.chunks_exact_mut(stride).take(board).enumerate() {
        let (plane, cell) = (f / n, f % n);
        let (x, y) = oriented(cell % w, cell / w, w, h, mirror);
        row.copy_from_slice(&w1[(plane * n + y * w + x) * stride..][..stride]);
    }
    out
}

/// Appends, for each window (mine, the enemy's) and each square its head can be on, the sum of the rows of the window's cells that are off the
/// board there, so that the walls cost one row per head. Returns the rows and the index of the first of these.
fn with_walls(mut w1: Vec<i16>, stride: usize, w: usize, h: usize, near_base: usize, near: usize) -> (Vec<i16>, usize) {
    let (n, side_len, r) = (w * h, 2 * near + 1, near as i32);
    let base = w1.len() / stride;
    w1.resize(w1.len() + 2 * n * stride, 0);
    for side in 0..2 {
        for head in 0..n {
            for dy in -r..=r {
                for dx in -r..=r {
                    let (x, y) = ((head % w) as i32 + dx, (head / w) as i32 + dy);
                    if x >= 0 && y >= 0 && x < w as i32 && y < h as i32 {
                        continue;
                    }
                    let f = near_base + (side * NEAR_CLASSES + 14) * side_len * side_len + (dy + r) as usize * side_len + (dx + r) as usize;
                    for j in 0..stride {
                        let row = (base + side * n + head) * stride + j;
                        w1[row] = w1[row].wrapping_add(w1[f * stride + j]);
                    }
                }
            }
        }
    }
    (w1, base)
}

const OUTSIDE: u16 = u16::MAX;

/// See `Net::window` (empty without --near).
fn window_table(w: usize, h: usize, near: usize, mirrors: usize) -> Vec<u16> {
    if near == 0 {
        return Vec::new();
    }
    let (n, r, side_len) = (w * h, near as i32, 2 * near + 1);
    let mut table = vec![OUTSIDE; mirrors * n * n];
    for mirror in 0..mirrors {
        let place = |c: usize| {
            let (x, y) = oriented(c % w, c / w, w, h, mirror);
            (x as i32, y as i32)
        };
        for head in 0..n {
            for cell in 0..n {
                let ((hx, hy), (x, y)) = (place(head), place(cell));
                let (dx, dy) = (x - hx, y - hy);
                if dx.abs() <= r && dy.abs() <= r {
                    table[(mirror * n + head) * n + cell] = ((dy + r) as usize * side_len + (dx + r) as usize) as u16;
                }
            }
        }
    }
    table
}

/// Appends the territory tiles to the first layer's rows. A territory plane (mine, theirs) is looked at 4 cells at a time: for every group of 4
/// cells and every pattern of them being set there is a row, the sum of the rows of those cells (a wrapping 16-bit sum, so the same as adding the
/// cells one by one). A position then needs one row per group instead of one per cell. Returns the rows, the index of the first tile
/// (2 planes x groups x 16 patterns, pattern 0 unused) and the number of groups.
fn with_tiles(mut w1: Vec<i16>, stride: usize, n: usize) -> (Vec<i16>, usize, usize) {
    let groups = n.div_ceil(4);
    let base = w1.len() / stride;
    w1.resize(w1.len() + 2 * groups * 16 * stride, 0);
    for (slot, plane) in [15usize, 16].into_iter().enumerate() {
        for g in 0..groups {
            for pattern in 1..16usize {
                let row = base + (slot * groups + g) * 16 + pattern;
                for bit in 0..4 {
                    let cell = 4 * g + bit;
                    if pattern >> bit & 1 == 1 && cell < n {
                        let f = plane * n + cell;
                        for j in 0..stride {
                            w1[row * stride + j] = w1[row * stride + j].wrapping_add(w1[f * stride + j]);
                        }
                    }
                }
            }
        }
    }
    (w1, base, groups)
}

/// The weights as i16 and the scale: no sum of `max_active` weights of one column (`stride` columns per feature) can leave the i16 range.
fn quantize(w: &[f32], stride: usize, max_active: usize) -> (Vec<i16>, f32) {
    let mut bound = 1e-6f32;
    for j in 0..stride {
        let mut col: Vec<f32> = w.iter().skip(j).step_by(stride).map(|x| x.abs()).collect();
        col.sort_by(|a, b| b.total_cmp(a));
        bound = bound.max(col.iter().take(max_active).sum());
    }
    let scale = (32000.0 / bound).min(4096.0);
    (w.iter().map(|x| (x * scale).round() as i16).collect(), scale)
}

static NETS: OnceLock<Vec<Net>> = OnceLock::new();

thread_local! {
    static HAND_ONLY: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` with the correction switched off on this thread, so `evaluate` is the hand eval alone (the data generator records that,
/// whichever engine plays: the net is trained as a correction to it).
pub fn hand_only<R>(f: impl FnOnce() -> R) -> R {
    let before = HAND_ONLY.with(|h| h.replace(true));
    let result = f();
    HAND_ONLY.with(|h| h.set(before));
    result
}

/// The first `len` elements of a buffer that has been written up to there.
///
/// # Safety
/// `buf[..len]` must be initialised.
#[inline(always)]
unsafe fn init<T>(buf: &[MaybeUninit<T>], len: usize) -> &[T] {
    unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const T, len) }
}

/// The same, mutable.
///
/// # Safety
/// `buf[..len]` must be initialised.
#[inline(always)]
unsafe fn init_mut<T>(buf: &mut [MaybeUninit<T>], len: usize) -> &mut [T] {
    unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut T, len) }
}

/// Starts a buffer of `src.len()` elements with a copy of `src` (the rest is left alone).
#[inline(always)]
fn start_with<'a, T: Copy>(buf: &'a mut [MaybeUninit<T>], src: &[T]) -> &'a mut [T] {
    for (d, s) in buf.iter_mut().zip(src) {
        d.write(*s);
    }
    // SAFETY: the first src.len() elements were just written.
    unsafe { init_mut(buf, src.len()) }
}

/// `hidden[..8 * K] += vals[i] * w2[i * h2 + c..]` for every unit i set in `live` (bit i), with the outputs kept in K registers. (The engine only
/// builds with AVX2, see voronoi.rs.)
///
/// # Safety
/// `hidden` and every row `w2 + i * h2` must hold 8 * K floats, and `vals[i]` must be written for every bit of `live`.
#[inline(always)]
unsafe fn dense_block<const K: usize>(hidden: *mut f32, w2: *const f32, h2: usize, vals: *const f32, live: &[u64]) {
    unsafe {
        let mut o = [_mm256_setzero_ps(); K];
        for k in 0..K {
            o[k] = _mm256_loadu_ps(hidden.add(8 * k));
        }
        for (word, &bits) in live.iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                let i = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let a = _mm256_set1_ps(*vals.add(i));
                for k in 0..K {
                    o[k] = _mm256_add_ps(o[k], _mm256_mul_ps(a, _mm256_loadu_ps(w2.add(i * h2 + 8 * k))));
                }
            }
        }
        for k in 0..K {
            _mm256_storeu_ps(hidden.add(8 * k), o[k]);
        }
    }
}

/// Sums the rows `feats` of `w1` (each `stride` long) into `out`, a block of columns at a time so that the sums stay in registers while every row
/// is read once. The sums are 16-bit wrapping adds, so the order does not matter and the result is the one a row-by-row sum gives.
///
/// # Safety
/// Every feature must be a row of `w1`: `(f + 1) * stride <= w1.len()`.
#[inline(always)]
unsafe fn sum_rows(w1: &[i16], feats: &[u16], stride: usize, out: &mut [MaybeUninit<i16>]) {
    #[inline(always)]
    unsafe fn block<const L: usize>(w1: &[i16], feats: &[u16], stride: usize, c: usize, out: &mut [MaybeUninit<i16>]) {
        let mut a = [0i16; L];
        for &f in feats {
            debug_assert!((f as usize + 1) * stride <= w1.len());
            // SAFETY: the caller's promise, and c + L <= stride.
            let row = unsafe { &*(w1.as_ptr().add(f as usize * stride + c) as *const [i16; L]) };
            for l in 0..L {
                a[l] = a[l].wrapping_add(row[l]);
            }
        }
        for l in 0..L {
            out[c + l].write(a[l]);
        }
    }
    let mut c = 0;
    // SAFETY: passed on from the caller; a block never leaves the row.
    unsafe {
        while c + 64 <= stride {
            block::<64>(w1, feats, stride, c, out);
            c += 64;
        }
        while c + 8 <= stride {
            block::<8>(w1, feats, stride, c, out);
            c += 8;
        }
    }
}

impl Net {
    /// The net's output (a logit correction) for `me` against `enemy`; `hand` is the static score the engine computed.
    #[allow(clippy::too_many_arguments)]
    fn forward<const W: usize, const N: usize>(
        &self, grid: &Grid<W, N>, me: &AgentState, enemy: &AgentState, v: &VoronoiResult, mine: &BitBoard<W, N>, theirs: &BitBoard<W, N>, hand: i32,
    ) -> f32 {
        let (h1, n) = (self.h1, (self.w * self.h) as usize);
        // The active features (rows of w1) are listed first and summed afterwards.
        let mut feats = [MaybeUninit::<u16>::uninit(); MAX_FEATS];
        let mut nf = 0usize;
        let mut add = |plane: usize, cell: usize| {
            feats[nf].write((plane * n + cell) as u16);
            nf += 1;
        };
        let cell_of = |p: snake_domain::Point| (p.y * self.w + p.x) as usize;
        add(0, cell_of(me.body.head()));
        add(1, cell_of(enemy.body.head()));
        // For --near: the body and food cells listed below, each with its class.
        let mut seen = [MaybeUninit::<(u16, u16)>::uninit(); MAX_SEEN];
        let mut ns = 0usize;
        // Bodies from the tail up, so where segments are stacked the one that frees the cell last is the one that counts.
        for (snake, base) in [(me, 2usize), (enemy, 8usize)] {
            let len = snake.body.len();
            let mut prev = usize::MAX;
            for k in (1..len).rev() {
                let cell = cell_of(snake.body.get(k));
                // Stacked segments are next to each other, so the one before is the only one to look at.
                if cell == prev {
                    continue;
                }
                prev = cell;
                let ttl = (len - k) as i32;
                let bucket = TTL_BUCKET[ttl.min(13) as usize] as usize;
                add(base + bucket, cell);
                if self.near > 0 {
                    seen[ns].write((cell as u16, (base - 2 + bucket) as u16));
                    ns += 1;
                }
            }
        }
        for (i, &word) in grid.food.words.iter().enumerate().take(n.div_ceil(64)) {
            let mut word = word;
            while word != 0 {
                add(14, i * 64 + word.trailing_zeros() as usize);
                word &= word - 1;
            }
        }
        // Territory, a tile of 4 cells at a time: only the tiles with a cell set are visited.
        for (slot, bits) in [(0usize, mine), (1, theirs)] {
            let first = self.tile_base + slot * self.tile_groups * 16;
            for (i, &word) in bits.words.iter().enumerate().take(n.div_ceil(64)) {
                let mut any = (word | word >> 1 | word >> 2 | word >> 3) & 0x1111_1111_1111_1111;
                while any != 0 {
                    let at = any.trailing_zeros();
                    any &= any - 1;
                    let pattern = ((word >> at) & 0xF) as usize;
                    feats[nf].write((first + (i * 16 + at as usize / 4) * 16 + pattern) as u16);
                    nf += 1;
                }
            }
        }
        let mirror = if self.mirror_rows == 0 {
            0
        } else {
            let head = me.body.head();
            let (fx, fy) = (2 * head.x > self.w - 1, 2 * head.y > self.h - 1);
            let above = self.diag && (if fy { self.h - 1 - head.y } else { head.y }) > (if fx { self.w - 1 - head.x } else { head.x });
            fx as usize | (fy as usize) << 1 | (above as usize) << 2
        };
        if self.near > 0 {
            // SAFETY: seen[..ns] were written by the body loop.
            self.near_features(grid, me, enemy, mirror, unsafe { init(&seen, ns) }, &mut feats, &mut nf);
        }
        let mut rows = [MaybeUninit::<i16>::uninit(); MAX_H1];
        let table = if self.mirror_rows == 0 { &self.w1[..] } else { &self.w1[mirror * self.mirror_rows * h1..][..self.mirror_rows * h1] };
        // SAFETY: feats[..nf] were written by `add`, the territory loop and `near_features`, each a row of the table; sum_rows writes every
        // element of rows[..h1].
        let rows = unsafe {
            sum_rows(table, init(&feats, nf), h1, &mut rows[..h1]);
            init(&rows, h1)
        };

        let (my_len, en_len) = (me.body.len() as f32, enemy.body.len() as f32);
        let (my_t, en_t) = (v.my_count as f32, v.enemy_count as f32);
        let never = |t: i32| if t == 0 { 1.0 } else { t.min(20) as f32 / 20.0 };
        let scalars = [
            my_len / 50.0,
            en_len / 50.0,
            ((my_len - en_len) / 10.0).clamp(-3.0, 3.0),
            me.health as f32 / 100.0,
            enemy.health as f32 / 100.0,
            my_t / n as f32,
            en_t / n as f32,
            (my_t - en_t) / n as f32,
            never(v.my_food_turn),
            never(v.en_food_turn),
            if self.pure { 0.0 } else { (hand as f32 / UNIT_SCALE).clamp(-6.0, 6.0) / 6.0 },
            grid.food.count_ones() as f32 / 10.0,
        ];
        // The bucket picks the upper layers.
        let total = me.body.len() as i32 + enemy.body.len() as i32;
        let mut bk = self.edges.iter().filter(|&&e| total >= e).count();
        if self.contact > 0 {
            let (a, b) = (me.body.head(), enemy.body.head());
            bk = bk * 2 + (((a.x - b.x).abs() + (a.y - b.y).abs()) <= self.contact) as usize;
        }
        let h2 = self.h2;
        let (b1, scalar_w) = (&self.b1[..h1], &self.scalar_w[..N_SCALARS * h1]);
        let wide = if self.square { 2 } else { 1 };
        let w2 = &self.w2[bk * wide * h1 * h2..(bk + 1) * wide * h1 * h2];
        let w3 = &self.w3[bk * wide * h2..(bk + 1) * wide * h2];
        let mut hidden = [MaybeUninit::<f32>::uninit(); MAX_H2];
        let hidden = start_with(&mut hidden, &self.b2[bk * h2..(bk + 1) * h2]);
        // The second half of both is for the squares of a --square net.
        let mut vals = [MaybeUninit::<f32>::uninit(); 2 * MAX_H1];
        let mut live = [0u64; 2 * MAX_H1 / 64];
        // SAFETY: AVX2 is there (see voronoi.rs); h1 and h2 are multiples of 8 (checked when the net was loaded) and every slice has the
        // length the offsets below stay inside.
        unsafe {
            let (zero, one) = (_mm256_setzero_ps(), _mm256_set1_ps(1.0));
            let inv_scale = _mm256_set1_ps(1.0 / self.w1_scale);
            // The first layer, 8 units at a time: the bias, the dense numbers in order, the sparse part, then clipped to 0..1.
            let vals = vals.as_mut_ptr() as *mut f32;
            for c in (0..h1).step_by(8) {
                let mut a = _mm256_loadu_ps(b1.as_ptr().add(c));
                for (s, &x) in scalars.iter().enumerate() {
                    let w = _mm256_loadu_ps(scalar_w.as_ptr().add(s * h1 + c));
                    a = _mm256_add_ps(a, _mm256_mul_ps(w, _mm256_set1_ps(x)));
                }
                let sparse = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(rows.as_ptr().add(c) as *const __m128i)));
                a = _mm256_add_ps(a, _mm256_mul_ps(sparse, inv_scale));
                a = _mm256_min_ps(_mm256_max_ps(a, zero), one);
                _mm256_storeu_ps(vals.add(c), a);
                // Only the units that are not zero feed the next layer.
                let nonzero = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_OQ>(a, zero)) as u64;
                live[c / 64] |= nonzero << (c % 64);
                if self.square {
                    _mm256_storeu_ps(vals.add(h1 + c), _mm256_mul_ps(a, a));
                    live[(h1 + c) / 64] |= nonzero << ((h1 + c) % 64);
                }
            }
            let live = &live[..(wide * h1).div_ceil(64)];
            let mut c = 0;
            while c + 32 <= h2 {
                dense_block::<4>(hidden.as_mut_ptr().add(c), w2.as_ptr().add(c), h2, vals, live);
                c += 32;
            }
            while c < h2 {
                dense_block::<1>(hidden.as_mut_ptr().add(c), w2.as_ptr().add(c), h2, vals, live);
                c += 8;
            }
            // Summed in order (not across the vector), so the result is bit for bit what a unit-by-unit loop gives.
            let mut last = [0f32; MAX_H2];
            for c in (0..h2).step_by(8) {
                let o = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(hidden.as_ptr().add(c)), zero), one);
                _mm256_storeu_ps(last.as_mut_ptr().add(c), o);
            }
            let mut out = self.b3[bk];
            for (o, w) in last[..h2].iter().zip(w3) {
                out += w * o;
            }
            if self.square {
                for (o, w) in last[..h2].iter().zip(&w3[h2..]) {
                    out += w * o * o;
                }
            }
            out
        }
    }
}

impl Net {
    /// The inputs of the windows around the two heads (--near), as train.py `build_near` makes them: `seen` are the body cells with their classes
    /// (0-11); `mirror` as for a --canon net. Whether a cell is in a window is not predictable, so the input is always written and only
    /// counted when it is.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn near_features<const W: usize, const N: usize>(
        &self, grid: &Grid<W, N>, me: &AgentState, enemy: &AgentState, mirror: usize, seen: &[(u16, u16)], feats: &mut [MaybeUninit<u16>; MAX_FEATS],
        nf: &mut usize,
    ) {
        let n = (self.w * self.h) as usize;
        let area = (2 * self.near + 1) * (2 * self.near + 1);
        let cell_of = |p: snake_domain::Point| (p.y * self.w + p.x) as usize;
        let heads = [cell_of(me.body.head()), cell_of(enemy.body.head())];
        let windows = heads.map(|head| &self.window[(mirror * n + head) * n..][..n]);
        let mut add = |side: usize, class: usize, at: u16| {
            feats[*nf].write((self.near_base + (side * NEAR_CLASSES + class) * area).wrapping_add(at as usize) as u16);
            *nf += (at != OUTSIDE) as usize;
        };
        add(0, 13, windows[0][heads[1]]);
        add(1, 13, windows[1][heads[0]]);
        for &(cell, class) in seen {
            add(0, class as usize, windows[0][cell as usize]);
            add(1, class as usize, windows[1][cell as usize]);
        }
        for (i, &word) in grid.food.words.iter().enumerate().take(n.div_ceil(64)) {
            let mut word = word;
            while word != 0 {
                let cell = i * 64 + word.trailing_zeros() as usize;
                word &= word - 1;
                add(0, 12, windows[0][cell]);
                add(1, 12, windows[1][cell]);
            }
        }
        // The off-board rows go by the head's square as the mirrored board has it.
        for (side, &head) in heads.iter().enumerate() {
            let (x, y) = (head % self.w as usize, head / self.w as usize);
            let (x, y) = oriented(x, y, self.w as usize, self.h as usize, mirror);
            feats[*nf].write((self.wall_base + side * n + y * self.w as usize + x) as u16);
            *nf += 1;
        }
    }
}

fn nets() -> &'static [Net] {
    NETS.get_or_init(|| WEIGHTS.iter().map(|&(_, _, bytes)| parse(bytes)).collect())
}

/// The config a move is searched with: the engine's, with the eat reward of the board where it has a net.
pub fn board_config(cfg: &AiConfig, w: i32, h: i32) -> AiConfig {
    let mut c = cfg.clone();
    let percent = match (w, h) {
        (11, 11) => EAT_PERCENT_11X11,
        (9, 9) => EAT_PERCENT_9X9,
        _ => 100,
    };
    if nets().iter().any(|n| n.w == w && n.h == h) {
        c.scores.eat_reward = (c.scores.eat_reward as i64 * percent / 100) as i32;
    }
    c
}

/// How much to add to the static score `hand` of this position (0 when there is no net for the board).
#[allow(clippy::too_many_arguments)]
pub fn delta<const W: usize, const N: usize>(
    grid: &Grid<W, N>, me: &AgentState, enemy: &AgentState, v: &VoronoiResult, mine: &BitBoard<W, N>, theirs: &BitBoard<W, N>, hand: i32,
) -> i32 {
    if HAND_ONLY.with(|h| h.get()) {
        return 0;
    }
    let Some(net) = nets().iter().find(|n| n.w == grid.width && n.h == grid.height) else {
        return 0;
    };
    let logit = net.forward(grid, me, enemy, v, mine, theirs, hand);
    if net.pure {
        // The caller adds this to the hand eval.
        return (logit.clamp(-PURE_CAP_LOGITS, PURE_CAP_LOGITS) * net.eval_per_logit) as i32 - hand;
    }
    (logit.clamp(-NN_CAP_LOGITS, NN_CAP_LOGITS) * net.eval_per_logit) as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::AiConfig, heuristics::{eval_voronoi, evaluate}, model::FastBody};
    use snake_domain::Point;

    /// Test positions written by train.py: per position u8 p (which snake is "me"), f32 the expected output, then the record
    /// (harness/src/datagen.rs).
    const TESTS: &[(i32, i32, &[u8])] = &[
        /*TESTS*/
    ];

    struct Case {
        p: usize,
        expected: f32,
        food: Vec<Point>,
        me: AgentState,
        enemy: AgentState,
        /// The hand eval of this view, and each cell's territory owner (0 nobody, 1 snake 0, 2 snake 1) as the data holds them.
        hand: i32,
        owners: Vec<u16>,
    }

    fn cases(w: i32, h: i32, bytes: &[u8]) -> Vec<Case> {
        let n = (w * h) as usize;
        let size = 5 + 44 + 2 * n;
        assert_eq!(bytes.len() % size, 0);
        bytes
            .chunks_exact(size)
            .map(|chunk| {
                let (p, expected) = (chunk[0] as usize, f32::from_le_bytes(chunk[1..5].try_into().unwrap()));
                let r = &chunk[5..];
                let cells: Vec<u16> = (0..n).map(|i| u16::from_le_bytes([r[44 + 2 * i], r[45 + 2 * i]])).collect();
                let mut bodies: [Vec<(u16, Point)>; 2] = [vec![], vec![]];
                let mut food = vec![];
                for (i, &c) in cells.iter().enumerate() {
                    let pt = Point { x: (i as i32) % w, y: (i as i32) / w };
                    match (c & 0xFFF) >> 8 {
                        1 => bodies[0].push((c & 0xFF, pt)),
                        2 => bodies[1].push((c & 0xFF, pt)),
                        _ if c & 0xFFF == 1 => food.push(pt),
                        _ => {}
                    }
                }
                for b in &mut bodies {
                    b.sort_by_key(|&(k, _)| k);
                }
                let state = |s: usize| AgentState { body: FastBody::from_points(bodies[s].iter().map(|&(_, p)| p)), health: r[8 + s] as i32 };
                let hand = i32::from_le_bytes(r[24 + 4 * p..28 + 4 * p].try_into().unwrap());
                Case { p, expected, me: state(p), enemy: state(1 - p), food, hand, owners: cells.iter().map(|&c| (c >> 12) & 3).collect() }
            })
            .collect()
    }

    #[test]
    fn rust_matches_python() {
        let nets: Vec<Net> = WEIGHTS.iter().map(|&(_, _, b)| parse(b)).collect();
        let cfg = AiConfig::default();
        let mut checked = 0;
        for &(w, h, bytes) in TESTS {
            let net = nets.iter().find(|n| n.w == w && n.h == h).expect("no net for the test board");
            for Case { p, expected, food, me, enemy, hand, owners } in cases(w, h, bytes) {
                let mut grid = Grid::<3, 192>::from_state(w, h, &food, &me.body, &enemy.body);
                let (v, mine, theirs) = eval_voronoi(&mut grid, &me, &enemy);
                // The territory the data holds is the one the engine computes now.
                for (i, &owner) in owners.iter().enumerate() {
                    let want = if owner == 0 { 0 } else if (owner as usize - 1) == p { 1 } else { 2 };
                    let got = if mine.get(i) { 1 } else if theirs.get(i) { 2 } else { 0 };
                    assert_eq!(got, want, "territory differs from the data at cell {i}");
                }
                // `evaluate` is the hand eval plus the correction; the data holds the hand eval alone.
                let full = evaluate(&mut grid, &me, &enemy, &cfg);
                assert_eq!(full, hand + delta(&grid, &me, &enemy, &v, &mine, &theirs, hand), "static eval differs from the data");
                assert_eq!(hand_only(|| evaluate(&mut grid, &me, &enemy, &cfg)), hand, "hand_only is not the hand eval");
                let got = net.forward(&grid, &me, &enemy, &v, &mine, &theirs, hand);
                // Rounding the weights to 16 bits moves the output by about 1e-3; a feature that differs moves it by far more.
                assert!((got - expected).abs() <= 1e-2 + 1e-2 * expected.abs(), "net output {got} but train.py computed {expected}");
                checked += 1;
            }
        }
        assert!(checked > 0 || TESTS.is_empty(), "no test positions checked");
    }

    /// Speed of the net alone (see the top of the file).
    #[test]
    #[ignore]
    fn bench_forward() {
        let nets: Vec<Net> = WEIGHTS.iter().map(|&(_, _, b)| parse(b)).collect();
        for &(w, h, bytes) in TESTS {
            let net = nets.iter().find(|n| n.w == w && n.h == h).unwrap();
            let items: Vec<_> = cases(w, h, bytes)
                .into_iter()
                .map(|c| {
                    let mut grid = Grid::<3, 192>::from_state(w, h, &c.food, &c.me.body, &c.enemy.body);
                    let (v, mine, theirs) = eval_voronoi(&mut grid, &c.me, &c.enemy);
                    (grid, c.me, c.enemy, v, mine, theirs, c.hand)
                })
                .collect();
            let reps = 4000;
            let mut best = f64::MAX;
            let mut sink = 0f32;
            let mut bits = 0u64;
            for (k, (g, me, en, v, m, th, hand)) in items.iter().enumerate() {
                bits ^= (net.forward(g, me, en, v, m, th, *hand).to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15 ^ k as u64);
            }
            for _ in 0..7 {
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    for (g, me, en, v, m, th, hand) in &items {
                        sink += net.forward(g, me, en, v, m, th, *hand);
                    }
                }
                best = best.min(t.elapsed().as_secs_f64() * 1e9 / (reps * items.len()) as f64);
            }
            eprintln!("BENCH {w}x{h}: {best:.1} ns per forward over {} positions (output bits hash {bits:016x}, sink {sink})", items.len());
        }
    }
}
