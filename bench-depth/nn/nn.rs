//! A learned correction to the static eval (bench-depth/nn/train.py trains it; bench-depth/nn_variants.py puts this file into the engine as `src/nn.rs`).
//!
//! The net sees the position through sparse one-hot cell features and a few dense numbers, and says by how much the hand-written eval is
//! off in terms of win probability (a logit); `delta` turns that into eval units. One net per board size, baked into the binary
//! (`WEIGHTS`); a board without a net gets 0, so the engine plays exactly as it did.
//!
//! The feature definition is repeated in train.py (`build`) and has to stay in step with it: the test at the bottom feeds positions that
//! train.py wrote, with the outputs it computed, through the code below and compares.
//!
//! The first layer is the cost (rows of the weight matrix are summed per position, which is memory bound), so its weights are
//! rounded to 16 bits when the file is loaded and summed in 16 bits: the scale is chosen so that even the 2 * cells largest weights of a
//! unit (the most features that can be active) cannot overflow. The files stay in f32. The territory planes, which hold most of the active
//! cells, are summed 4 cells per row through tiles built at load time (`with_tiles`); the sums are wrapping integer sums, so they do not
//! depend on the order or the grouping, and the result is the same as adding the cells one by one. The float parts keep their order of operations
//! (one unit at a time, the dense numbers, then the sparse part, then the units in order), so a change here must not change any output bit.
//! The weight tables sit on cache lines (`Aligned`), and the cells that hold a snake are only collected when a net uses them (the sealed split, the 16 dense numbers).
//! `cargo test --release -p snake-ai nn::tests::bench_forward -- --ignored --nocapture` (in bench-depth/base after prepare.sh) times the net alone and prints a hash of its output bits.
//!
//! File layout (little endian): magic `SNN1`, u16 w, h, hidden1, hidden2, groups, scalars (12 or 16), f32 eval_per_logit; then f32 arrays
//! b1[h1], scalar_w[scalars][h1], w1[feature][h1], b2[h2], w2[h1][h2], w3[h2], b3.
//!
//! `SNN2` is the same header followed by u16 buckets (nb), u16 flags (bit 0: linear path; bit 15: sealed split; bit 14: territory bands, with
//! bit 13 set for the `dist` rule and clear for `margin`; bit 12: lead split; bits 8-10: the window radius R of `--near`; bit 7: `--canon-diag`; bits 1-6: contact distance, 0 = none) and the u16 edges (nb / m - 1 of
//! them, m = 2 for a contact distance, 4 with the lead split, and 2 more for the sealed split), then with bands an i16 limit T (see `Bands`), and then
//! b1[h1], scalar_w[scalars][h1], w1[feature][h1 + lw], (linear only: lin_s[scalars][nb]), b2[nb][h2], w2[nb][h1][h2], w3[nb][h2], b3[nb]
//! with lw = nb when linear (the extra columns of w1 are the linear path: one per bucket, rounded with the same scale) and 0 otherwise.
//! Flag bit 11 (`--canon` in train.py): the net saw every position mirrored so that `me`'s head is in the low-left quarter of the board (the
//! middle row or column is not mirrored). The first layer's table is then built four times, once per mirroring, and the head picks the copy:
//! no extra work per position, only memory.
//! With `--near R` the (2R+1) x (2R+1) cells around each head are inputs too, numbered by their place relative to that head; their rows of w1 come
//! after the board's. The cells off the board are summed into one row per head square when the net is loaded.
//! The bucket of a position is the number of edges that the total length of the two snakes is at or above; with a contact distance it is twice
//! that, plus one when the heads are at most that many steps apart (with the lead split: four times that, plus 0 when the heads are not that close,
//! else 1, 2 or 3 as the snake is shorter than, as long as, or longer than the other); with the sealed split, twice that again, plus one when the two snakes are in
//! separate rooms (see `sealed`). Only that bucket's upper layers (and linear column) are used. `SNN1` is nb = 1 without the linear path.
use std::{cell::Cell, mem::MaybeUninit, sync::OnceLock};

use crate::{bitboard::BitBoard, grid::Grid, model::AgentState, voronoi::VoronoiResult};

/// Percent of the net's correction added to the score.
const NN_PERCENT: i32 = 100;
/// The net is used only where the total length of the two snakes is in [lo, hi) (nn_variants.py sets this for the nn_gate_<lo>_<hi> variants).
const NN_GATE: (i32, i32) = (0, i32::MAX);
/// The correction never moves the score by more than this (100 territory cells at the default unit).
const NN_CAP: f32 = 326_500.0;

/// Dense numbers fed to the net: 12 (feature set 1) or 16 (feature set 2: + distance between the heads, safe moves of each head, cells
/// that hold no snake and belong to neither territory); the file says which.
const N_SCALARS: usize = 12;
const N_SCALARS_2: usize = 16;
const N_PLANES: usize = 19;
const UNIT_SCALE: f32 = 65_300.0;
/// Turns until a body segment frees its cell: 1 | 2 | 3-4 | 5-7 | 8-12 | 13+ (bucket = number of edges <= ttl).
const BODY_EDGES: [i32; 5] = [2, 3, 5, 8, 13];
/// Planes belonging to each group bit: 1 heads, 2 bodies, 4 food, 8 territory.
const GROUP_PLANES: [(u16, &[usize]); 4] = [(1, &[0, 1]), (2, &[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]), (4, &[14]), (8, &[15, 16])];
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
/// Room for the active features of one position (at most 3 per cell: a body or head, food, a territory cell; boards up to 400 cells).
const MAX_FEATS: usize = 1600;
/// The most body cells a --near net lists (both snakes on a 400 cell board).
const MAX_SEEN: usize = 512;
/// What a cell of a --near window holds: 0-5 my body by bucket, 6-11 the enemy's, 12 food, 13 the other head, 14 off the board (train.py `build_near`).
const NEAR_CLASSES: usize = 15;

/// (width, height, file) of every net the engine knows. Filled in by nn_variants.py.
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
    n_scalars: usize,
    /// Phase buckets (see the file layout), the total length at which each starts, and how many extra columns the first layer has for the linear path.
    nb: usize,
    edges: Vec<i32>,
    /// Heads at most this far apart (Manhattan) pick the odd bucket of their phase; 0 = no such split.
    contact: i32,
    /// Every bucket is split again by whether the two snakes are in separate rooms.
    sealed: bool,
    /// With a contact distance: four buckets per phase, the close-heads ones by who is longer.
    lead: bool,
    lw: usize,
    /// Territory bands, if the net has them.
    bands: Option<Bands>,
    /// The linear path's weights for the dense numbers, [scalar][bucket] (empty without the linear path).
    lin_s: Vec<f32>,
    /// Row of the weight matrix for each plane (None: the plane is switched off).
    rank: [Option<usize>; N_PLANES],
    eval_per_logit: f32,
    b1: Vec<f32>,
    scalar_w: Vec<f32>,
    /// `--canon` nets: `w1` holds four copies of this many rows, one per mirroring (bit 0 left-right, bit 1 up-down), with `--canon-diag` eight
    /// (bit 2: then across the diagonal); 0 for a net without.
    mirror_rows: usize,
    diag: bool,
    /// `--near`: the window radius (0 = off), the row where the windows' rows start, and the row of the summed off-board rows ([side][head cell]).
    near: usize,
    near_base: usize,
    wall_base: usize,
    /// For a mirroring, a head square and a cell, at [(mirror * n + head) * n + cell]: the cell's place in the window around that head
    /// ((dy + R) * (2R+1) + dx + R, after mirroring both), or `OUTSIDE`. One mirroring for a net without `--canon`, four with.
    window: Vec<u16>,
    /// The first layer's weights, [feature][h1 + lw], rounded to i16: weight = value / w1_scale.
    w1: Aligned<i16>,
    w1_scale: f32,
    /// Row of `w1` where the territory tiles start, and how many tiles (groups of 4 cells) a territory plane has (see `with_tiles`).
    tile_base: usize,
    tile_groups: usize,
    b2: Vec<f32>,
    w2: Aligned<f32>,
    w3: Vec<f32>,
    b3: Vec<f32>,
}

/// Territory cells that a rule picks get planes of their own (17, 18), apart from the plain territory planes (15, 16). The rule, by Manhattan distance
/// with `d_o` the distance to the cell's owner's head and `d_e` to the other head: `margin` picks the cell when d_e - d_o <= T (near the border
/// between the territories), `dist` when d_o >= T (far from its owner). The tiles still add the plain row for every territory cell, so a picked cell
/// adds one more row, the difference of the two (a row of `w1` from `delta_base`, [side][cell]); the sum is the same as using the picked plane.
struct Bands {
    delta_base: usize,
    /// u64 words per cell set.
    words: usize,
    /// For a pair of heads (owner, other), at [(owner * n + other) * words..]: the picked cells.
    table: Vec<u64>,
}

fn with_bands(mut w1: Vec<i16>, stride: usize, rank: &[Option<usize>; N_PLANES], w: usize, h: usize, dist_rule: bool, limit: i32) -> (Vec<i16>, Bands) {
    let n = w * h;
    let delta_base = w1.len() / stride;
    w1.resize(w1.len() + 2 * n * stride, 0);
    for slot in 0..2 {
        let (Some(plain), Some(special)) = (rank[15 + slot], rank[17 + slot]) else { continue };
        for cell in 0..n {
            for j in 0..stride {
                w1[(delta_base + slot * n + cell) * stride + j] = w1[(special * n + cell) * stride + j].wrapping_sub(w1[(plain * n + cell) * stride + j]);
            }
        }
    }
    let words = n.div_ceil(64);
    let dist = |a: usize, b: usize| ((a % w).abs_diff(b % w) + (a / w).abs_diff(b / w)) as i32;
    let mut table = vec![0u64; n * n * words];
    for owner in 0..n {
        for other in 0..n {
            for cell in 0..n {
                let (d_o, d_e) = (dist(owner, cell), dist(other, cell));
                if if dist_rule { d_o >= limit } else { d_e - d_o <= limit } {
                    table[(owner * n + other) * words + cell / 64] |= 1 << (cell % 64);
                }
            }
        }
    }
    (w1, Bands { delta_base, words, table })
}

fn parse(bytes: &[u8]) -> Net {
    let new = &bytes[0..4] == b"SNN2";
    assert!(new || &bytes[0..4] == b"SNN1", "bad net file");
    let u16_at = |o: usize| u16::from_le_bytes([bytes[o], bytes[o + 1]]) as usize;
    let (w, h, h1, h2, groups, scalars) = (u16_at(4), u16_at(6), u16_at(8), u16_at(10), u16_at(12) as u16, u16_at(14));
    assert!((scalars == N_SCALARS || scalars == N_SCALARS_2) && h1 % 8 == 0 && h1 <= MAX_H1 && h2 % 8 == 0 && h2 <= MAX_H2, "net file does not fit this engine");
    let eval_per_logit = f32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let flags = if new { u16_at(22) } else { 0 };
    let has_bands = flags & 0x4000 != 0 && groups & 8 != 0;
    let mut rank = [None; N_PLANES];
    let mut next = 0;
    for (bit, planes) in GROUP_PLANES {
        if groups & bit != 0 {
            for &p in planes {
                rank[p] = Some(next);
                next += 1;
            }
        }
    }
    if has_bands {
        rank[17] = Some(next);
        rank[18] = Some(next + 1);
        next += 2;
    }
    let (mut nb, mut linear, mut contact, mut sealed, mut lead, mut edges, mut at, mut band_limit) = (1, false, 0, false, false, vec![], 20, 0);
    if new {
        nb = u16_at(20);
        linear = flags & 1 != 0;
        sealed = flags & 0x8000 != 0;
        lead = flags & 0x1000 != 0;
        contact = ((flags & 0x007F) >> 1) as i32;
        let n_edges = nb / ((if contact > 0 { if lead { 4 } else { 2 } } else { 1 }) * (if sealed { 2 } else { 1 })) - 1;
        edges = (0..n_edges).map(|i| u16_at(24 + 2 * i) as i32).collect();
        at = 24 + 2 * n_edges;
        if flags & 0x4000 != 0 {
            band_limit = i16::from_le_bytes([bytes[at], bytes[at + 1]]) as i32;
            at += 2;
        }
    }
    let near = (flags >> 8) & 7;
    let side_len = 2 * near + 1;
    let board_inputs = next * w * h;
    let inputs = board_inputs + if near > 0 { 2 * NEAR_CLASSES * side_len * side_len } else { 0 };
    assert!(near <= 5, "net file does not fit this engine");
    assert!(nb >= 1 && nb <= MAX_NB, "net file does not fit this engine");
    let lw = if linear { nb } else { 0 };
    let mut take = |count: usize| {
        let v: Vec<f32> = bytes[at..at + 4 * count].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        at += 4 * count;
        v
    };
    let b1 = take(h1);
    let scalar_w = take(scalars * h1);
    let w1_f32 = take(inputs * (h1 + lw));
    let (w1, w1_scale) = quantize(&w1_f32, h1 + lw, 2 * (w * h) + if near > 0 { 2 * side_len * side_len } else { 0 });
    // Everything that is built from the rows (tiles, band differences) is built once per mirroring.
    let canon = flags & 0x0800 != 0;
    let diag = canon && flags & 0x0080 != 0;
    assert!(!diag || w == h, "net file does not fit this engine");
    let copies = if diag { 8 } else if canon { 4 } else { 1 };
    let (mut tables, mut tile_base, mut tile_groups, mut bands, mut wall_base) = (Vec::new(), 0, 0, None, 0);
    for mirror in 0..copies {
        let plain = if mirror == 0 { w1.clone() } else { mirrored(&w1, h1 + lw, w, h, board_inputs, mirror) };
        let (mut rows, base, groups) = with_tiles(plain, h1 + lw, &rank, w * h);
        if has_bands {
            let (more, b) = with_bands(rows, h1 + lw, &rank, w, h, flags & 0x2000 != 0, band_limit);
            rows = more;
            bands = Some(b);
        }
        (tile_base, tile_groups) = (base, groups);
        if near > 0 {
            (rows, wall_base) = with_walls(rows, h1 + lw, w, h, board_inputs, near);
        }
        tables.extend(rows);
    }
    let mirror_rows = if canon { tables.len() / (copies * (h1 + lw)) } else { 0 };
    let w1 = tables;
    let lin_s = take(if linear { scalars * nb } else { 0 });
    let b2 = take(nb * h2);
    let w2 = take(nb * h2 * h1);
    let w3 = take(nb * h2);
    let b3 = take(nb);
    assert_eq!(at, bytes.len(), "net file has the wrong size");
    Net { w: w as i32, h: h as i32, h1, h2, n_scalars: scalars, nb, edges, contact, sealed, lead, lw, bands, lin_s, rank, eval_per_logit, b1, scalar_w, mirror_rows, w1: Aligned::new(w1), w1_scale, tile_base, tile_groups, w2: Aligned::new(w2), b2, w3, b3, near, near_base: board_inputs, wall_base, window: window_table(w, h, near, copies), diag }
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
fn with_tiles(mut w1: Vec<i16>, stride: usize, rank: &[Option<usize>; N_PLANES], n: usize) -> (Vec<i16>, usize, usize) {
    let groups = n.div_ceil(4);
    let base = w1.len() / stride;
    w1.resize(w1.len() + 2 * groups * 16 * stride, 0);
    for (slot, plane) in [15usize, 16].into_iter().enumerate() {
        let Some(r) = rank[plane] else { continue };
        for g in 0..groups {
            for pattern in 1..16usize {
                let row = base + (slot * groups + g) * 16 + pattern;
                for bit in 0..4 {
                    let cell = 4 * g + bit;
                    if pattern >> bit & 1 == 1 && cell < n {
                        let f = r * n + cell;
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

#[inline(always)]
fn add_feature(feats: &mut [MaybeUninit<u16>; MAX_FEATS], nf: &mut usize, f: usize) {
    feats[*nf].write(f as u16);
    *nf += 1;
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

/// `acc[c..c + L] += scalar_w[s * h1 + c..] * xs[s]` for every s in order, then `+= rows[c..] as f32 * inv_scale`, with the L sums in registers.
#[inline(always)]
fn first_block<const L: usize>(acc: &mut [f32], scalar_w: &[f32], h1: usize, xs: &[f32], rows: &[i16], inv_scale: f32, c: usize) {
    let mut o = [0f32; L];
    o.copy_from_slice(&acc[c..c + L]);
    for (s, &x) in xs.iter().enumerate() {
        let w = &scalar_w[s * h1 + c..][..L];
        for l in 0..L {
            o[l] += w[l] * x;
        }
    }
    for l in 0..L {
        o[l] += rows[c + l] as f32 * inv_scale;
    }
    acc[c..c + L].copy_from_slice(&o);
}

/// `hidden[c..c + L] += vals[k] * w2[ids[k] * h2 + c..]` for every k in order: each output is the same sequence of operations as a unit-by-unit
/// loop, with the L outputs kept in registers.
#[inline(always)]
fn dense_block<const L: usize>(hidden: &mut [f32], w2: &[f32], h2: usize, ids: &[u16], vals: &[f32], c: usize) {
    let mut o = [0f32; L];
    o.copy_from_slice(&hidden[c..c + L]);
    for (&i, &a) in ids.iter().zip(vals) {
        let w = &w2[i as usize * h2 + c..][..L];
        for l in 0..L {
            o[l] += a * w[l];
        }
    }
    hidden[c..c + L].copy_from_slice(&o);
}

/// Sums the rows `feats` of `w1` (each `stride` long) into `out`, a block of columns at a time so that the sums stay in registers while every row
/// is read once. The sums are 16-bit wrapping adds, so the order does not matter and the result is the one a row-by-row sum gives.
#[inline(always)]
fn sum_rows(w1: &[i16], feats: &[u16], stride: usize, out: &mut [MaybeUninit<i16>]) {
    #[inline(always)]
    fn block<const L: usize>(w1: &[i16], feats: &[u16], stride: usize, c: usize, out: &mut [MaybeUninit<i16>]) {
        let mut a = [0i16; L];
        for &f in feats {
            let row = &w1[f as usize * stride + c..][..L];
            for l in 0..L {
                a[l] = a[l].wrapping_add(row[l]);
            }
        }
        for l in 0..L {
            out[c + l].write(a[l]);
        }
    }
    let mut c = 0;
    while c + 64 <= stride {
        block::<64>(w1, feats, stride, c, out);
        c += 64;
    }
    while c + 16 <= stride {
        block::<16>(w1, feats, stride, c, out);
        c += 16;
    }
    while c + 8 <= stride {
        block::<8>(w1, feats, stride, c, out);
        c += 8;
    }
    while c < stride {
        block::<1>(w1, feats, stride, c, out);
        c += 1;
    }
}

/// The same function compiled for AVX2 (every sum below is element by element in a fixed order, so the result is the same as without).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn forward_avx2<const W: usize, const N: usize>(
    net: &Net, grid: &Grid<W, N>, me: &AgentState, enemy: &AgentState, v: &VoronoiResult, mine: &BitBoard<W, N>, theirs: &BitBoard<W, N>, hand: i32,
) -> f32 {
    net.forward_impl(grid, me, enemy, v, mine, theirs, hand)
}

impl Net {
    /// The net's output (a logit correction) for `me` against `enemy`; `hand` is the static score the engine computed.
    #[allow(clippy::too_many_arguments)]
    fn forward<const W: usize, const N: usize>(
        &self, grid: &Grid<W, N>, me: &AgentState, enemy: &AgentState, v: &VoronoiResult, mine: &BitBoard<W, N>, theirs: &BitBoard<W, N>, hand: i32,
    ) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2.
            return unsafe { forward_avx2(self, grid, me, enemy, v, mine, theirs, hand) };
        }
        self.forward_impl(grid, me, enemy, v, mine, theirs, hand)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn forward_impl<const W: usize, const N: usize>(
        &self, grid: &Grid<W, N>, me: &AgentState, enemy: &AgentState, v: &VoronoiResult, mine: &BitBoard<W, N>, theirs: &BitBoard<W, N>, hand: i32,
    ) -> f32 {
        let (h1, n) = (self.h1, (self.w * self.h) as usize);
        let mut acc = [MaybeUninit::<f32>::uninit(); MAX_H1];
        let acc = start_with(&mut acc, &self.b1);
        let stride = h1 + self.lw;
        // The active features (rows of w1) are listed first and summed afterwards.
        let mut feats = [MaybeUninit::<u16>::uninit(); MAX_FEATS];
        let mut nf = 0usize;
        let mut push = |f: usize| {
            feats[nf].write(f as u16);
            nf += 1;
        };
        let mut add = |plane: usize, cell: usize| {
            if let Some(r) = self.rank[plane] {
                push(r * n + cell);
            }
        };
        let cell_of = |p: snake_domain::Point| (p.y * self.w + p.x) as usize;
        add(0, cell_of(me.body.head()));
        add(1, cell_of(enemy.body.head()));
        // Cells a head cannot step into next turn (a segment that frees its cell this turn is not one), and every cell that holds a snake
        // (only the sealed split and the 16 dense numbers use them).
        let wide = self.n_scalars > N_SCALARS;
        let track = self.sealed || wide;
        let mut blocked = BitBoard::<W, N>::empty();
        let mut occupied = BitBoard::<W, N>::empty();
        if track {
            for head in [me.body.head(), enemy.body.head()] {
                blocked.set(cell_of(head));
                occupied.set(cell_of(head));
            }
        }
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
                if track {
                    occupied.set(cell);
                    if ttl > 1 {
                        blocked.set(cell);
                    }
                }
                let bucket = TTL_BUCKET[ttl.min(13) as usize] as usize;
                add(base + bucket, cell);
                if self.near > 0 {
                    seen[ns].write((cell as u16, (base - 2 + bucket) as u16));
                    ns += 1;
                }
            }
        }
        if let Some(r) = self.rank[14] {
            for (i, &word) in grid.food.words.iter().enumerate().take(n.div_ceil(64)) {
                let mut word = word;
                while word != 0 {
                    add_feature(&mut feats, &mut nf, r * n + i * 64 + word.trailing_zeros() as usize);
                    word &= word - 1;
                }
            }
        }
        // Territory, a tile of 4 cells at a time; a tile with no cell set is not added (counted without a branch: it is unpredictable).
        for (slot, plane, bits) in [(0usize, 15usize, mine), (1, 16, theirs)] {
            if self.rank[plane].is_none() {
                continue;
            }
            let first = self.tile_base + slot * self.tile_groups * 16;
            for g in 0..self.tile_groups {
                let pattern = ((bits.words[g >> 4] >> ((g & 15) * 4)) & 0xF) as usize;
                feats[nf].write((first + g * 16 + pattern) as u16);
                nf += (pattern != 0) as usize;
            }
        }
        // Territory cells the band rule picks add the difference of the picked plane's row and the plain one.
        if let Some(b) = &self.bands {
            let (mh, eh) = (cell_of(me.body.head()), cell_of(enemy.body.head()));
            for (slot, bits, owner, other) in [(0usize, mine, mh, eh), (1, theirs, eh, mh)] {
                let picked = &b.table[(owner * n + other) * b.words..][..b.words];
                for (i, &p) in picked.iter().enumerate() {
                    let mut word = bits.words[i] & p;
                    while word != 0 {
                        add_feature(&mut feats, &mut nf, b.delta_base + slot * n + i * 64 + word.trailing_zeros() as usize);
                        word &= word - 1;
                    }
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
        let mut rows = [MaybeUninit::<i16>::uninit(); MAX_H1 + MAX_NB];
        let table = if self.mirror_rows == 0 { &self.w1[..] } else { &self.w1[mirror * self.mirror_rows * stride..][..self.mirror_rows * stride] };
        // SAFETY: feats[..nf] were written by `add` and `add_feature`; sum_rows writes every element of rows[..stride].
        let rows = unsafe {
            sum_rows(table, init(&feats, nf), stride, &mut rows[..stride]);
            init(&rows, stride)
        };

        let (my_len, en_len) = (me.body.len() as f32, enemy.body.len() as f32);
        let (my_t, en_t) = (v.my_count as f32, v.enemy_count as f32);
        let never = |t: i32| if t == 0 { 1.0 } else { t.min(20) as f32 / 20.0 };
        let mut scalars = [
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
            (hand as f32 / UNIT_SCALE).clamp(-6.0, 6.0) / 6.0,
            grid.food.count_ones() as f32 / 10.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        if wide {
            let (a, b) = (me.body.head(), enemy.body.head());
            let moves = |p: snake_domain::Point| {
                [(1, 0), (-1, 0), (0, 1), (0, -1)]
                    .into_iter()
                    .filter(|&(dx, dy)| {
                        let (x, y) = (p.x + dx, p.y + dy);
                        x >= 0 && y >= 0 && x < self.w && y < self.h && !blocked.get((y * self.w + x) as usize)
                    })
                    .count() as f32
            };
            scalars[12] = ((a.x - b.x).abs() + (a.y - b.y).abs()) as f32 / (self.w + self.h - 2) as f32;
            scalars[13] = moves(a) / 3.0;
            scalars[14] = moves(b) / 3.0;
            scalars[15] = (n as u32 - (occupied | *mine | *theirs).count_ones()) as f32 / n as f32;
        }
        // Per unit: the bias, then the dense numbers in order, then the sparse part (the same sequence of operations as always), a block of units at a time.
        let inv_scale = 1.0 / self.w1_scale;
        let xs = &scalars[..self.n_scalars];
        let mut c = 0;
        while c + 32 <= h1 {
            first_block::<32>(acc, &self.scalar_w, h1, xs, rows, inv_scale, c);
            c += 32;
        }
        while c + 16 <= h1 {
            first_block::<16>(acc, &self.scalar_w, h1, xs, rows, inv_scale, c);
            c += 16;
        }
        while c + 8 <= h1 {
            first_block::<8>(acc, &self.scalar_w, h1, xs, rows, inv_scale, c);
            c += 8;
        }
        // The phase bucket picks the upper layers (and the linear column).
        let total = me.body.len() as i32 + enemy.body.len() as i32;
        let mut bk = self.edges.iter().filter(|&&e| total >= e).count();
        if self.contact > 0 {
            let (a, b) = (me.body.head(), enemy.body.head());
            let close = (((a.x - b.x).abs() + (a.y - b.y).abs()) <= self.contact) as usize;
            bk = if self.lead {
                bk * 4 + close * (2 + (me.body.len() > enemy.body.len()) as usize - (me.body.len() < enemy.body.len()) as usize)
            } else {
                bk * 2 + close
            };
        }
        if self.sealed {
            bk = bk * 2 + self.sealed_now(grid, me, enemy, &blocked) as usize;
        }
        let h2 = self.h2;
        let mut hidden = [MaybeUninit::<f32>::uninit(); MAX_H2];
        let hidden = start_with(&mut hidden, &self.b2[bk * h2..(bk + 1) * h2]);
        let w2 = &self.w2[bk * h1 * h2..(bk + 1) * h1 * h2];
        // The units that are not zero, in order (no branch on the value: it is unpredictable), then every output summed over them in registers.
        let mut ids = [MaybeUninit::<u16>::uninit(); MAX_H1];
        let mut vals = [MaybeUninit::<f32>::uninit(); MAX_H1];
        let mut m = 0;
        for (i, a) in acc.iter().enumerate() {
            let a = a.clamp(0.0, 1.0);
            ids[m].write(i as u16);
            vals[m].write(a);
            m += (a != 0.0) as usize;
        }
        // SAFETY: the first m entries were written (m <= i, so the writes above stay inside the arrays).
        let (ids, vals) = unsafe { (init(&ids, m), init(&vals, m)) };
        let mut c = 0;
        while c + 32 <= h2 {
            dense_block::<32>(hidden, w2, h2, ids, vals, c);
            c += 32;
        }
        while c + 16 <= h2 {
            dense_block::<16>(hidden, w2, h2, ids, vals, c);
            c += 16;
        }
        while c + 8 <= h2 {
            dense_block::<8>(hidden, w2, h2, ids, vals, c);
            c += 8;
        }
        let mut out = self.b3[bk];
        for (o, w) in hidden.iter().zip(&self.w3[bk * h2..(bk + 1) * h2]) {
            out += w * o.clamp(0.0, 1.0);
        }
        if self.lw > 0 {
            out += rows[h1 + bk] as f32 * inv_scale;
            for (s, &x) in scalars.iter().take(self.n_scalars).enumerate() {
                out += self.lin_s[s * self.nb + bk] * x;
            }
        }
        out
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
            add_feature(feats, nf, self.wall_base + side * n + y * self.w as usize + x);
        }
    }

    /// The two snakes are in separate rooms: no cell a head can step into next turn (not in `blocked`) is reachable from the other head through
    /// such cells. The search stops as soon as the rooms are found to meet, which is the usual case.
    #[inline(always)]
    fn sealed_now<const W: usize, const N: usize>(&self, grid: &Grid<W, N>, me: &AgentState, enemy: &AgentState, blocked: &BitBoard<W, N>) -> bool {
        let ctx = &grid.ctx;
        let free = ctx.valid_cells & !*blocked;
        let at = |p: snake_domain::Point| BitBoard::<W, N>::with_bit((p.y * self.w + p.x) as usize);
        let mut reach = ctx.expand_neighbors(at(me.body.head())) & free;
        let goal = ctx.expand_neighbors(at(enemy.body.head())) & free;
        loop {
            if (reach & goal).any() {
                return false;
            }
            let next = (reach | ctx.expand_neighbors(reach)) & free;
            if next == reach {
                return true;
            }
            reach = next;
        }
    }
}

/// How much to add to the static score `hand` of this position (0 when there is no net for the board).
#[allow(clippy::too_many_arguments)]
pub fn delta<const W: usize, const N: usize>(
    grid: &Grid<W, N>, me: &AgentState, enemy: &AgentState, v: &VoronoiResult, mine: &BitBoard<W, N>, theirs: &BitBoard<W, N>, hand: i32,
) -> i32 {
    if HAND_ONLY.with(|h| h.get()) {
        return 0;
    }
    if NN_GATE != (0, i32::MAX) {
        let total = me.body.len() as i32 + enemy.body.len() as i32;
        if total < NN_GATE.0 || total >= NN_GATE.1 {
            return 0;
        }
    }
    let nets = NETS.get_or_init(|| WEIGHTS.iter().map(|&(_, _, bytes)| parse(bytes)).collect());
    let Some(net) = nets.iter().find(|n| n.w == grid.width && n.h == grid.height) else {
        return 0;
    };
    let logit = net.forward(grid, me, enemy, v, mine, theirs, hand);
    (logit * net.eval_per_logit * NN_PERCENT as f32 / 100.0).clamp(-NN_CAP, NN_CAP) as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::AiConfig, heuristics::{eval_voronoi, evaluate}, model::FastBody};
    use snake_domain::Point;

    /// Test positions written by train.py: (p, expected output, record) with the record layout of harness/src/datagen.rs.
    const TESTS: &[(i32, i32, &[u8])] = &[
        /*TESTS*/
    ];

    #[test]
    fn rust_matches_python() {
        let nets: Vec<Net> = WEIGHTS.iter().map(|&(_, _, b)| parse(b)).collect();
        let cfg = AiConfig::default();
        let mut checked = 0;
        for &(w, h, bytes) in TESTS {
            let net = nets.iter().find(|n| n.w == w && n.h == h).expect("no net for the test board");
            let n = (w * h) as usize;
            let rec = 44 + 2 * n;
            assert_eq!(bytes.len() % (rec + 5), 0);
            for chunk in bytes.chunks_exact(rec + 5) {
                let (p, expected) = (chunk[0] as usize, f32::from_le_bytes(chunk[1..5].try_into().unwrap()));
                let r = &chunk[5..];
                let i32_at = |o: usize| i32::from_le_bytes(r[o..o + 4].try_into().unwrap());
                let u16_at = |o: usize| u16::from_le_bytes([r[o], r[o + 1]]);
                let cells: Vec<u16> = (0..n).map(|i| u16_at(44 + 2 * i)).collect();
                let mut bodies: [Vec<(usize, Point)>; 2] = [vec![], vec![]];
                let mut food = vec![];
                for (i, &c) in cells.iter().enumerate() {
                    let pt = Point { x: (i as i32) % w, y: (i as i32) / w };
                    match (c & 0xFFF) >> 8 {
                        1 => bodies[0].push(((c & 0xFF) as usize, pt)),
                        2 => bodies[1].push(((c & 0xFF) as usize, pt)),
                        _ if c & 0xFFF == 1 => food.push(pt),
                        _ => {}
                    }
                }
                for b in &mut bodies {
                    b.sort_by_key(|&(k, _)| k);
                }
                let state = |s: usize| AgentState { body: FastBody::from_points(bodies[s].iter().map(|&(_, p)| p)), health: r[8 + s] as i32 };
                let (me, enemy) = (state(p), state(1 - p));
                let mut grid = Grid::<7, 448>::from_state(w, h, &food, &me.body, &enemy.body);
                let (v, mine, theirs) = eval_voronoi(&mut grid, &me, &enemy);
                // The territory the data holds is the one the engine computes now.
                for (i, &c) in cells.iter().enumerate() {
                    let owner = (c >> 12) & 3;
                    let want = if owner == 0 { 0 } else if (owner as usize - 1) == p { 1 } else { 2 };
                    let got = if mine.get(i) { 1 } else if theirs.get(i) { 2 } else { 0 };
                    assert_eq!(got, want, "territory differs from the data at cell {i}");
                }
                // `evaluate` is the hand eval plus the correction; the data holds the hand eval alone.
                let hand = i32_at(24 + 4 * p);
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

    /// Speed of the net alone: `cargo test --release -p snake-ai nn::tests::bench_forward -- --ignored --nocapture` (inside base/ after prepare.sh).
    #[test]
    #[ignore]
    fn bench_forward() {
        let nets: Vec<Net> = WEIGHTS.iter().map(|&(_, _, b)| parse(b)).collect();
        for &(w, h, bytes) in TESTS {
            let net = nets.iter().find(|n| n.w == w && n.h == h).unwrap();
            let n = (w * h) as usize;
            let rec = 44 + 2 * n;
            let mut items = vec![];
            for chunk in bytes.chunks_exact(rec + 5) {
                let p = chunk[0] as usize;
                let r = &chunk[5..];
                let i32_at = |o: usize| i32::from_le_bytes(r[o..o + 4].try_into().unwrap());
                let u16_at = |o: usize| u16::from_le_bytes([r[o], r[o + 1]]);
                let cells: Vec<u16> = (0..n).map(|i| u16_at(44 + 2 * i)).collect();
                let mut bodies: [Vec<(usize, Point)>; 2] = [vec![], vec![]];
                let mut food = vec![];
                for (i, &c) in cells.iter().enumerate() {
                    let pt = Point { x: (i as i32) % w, y: (i as i32) / w };
                    match (c & 0xFFF) >> 8 {
                        1 => bodies[0].push(((c & 0xFF) as usize, pt)),
                        2 => bodies[1].push(((c & 0xFF) as usize, pt)),
                        _ if c & 0xFFF == 1 => food.push(pt),
                        _ => {}
                    }
                }
                for b in &mut bodies { b.sort_by_key(|&(k, _)| k); }
                let state = |s: usize| AgentState { body: FastBody::from_points(bodies[s].iter().map(|&(_, p)| p)), health: r[8 + s] as i32 };
                let (me, enemy) = (state(p), state(1 - p));
                let mut grid = Grid::<7, 448>::from_state(w, h, &food, &me.body, &enemy.body);
                let (v, mine, theirs) = eval_voronoi(&mut grid, &me, &enemy);
                let hand = i32_at(24 + 4 * p);
                items.push((grid, me, enemy, v, mine, theirs, hand));
            }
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
