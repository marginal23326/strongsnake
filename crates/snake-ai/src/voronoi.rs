use crate::bitboard::BitBoard;
use crate::grid::Grid;
use crate::model::{AgentState, FastBody};
use snake_domain::Point;

#[derive(Debug, Clone)]
pub struct VoronoiResult {
    pub my_count: i32,
    pub enemy_count: i32,
    /// Turn on which each front first reaches a food cell (path distance around bodies), 0 if it never does.
    pub my_food_turn: i32,
    pub en_food_turn: i32,
    /// Food cells each snake reaches first.
    pub my_food: i32,
    pub enemy_food: i32,
}

pub fn compute_voronoi<const W: usize, const N: usize>(grid: &Grid<W, N>, my_head: Point, enemy_head: Point, my_len: usize, en_len: usize, me: &AgentState, enemy: &AgentState) -> VoronoiResult
{
    compute_voronoi_cells(grid, my_head, enemy_head, my_len, en_len, me, enemy).0
}

/// `compute_voronoi`, and the two territories themselves (my cells, the enemy's) as well.
pub fn compute_voronoi_cells<const W: usize, const N: usize>(
    grid: &Grid<W, N>, my_head: Point, enemy_head: Point, my_len: usize, en_len: usize, me: &AgentState, enemy: &AgentState,
) -> (VoronoiResult, BitBoard<W, N>, BitBoard<W, N>)
{
    let mut cells = [BitBoard::<W, N>::empty(); 2];
    #[cfg(feature = "profiling")]
    let result = {
        let start = std::time::Instant::now();
        let res = compute_voronoi_inner(grid, my_head, enemy_head, my_len, en_len, me, enemy, &mut cells);
        crate::PERF_STATS.with(|s| {
            let mut st = s.borrow_mut();
            st.voronoi_calls += 1;
            st.voronoi_duration += start.elapsed();
        });
        res
    };
    #[cfg(not(feature = "profiling"))]
    let result = compute_voronoi_inner(grid, my_head, enemy_head, my_len, en_len, me, enemy, &mut cells);
    (result, cells[0], cells[1])
}

/// Turns of body release the Voronoi expansion models; later segments stay walls. Releases far ahead are guesses the
/// game rarely keeps (the bodies move on, food is eaten): at equal time 16 beat 12 (+3 Elo), 20 (+5) and 24 (+10).
const RELEASE_TURNS: usize = 16;

/// Walks one snake's body from the tail, a segment per turn: the segment k cells from the tail can be entered on turn
/// k + 1 (one turn later for a snake that just ate and grows). The caller already cleared both tails for turn 1.
struct Release {
    /// Turns still to wait before the first segment leaves.
    wait: usize,
    /// The next segment to leave, counted from the head. Never the head (0), so 0 means the body is used up.
    next: usize,
}

impl Release {
    fn new(len: usize, delay: usize) -> Self {
        Self {
            wait: delay,
            next: len.saturating_sub(1),
        }
    }

    /// The cell this snake frees on the next turn, if any.
    #[inline(always)]
    fn step(&mut self, body: &FastBody) -> Option<Point> {
        if self.wait > 0 {
            self.wait -= 1;
            return None;
        }
        if self.next == 0 {
            return None;
        }
        let idx = self.next;
        self.next -= 1;
        let cell = body.get(idx);
        // A fresh start stacks segments on one cell: the segment nearer the head frees it instead.
        if idx >= 2 && body.get(idx - 1) == cell {
            return None;
        }
        Some(cell)
    }
}

fn compute_voronoi_inner<const W: usize, const N: usize>(
    grid: &Grid<W, N>,
    my_head: Point,
    enemy_head: Point,
    my_len: usize,
    en_len: usize,
    me: &AgentState,
    enemy: &AgentState,
    cells: &mut [BitBoard<W, N>; 2],
) -> VoronoiResult {
    // `simd::voronoi` is the same flood, bit for bit (test `simd_matches_scalar`). A change to the flood itself has to be made
    // in both, or it does nothing on AVX2 builds.
    #[cfg(target_feature = "avx2")]
    if W == 2 || W == 3 {
        // SAFETY: AVX2 is enabled at compile time.
        return unsafe { simd::voronoi(grid, my_head, enemy_head, my_len, en_len, me, enemy, cells) };
    }
    voronoi_scalar(grid, my_head, enemy_head, my_len, en_len, me, enemy, cells)
}

fn voronoi_scalar<const W: usize, const N: usize>(
    grid: &Grid<W, N>,
    my_head: Point,
    enemy_head: Point,
    my_len: usize,
    en_len: usize,
    me: &AgentState,
    enemy: &AgentState,
    cells: &mut [BitBoard<W, N>; 2],
) -> VoronoiResult {
    let mut my_front = BitBoard::<W, N>::with_bit(grid.idx(my_head.x, my_head.y));
    let mut en_front = BitBoard::<W, N>::with_bit(grid.idx(enemy_head.x, enemy_head.y));
    // Both fronts start at the heads.
    let mut my_any = true;
    let mut en_any = true;

    let mut my_territory = BitBoard::<W, N>::empty();
    let mut en_territory = BitBoard::<W, N>::empty();
    // Every cell next to a cell the snake has reached so far (its head included): a cell that frees up there is its to take.
    let mut my_adj = BitBoard::<W, N>::empty();
    let mut en_adj = BitBoard::<W, N>::empty();

    let heads = my_front | en_front;
    // Cells still open to be claimed: not a wall, not a head, not claimed yet.
    let mut unvisited = grid.safe_cells() & !heads;
    let ctx = &grid.ctx;

    let my_delay = (me.health >= 100) as usize;
    let en_delay = (enemy.health >= 100) as usize;
    let horizon = (my_len + my_delay).max(en_len + en_delay).min(RELEASE_TURNS);
    let mut my_release = Release::new(my_len, my_delay);
    let mut en_release = Release::new(en_len, en_delay);

    // A snake whose front reaches food eats it and grows: its tail then stays one turn longer (the first food only).
    let no_food = !grid.food.any();
    let (mut my_ate, mut en_ate) = (no_food, no_food);
    let (mut my_food_turn, mut en_food_turn) = (0i32, 0i32);

    let mut turn = 0usize;
    loop {
        turn += 1;

        // Raw bits may land off the board; every use below masks them (`unvisited` has none, and `adj` is only read at board cells).
        let my_raw = if my_any { ctx.expand_neighbors_unmasked(my_front) } else { BitBoard::<W, N>::empty() };
        let en_raw = if en_any { ctx.expand_neighbors_unmasked(en_front) } else { BitBoard::<W, N>::empty() };
        my_adj |= my_raw;
        en_adj |= en_raw;

        // Cells each front can claim this turn (a cell freed below is added through `my_free` / `en_free`).
        let my_new = my_raw & unvisited;
        let en_new = en_raw & unvisited;
        if !my_ate && (my_new & grid.food).any() {
            my_ate = true;
            my_food_turn = turn as i32;
            my_release.wait += 1;
        }
        if !en_ate && (en_new & grid.food).any() {
            en_ate = true;
            en_food_turn = turn as i32;
            en_release.wait += 1;
        }

        // Cells that open up this turn: a snake that already touches one can take it.
        let mut my_free = BitBoard::<W, N>::empty();
        let mut en_free = BitBoard::<W, N>::empty();
        if turn <= RELEASE_TURNS {
            let mut freed = BitBoard::<W, N>::empty();
            if let Some(cell) = my_release.step(&me.body) {
                freed |= BitBoard::with_bit(grid.idx(cell.x, cell.y));
            }
            if let Some(cell) = en_release.step(&enemy.body) {
                freed |= BitBoard::with_bit(grid.idx(cell.x, cell.y));
            }
            // Heads never free up.
            freed &= !heads;
            unvisited |= freed;
            my_free = freed & my_adj;
            en_free = freed & en_adj;
        }

        my_front = my_new | my_free;
        en_front = en_new | en_free;

        // A contested cell goes to the longer snake, which survives the head-on and keeps expanding from it.
        // Equal lengths both die, so the cell stays nobody's.
        if my_len > en_len {
            en_front &= !my_front;
        } else if en_len > my_len {
            my_front &= !en_front;
        } else {
            let ties = my_front & en_front;
            my_front ^= ties;
            en_front ^= ties;
            unvisited &= !ties;
        }

        my_any = my_front.any();
        en_any = en_front.any();
        if !my_any && !en_any {
            // Nothing to expand, but a body that is still leaving can open a way later.
            if turn >= horizon {
                break;
            }
            continue;
        }

        my_territory |= my_front;
        en_territory |= en_front;

        unvisited &= !(my_front | en_front);
    }

    *cells = [my_territory, en_territory];
    tally(grid, me, enemy, [my_territory, en_territory], [my_food_turn, en_food_turn])
}

/// Counts up the two territories. The only place a result is built, for both floods.
#[allow(unused_variables)]
fn tally<const W: usize, const N: usize>(
    grid: &Grid<W, N>,
    me: &AgentState,
    enemy: &AgentState,
    [my_territory, en_territory]: [BitBoard<W, N>; 2],
    [my_food_turn, en_food_turn]: [i32; 2],
) -> VoronoiResult {
    let ctx = &grid.ctx;
    let (my_head, enemy_head) = (me.body.head(), enemy.body.head());
    VoronoiResult {
        my_count: my_territory.count_ones() as i32,
        enemy_count: en_territory.count_ones() as i32,
        my_food_turn,
        en_food_turn,
        my_food: (my_territory & grid.food).count_ones() as i32,
        enemy_food: (en_territory & grid.food).count_ones() as i32,
    }
}

/// The same flood with both fronts in vector registers: one 256-bit register holds both (two-word boards), or one register
/// each (three-word boards). Every step matches `voronoi_scalar` bit for bit (`tests::simd_matches_scalar`).
#[cfg(target_feature = "avx2")]
mod simd {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn load<const W: usize, const N: usize>(b: &BitBoard<W, N>) -> __m256i {
        let w2 = if W > 2 { b.words[2] } else { 0 };
        unsafe { _mm256_set_epi64x(0, w2 as i64, b.words[1] as i64, b.words[0] as i64) }
    }

    #[inline(always)]
    unsafe fn store<const W: usize, const N: usize>(v: __m256i) -> BitBoard<W, N> {
        let mut a = [0u64; 4];
        unsafe { _mm256_storeu_si256(a.as_mut_ptr().cast(), v) };
        let mut b = BitBoard::empty();
        b.words[..W].copy_from_slice(&a[..W]);
        b
    }

    /// Two boards of up to 128 cells side by side: mine in the low lane, the enemy's in the high one.
    #[inline(always)]
    unsafe fn pair<const W: usize, const N: usize>(mine: &BitBoard<W, N>, theirs: &BitBoard<W, N>) -> __m256i {
        unsafe { _mm256_set_epi64x(theirs.words[1] as i64, theirs.words[0] as i64, mine.words[1] as i64, mine.words[0] as i64) }
    }

    #[derive(Clone, Copy)]
    struct Shifts {
        up: __m128i,
        carry: __m128i,
        one: __m128i,
        sixty_three: __m128i,
        not_left: __m256i,
        not_right: __m256i,
    }

    /// Neighbours of both 128-bit lanes at once.
    #[inline(always)]
    unsafe fn expand128(x: __m256i, s: &Shifts) -> __m256i {
        unsafe {
            // lo -> hi within each lane (hi -> lo for the right shifts).
            let lo_up = _mm256_slli_si256::<8>(x);
            let hi_down = _mm256_srli_si256::<8>(x);
            let up = _mm256_or_si256(_mm256_sll_epi64(x, s.up), _mm256_srl_epi64(lo_up, s.carry));
            let down = _mm256_or_si256(_mm256_srl_epi64(x, s.up), _mm256_sll_epi64(hi_down, s.carry));
            let l = _mm256_and_si256(x, s.not_left);
            let left = _mm256_or_si256(_mm256_srl_epi64(l, s.one), _mm256_sll_epi64(_mm256_srli_si256::<8>(l), s.sixty_three));
            let r = _mm256_and_si256(x, s.not_right);
            let right = _mm256_or_si256(_mm256_sll_epi64(r, s.one), _mm256_srl_epi64(_mm256_slli_si256::<8>(r), s.sixty_three));
            _mm256_or_si256(_mm256_or_si256(up, down), _mm256_or_si256(left, right))
        }
    }

    /// Neighbours of one board of up to three words (the fourth lane stays unused).
    #[inline(always)]
    unsafe fn expand192(x: __m256i, s: &Shifts) -> __m256i {
        unsafe {
            let zero = _mm256_setzero_si256();
            // Word i of `from_below` is word i-1 of x; word i of `from_above` is word i+1.
            let from_below = |v: __m256i| _mm256_blend_epi32::<0x03>(_mm256_permute4x64_epi64::<0x90>(v), zero);
            let from_above = |v: __m256i| _mm256_blend_epi32::<0xC0>(_mm256_permute4x64_epi64::<0x39>(v), zero);
            let up = _mm256_or_si256(_mm256_sll_epi64(x, s.up), _mm256_srl_epi64(from_below(x), s.carry));
            let down = _mm256_or_si256(_mm256_srl_epi64(x, s.up), _mm256_sll_epi64(from_above(x), s.carry));
            let l = _mm256_and_si256(x, s.not_left);
            let left = _mm256_or_si256(_mm256_srl_epi64(l, s.one), _mm256_sll_epi64(from_above(l), s.sixty_three));
            let r = _mm256_and_si256(x, s.not_right);
            let right = _mm256_or_si256(_mm256_sll_epi64(r, s.one), _mm256_srl_epi64(from_below(r), s.sixty_three));
            _mm256_or_si256(_mm256_or_si256(up, down), _mm256_or_si256(left, right))
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn voronoi<const W: usize, const N: usize>(
        grid: &Grid<W, N>,
        my_head: Point,
        enemy_head: Point,
        my_len: usize,
        en_len: usize,
        me: &AgentState,
        enemy: &AgentState,
        cells: &mut [BitBoard<W, N>; 2],
    ) -> VoronoiResult {
        unsafe {
            let ctx = &grid.ctx;
            let width = ctx.width as i64;
            let my_start = BitBoard::<W, N>::with_bit(grid.idx(my_head.x, my_head.y));
            let en_start = BitBoard::<W, N>::with_bit(grid.idx(enemy_head.x, enemy_head.y));
            let heads = my_start | en_start;
            let open = grid.safe_cells() & !heads;

            let both = |b: &BitBoard<W, N>| if W == 2 { pair(b, b) } else { load(b) };
            let shifts = Shifts {
                up: _mm_cvtsi64_si128(width),
                carry: _mm_cvtsi64_si128(64 - width),
                one: _mm_cvtsi64_si128(1),
                sixty_three: _mm_cvtsi64_si128(63),
                not_left: both(&ctx.not_left_edge),
                not_right: both(&ctx.not_right_edge),
            };
            let food = both(&grid.food);
            let zero = _mm256_setzero_si256();

            let my_delay = (me.health >= 100) as usize;
            let en_delay = (enemy.health >= 100) as usize;
            let horizon = (my_len + my_delay).max(en_len + en_delay).min(RELEASE_TURNS);
            let mut my_release = Release::new(my_len, my_delay);
            let mut en_release = Release::new(en_len, en_delay);

            let no_food = !grid.food.any();
            let (mut my_ate, mut en_ate) = (no_food, no_food);
            let (mut my_food_turn, mut en_food_turn) = (0i32, 0i32);

            // Cells freed by the two bodies this turn (never a head).
            macro_rules! release {
                () => {{
                    let mut freed = BitBoard::<W, N>::empty();
                    if let Some(cell) = my_release.step(&me.body) {
                        freed.set(grid.idx(cell.x, cell.y));
                    }
                    if let Some(cell) = en_release.step(&enemy.body) {
                        freed.set(grid.idx(cell.x, cell.y));
                    }
                    freed & !heads
                }};
            }

            let mut turn = 0usize;
            if W == 2 {
                let mut front = pair(&my_start, &en_start);
                let mut unvisited = both(&open);
                let mut adj = zero;
                let mut territory = zero;
                // Lanes that lose a contested cell: the shorter snake's, or both when the lengths are equal.
                let lane_my = _mm256_set_epi64x(0, 0, -1, -1);
                let lane_en = _mm256_set_epi64x(-1, -1, 0, 0);
                let (kill, equal) = if my_len > en_len {
                    (lane_en, zero)
                } else if en_len > my_len {
                    (lane_my, zero)
                } else {
                    (_mm256_set1_epi64x(-1), _mm256_set1_epi64x(-1))
                };
                loop {
                    turn += 1;
                    let raw = expand128(front, &shifts);
                    adj = _mm256_or_si256(adj, raw);
                    let new = _mm256_and_si256(raw, unvisited);
                    if !my_ate || !en_ate {
                        let hit = _mm256_and_si256(new, food);
                        if !my_ate && _mm256_testz_si256(hit, lane_my) == 0 {
                            my_ate = true;
                            my_food_turn = turn as i32;
                            my_release.wait += 1;
                        }
                        if !en_ate && _mm256_testz_si256(hit, lane_en) == 0 {
                            en_ate = true;
                            en_food_turn = turn as i32;
                            en_release.wait += 1;
                        }
                    }
                    front = new;
                    if turn <= RELEASE_TURNS {
                        let freed = release!();
                        if freed.any() {
                            let freed = both(&freed);
                            unvisited = _mm256_or_si256(unvisited, freed);
                            front = _mm256_or_si256(front, _mm256_and_si256(freed, adj));
                        }
                    }
                    let contested = _mm256_and_si256(front, _mm256_permute4x64_epi64::<0x4E>(front));
                    front = _mm256_andnot_si256(_mm256_and_si256(contested, kill), front);
                    unvisited = _mm256_andnot_si256(_mm256_and_si256(contested, equal), unvisited);
                    if _mm256_testz_si256(front, front) != 0 {
                        if turn >= horizon {
                            break;
                        }
                        continue;
                    }
                    territory = _mm256_or_si256(territory, front);
                    let taken = _mm256_or_si256(front, _mm256_permute4x64_epi64::<0x4E>(front));
                    unvisited = _mm256_andnot_si256(taken, unvisited);
                }
                let mut a = [0u64; 4];
                _mm256_storeu_si256(a.as_mut_ptr().cast(), territory);
                let mut mine = BitBoard::<W, N>::empty();
                let mut theirs = BitBoard::<W, N>::empty();
                mine.words[0] = a[0];
                mine.words[1] = a[1];
                theirs.words[0] = a[2];
                theirs.words[1] = a[3];
                *cells = [mine, theirs];
            } else {
                let mut my_front = load(&my_start);
                let mut en_front = load(&en_start);
                let mut unvisited = load(&open);
                let (mut my_adj, mut en_adj) = (zero, zero);
                let (mut my_terr, mut en_terr) = (zero, zero);
                loop {
                    turn += 1;
                    let my_raw = expand192(my_front, &shifts);
                    let en_raw = expand192(en_front, &shifts);
                    my_adj = _mm256_or_si256(my_adj, my_raw);
                    en_adj = _mm256_or_si256(en_adj, en_raw);
                    my_front = _mm256_and_si256(my_raw, unvisited);
                    en_front = _mm256_and_si256(en_raw, unvisited);
                    if !my_ate && _mm256_testz_si256(my_front, food) == 0 {
                        my_ate = true;
                        my_food_turn = turn as i32;
                        my_release.wait += 1;
                    }
                    if !en_ate && _mm256_testz_si256(en_front, food) == 0 {
                        en_ate = true;
                        en_food_turn = turn as i32;
                        en_release.wait += 1;
                    }
                    if turn <= RELEASE_TURNS {
                        let freed = release!();
                        if freed.any() {
                            let freed = load(&freed);
                            unvisited = _mm256_or_si256(unvisited, freed);
                            my_front = _mm256_or_si256(my_front, _mm256_and_si256(freed, my_adj));
                            en_front = _mm256_or_si256(en_front, _mm256_and_si256(freed, en_adj));
                        }
                    }
                    if my_len > en_len {
                        en_front = _mm256_andnot_si256(my_front, en_front);
                    } else if en_len > my_len {
                        my_front = _mm256_andnot_si256(en_front, my_front);
                    } else {
                        let ties = _mm256_and_si256(my_front, en_front);
                        my_front = _mm256_xor_si256(my_front, ties);
                        en_front = _mm256_xor_si256(en_front, ties);
                        unvisited = _mm256_andnot_si256(ties, unvisited);
                    }
                    let taken = _mm256_or_si256(my_front, en_front);
                    if _mm256_testz_si256(taken, taken) != 0 {
                        if turn >= horizon {
                            break;
                        }
                        continue;
                    }
                    my_terr = _mm256_or_si256(my_terr, my_front);
                    en_terr = _mm256_or_si256(en_terr, en_front);
                    unvisited = _mm256_andnot_si256(taken, unvisited);
                }
                *cells = [store(my_terr), store(en_terr)];
            }

            tally(grid, me, enemy, *cells, [my_food_turn, en_food_turn])
        }
    }
}

#[cfg(all(test, target_feature = "avx2"))]
mod tests {
    use super::*;

    /// Random self-avoiding bodies on random boards: the vector flood must equal the scalar one bit for bit.
    fn check<const W: usize, const N: usize>(w: i32, h: i32, rounds: u32) {
        let mut seed = 0x1234_5678_9abc_def1u64 ^ ((w as u64) << 8) ^ h as u64;
        let mut rand = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        for _ in 0..rounds {
            let mut used = vec![false; (w * h) as usize];
            let mut bodies = Vec::new();
            for _ in 0..2 {
                let mut p = loop {
                    let p = Point { x: rand(w as usize) as i32, y: rand(h as usize) as i32 };
                    if !used[(p.y * w + p.x) as usize] {
                        break p;
                    }
                };
                used[(p.y * w + p.x) as usize] = true;
                let mut body = vec![p];
                let target = 1 + rand(40);
                while body.len() < target {
                    let next: Vec<Point> = [(0, 1), (0, -1), (1, 0), (-1, 0)]
                        .iter()
                        .map(|&(dx, dy)| Point { x: p.x + dx, y: p.y + dy })
                        .filter(|q| q.x >= 0 && q.y >= 0 && q.x < w && q.y < h && !used[(q.y * w + q.x) as usize])
                        .collect();
                    if next.is_empty() {
                        break;
                    }
                    p = next[rand(next.len())];
                    used[(p.y * w + p.x) as usize] = true;
                    body.push(p);
                }
                if rand(5) == 0 {
                    let tail = *body.last().unwrap();
                    body.push(tail);
                }
                bodies.push(body);
            }
            let food: Vec<Point> = (0..rand(5))
                .map(|_| Point { x: rand(w as usize) as i32, y: rand(h as usize) as i32 })
                .filter(|p| !used[(p.y * w + p.x) as usize])
                .collect();
            let health = |r: usize| if r == 0 { 100 } else { 50 };
            let me = AgentState { body: FastBody::from_vec(&bodies[0]), health: health(rand(4)) };
            let en = AgentState { body: FastBody::from_vec(&bodies[1]), health: health(rand(4)) };
            let grid = Grid::<W, N>::from_state(w, h, &food, &me.body, &en.body);
            let mut a = [BitBoard::<W, N>::empty(); 2];
            let mut b = a;
            let x = voronoi_scalar(&grid, me.body.head(), en.body.head(), me.body.len(), en.body.len(), &me, &en, &mut a);
            let y = unsafe { simd::voronoi(&grid, me.body.head(), en.body.head(), me.body.len(), en.body.len(), &me, &en, &mut b) };
            assert_eq!(a, b);
            assert_eq!((x.my_food_turn, x.en_food_turn, x.my_food, x.enemy_food), (y.my_food_turn, y.en_food_turn, y.my_food, y.enemy_food));
        }
    }

    #[test]
    fn simd_matches_scalar() {
        for (w, h) in [(11, 11), (7, 7), (9, 13), (16, 8)] {
            check::<2, 128>(w, h, 20_000);
        }
        for (w, h) in [(16, 9), (13, 13), (19, 10), (11, 17)] {
            check::<3, 192>(w, h, 20_000);
        }
    }
}
