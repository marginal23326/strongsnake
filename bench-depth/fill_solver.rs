//! Sealed-room fill solver (bench variant `fill`; copied into the engine by bench-depth/fill_variants.py).
//!
//! When the two snakes are in separate rooms the game is two single-snake problems: whoever runs out of safe moves first loses.
//! The search sees about 11 turns ahead, a room takes 30 to 60 turns to fill, so within its horizon a move that leaves a hole
//! looks as good as one that does not (the loss-position diagnostic: a sealed loser with an equal or bigger room used a median of
//! 75% of it before dying). This asks the question directly: for each of my moves, how many moves can I make in my room?
//!
//! The answer is a depth-first longest-path search with the real rules (my tail leaves each turn, a meal keeps it one turn and
//! resets health, health runs out) and the enemy's body as a permanent wall. Branches are tried fewest-onward-exits first
//! (Warnsdorff), under a limited-discrepancy schedule and a node budget, so it is a heuristic, not a proof.
//!
//! `prefer_fill_move` runs after the search and only replaces its move when the room is sealed and another move fills at
//! least `FILL_MARGIN` more moves.
use snake_domain::{Direction, Point};

use crate::{bitboard::BitBoard, grid::Grid, model::AgentState, search::SearchMove};

/// Nodes the solver may spend on each of my moves.
const FILL_NODES: u32 = 4000;
/// A move replaces the search's move only if it fills this many more moves.
const FILL_MARGIN: usize = 2;
/// No override while my body is shorter than this (no holes to leave yet).
const FILL_MIN_LEN: usize = 8;

/// The last this-many segments of a body leave the board within the turns the sealed test looks ahead, so they do not wall anything.
const RELEASE_H: usize = 16;
/// A path this long counts as "all the room I need".
const CAP: usize = 80;
/// Most departures from the best-first order allowed on one path.
const MAX_DISC: u32 = 40;

const MOVES: [(i32, i32, Direction, usize); 4] = [
    (0, 1, Direction::Up, 0),
    (0, -1, Direction::Down, 1),
    (-1, 0, Direction::Left, 2),
    (1, 0, Direction::Right, 3),
];

/// True when no cell can be walked to from both heads, counting every body cell that leaves within `RELEASE_H` turns as open.
/// (That makes it harder to be sealed than the static room test of the loss diagnostic, which is the point.)
pub(crate) fn is_sealed<const W: usize, const N: usize>(grid: &Grid<W, N>, me: &AgentState, enemy: &AgentState) -> bool {
    let ctx = &grid.ctx;
    let mut wall = BitBoard::<W, N>::empty();
    for body in [&me.body, &enemy.body] {
        let len = body.len();
        for j in 0..len {
            // Segment j (0 = head) is gone `len - j` turns from now.
            if j == 0 || len - j > RELEASE_H {
                let p = body.get(j);
                wall.set(grid.idx(p.x, p.y));
            }
        }
    }
    let heads = [me.body.head(), enemy.body.head()].map(|p| BitBoard::<W, N>::with_bit(grid.idx(p.x, p.y)));
    let pass = (ctx.valid_cells & !wall) | heads[0] | heads[1];
    let flood = |start: BitBoard<W, N>| {
        let mut reach = start;
        loop {
            let next = (reach | ctx.expand_neighbors(reach)) & pass;
            if next == reach {
                return reach;
            }
            reach = next;
        }
    };
    (flood(heads[0]) & flood(heads[1])).is_empty()
}

struct Fill<'a, const W: usize, const N: usize> {
    /// Neighbour cell indices of every cell (`-1` off the board).
    nbr: &'a [[i16; 4]],
    grid: &'a Grid<W, N>,
    /// Cells blocked right now: both bodies, the enemy's for good.
    occ: BitBoard<W, N>,
    food: BitBoard<W, N>,
    /// My body from tail to head, then the cells of the path walked so far; `tail` is the index of the current tail.
    trail: Vec<u16>,
    tail: usize,
    nodes: u32,
    budget: u32,
    best: usize,
    /// Set when a branch was skipped for being past the discrepancy limit (so a larger limit may find more).
    cut: bool,
}

impl<const W: usize, const N: usize> Fill<'_, W, N> {
    /// Whether the head may step onto `c` now, given its health. The tail leaves first unless the move eats (and a stacked tail
    /// stays one more turn).
    fn can_step(&self, c: u16, health: i32) -> bool {
        let eat = self.food.get(c as usize);
        if !eat && health <= 1 {
            return false;
        }
        if !self.occ.get(c as usize) {
            return true;
        }
        let tail = self.trail[self.tail];
        let stacked = self.trail.get(self.tail + 1) == Some(&tail);
        !eat && c == tail && !stacked
    }

    /// The head moves to `c`; returns the new health.
    fn step(&mut self, c: u16, health: i32) -> i32 {
        let eat = self.food.get(c as usize);
        if eat {
            self.food.unset(c as usize);
        } else {
            let tail = self.trail[self.tail];
            if self.trail.get(self.tail + 1) != Some(&tail) {
                self.occ.unset(tail as usize);
            }
            self.tail += 1;
        }
        self.occ.set(c as usize);
        self.trail.push(c);
        if eat { 100 } else { health - 1 }
    }

    /// Free cells walkable from `start` (the start itself not counted).
    fn room(&self, start: u16, free: BitBoard<W, N>) -> u32 {
        let ctx = &self.grid.ctx;
        let mut reach = BitBoard::<W, N>::with_bit(start as usize);
        loop {
            let next = (reach | ctx.expand_neighbors(reach)) & (free | reach);
            if next == reach {
                return reach.count_ones() - 1;
            }
            reach = next;
        }
    }

    /// Moves worth trying from `head`: those that cut off the least of the room first, then fewest exits first (a cell with no
    /// exit last: it ends the path). Cutting a region off for good is the way a fill leaves holes.
    fn candidates(&self, head: u16, health: i32) -> ([(u32, u8, u16); 4], usize) {
        let free = self.grid.ctx.valid_cells & !self.occ;
        let total = self.room(head, free);
        let mut out = [(0u32, 0u8, 0u16); 4];
        let mut n = 0;
        for &nb in &self.nbr[head as usize] {
            if nb < 0 {
                continue;
            }
            let c = nb as u16;
            if !self.can_step(c, health) {
                continue;
            }
            let exits = self.nbr[c as usize].iter().filter(|&&e| e >= 0 && !self.occ.get(e as usize)).count() as u8;
            let mut after = free;
            after.unset(c as usize);
            let cut = total.saturating_sub(1 + self.room(c, after));
            out[n] = (cut, if exits == 0 { 9 } else { exits }, c);
            n += 1;
        }
        out[..n].sort_unstable();
        (out, n)
    }

    fn dfs(&mut self, head: u16, health: i32, steps: usize, disc: u32) {
        if steps > self.best {
            self.best = steps;
        }
        if self.best >= CAP || self.nodes >= self.budget {
            return;
        }
        let (cands, n) = self.candidates(head, health);
        for (rank, &(_, _, c)) in cands[..n].iter().enumerate() {
            if rank as u32 > disc {
                self.cut = true;
                break;
            }
            if self.nodes >= self.budget || self.best >= CAP {
                break;
            }
            self.nodes += 1;
            let (occ, food, tail, len) = (self.occ, self.food, self.tail, self.trail.len());
            let h = self.step(c, health);
            self.dfs(c, h, steps + 1, disc - rank as u32);
            self.occ = occ;
            self.food = food;
            self.tail = tail;
            self.trail.truncate(len);
        }
    }
}

/// Moves I can make in my room after stepping to `first`, counting that step (0 if it is not a legal step).
fn fill_len<const W: usize, const N: usize>(
    grid: &Grid<W, N>,
    me: &AgentState,
    nbr: &[[i16; 4]],
    first: Point,
    budget: u32,
    max_disc: u32,
) -> usize {
    let mut fill = Fill::<W, N> {
        nbr,
        grid,
        occ: grid.occupied(),
        food: grid.food,
        trail: (0..me.body.len()).rev().map(|j| grid.idx(me.body.get(j).x, me.body.get(j).y) as u16).collect(),
        tail: 0,
        nodes: 0,
        budget,
        best: 0,
        cut: false,
    };
    let c = grid.idx(first.x, first.y) as u16;
    if !fill.can_step(c, me.health) {
        return 0;
    }
    let health = fill.step(c, me.health);
    for disc in 0..=max_disc {
        fill.cut = false;
        fill.dfs(c, health, 1, disc);
        if !fill.cut || fill.best >= CAP || fill.nodes >= fill.budget {
            break;
        }
    }
    fill.best
}

fn neighbour_table(width: i32, height: i32) -> Vec<[i16; 4]> {
    let mut table = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            table.push(MOVES.map(|(dx, dy, _, _)| {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= width || ny >= height { -1 } else { (ny * width + nx) as i16 }
            }));
        }
    }
    table
}

/// The move that fills the most room, when I am sealed in with it and the search's move fills `FILL_MARGIN` fewer; else `None`.
pub fn prefer_fill_move<const W: usize, const N: usize>(
    grid: &Grid<W, N>,
    me: &AgentState,
    enemy: &AgentState,
    searched: Option<SearchMove>,
) -> Option<SearchMove> {
    let searched = searched?;
    if me.body.len() < FILL_MIN_LEN || !is_sealed(grid, me, enemy) {
        return None;
    }
    let nbr = neighbour_table(grid.width, grid.height);
    let head = me.body.head();
    let mut moves = Vec::with_capacity(4);
    for (dx, dy, dir, dir_int) in MOVES {
        let (x, y) = (head.x + dx, head.y + dy);
        if x < 0 || y < 0 || x >= grid.width || y >= grid.height {
            continue;
        }
        let len = fill_len(grid, me, &nbr, Point { x, y }, FILL_NODES, MAX_DISC);
        if len > 0 {
            moves.push((len, SearchMove { x, y, dir, dir_int }));
        }
    }
    let current = moves.iter().find(|(_, m)| m.dir_int == searched.dir_int)?.0;
    let (best, mv) = moves.iter().copied().max_by_key(|&(len, m)| (len, m.dir_int == searched.dir_int))?;
    (current < CAP && best >= current + FILL_MARGIN).then_some(mv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::FastBody;
    use std::collections::HashSet;

    type G = Grid<2, 128>;

    fn body(cells: &[(i32, i32)]) -> FastBody {
        FastBody::from_points(cells.iter().map(|&(x, y)| Point { x, y }))
    }

    /// Board `w` x `h`; `walls` are cells of the enemy's body (its head is the last one); my body is `my`, head first.
    fn setup(w: i32, h: i32, my: &[(i32, i32)], walls: &[(i32, i32)], food: &[(i32, i32)], health: i32) -> (G, AgentState, AgentState) {
        let (me, enemy) = (body(my), body(walls));
        let food: Vec<Point> = food.iter().map(|&(x, y)| Point { x, y }).collect();
        let grid = G::from_state(w, h, &food, &me, &enemy);
        (grid, AgentState { body: me, health }, AgentState { body: enemy, health: 100 })
    }

    fn solve(grid: &G, me: &AgentState, first: (i32, i32), max_disc: u32, budget: u32) -> usize {
        fill_len(grid, me, &neighbour_table(grid.width, grid.height), Point { x: first.0, y: first.1 }, budget, max_disc)
    }

    /// An independent reference: plain recursion over the real rules, on a vector body.
    fn brute(w: i32, h: i32, my: &[(i32, i32)], walls: &HashSet<(i32, i32)>, food: &HashSet<(i32, i32)>, health: i32) -> usize {
        let mut best = 0;
        let head = my[0];
        for (dx, dy) in [(0, 1), (0, -1), (-1, 0), (1, 0)] {
            let c = (head.0 + dx, head.1 + dy);
            if c.0 < 0 || c.1 < 0 || c.0 >= w || c.1 >= h || walls.contains(&c) {
                continue;
            }
            let eat = food.contains(&c);
            if !eat && health <= 1 {
                continue;
            }
            let mut nb: Vec<(i32, i32)> = my.to_vec();
            if !eat {
                nb.pop();
            }
            if nb.contains(&c) {
                continue;
            }
            nb.insert(0, c);
            let mut f = food.clone();
            f.remove(&c);
            best = best.max(1 + brute(w, h, &nb, walls, &f, if eat { 100 } else { health - 1 }));
        }
        best
    }

    #[test]
    fn sealed_only_when_the_wall_is_closed() {
        // 9x5. The enemy's body: its head, then the wall x = 3 (minus the gap), then 16 more segments on the right. The wall
        // segments are more than 16 turns from leaving, so they hold; a body of 6 would have dissolved within the look-ahead.
        let enemy = |gap: i32| {
            let mut cells = vec![(8, 4)];
            cells.extend((0..5).filter(|&y| y != gap).map(|y| (3, y)));
            cells.extend((5..9).flat_map(|x| (0..5).map(move |y| (x, y))).filter(|&c| c != (8, 4)).take(16));
            cells
        };
        let (g, m, e) = setup(9, 5, &[(1, 0), (0, 0)], &enemy(-1), &[], 100);
        assert!(is_sealed(&g, &m, &e));
        let (g, m, e) = setup(9, 5, &[(1, 0), (0, 0)], &enemy(2), &[], 100);
        assert!(!is_sealed(&g, &m, &e));
        // A short enemy body is no wall: it is gone within the look-ahead.
        let (g, m, e) = setup(9, 5, &[(1, 0), (0, 0)], &[(8, 4), (3, 0), (3, 1), (3, 2), (3, 3), (3, 4)], &[], 100);
        assert!(!is_sealed(&g, &m, &e));
    }

    #[test]
    fn health_limits_the_path() {
        let (g, m, _) = setup(7, 5, &[(1, 1), (1, 0), (0, 0)], &[(3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (6, 4)], &[], 4);
        assert_eq!(solve(&g, &m, (1, 2), 100, 100_000), 3);
    }

    #[test]
    fn a_meal_resets_health() {
        let walls = [(3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (6, 4)];
        // Health 3 reaches only 3 moves, but food two steps ahead lets the snake go on.
        let (g, m, _) = setup(7, 5, &[(1, 1), (1, 0), (0, 0)], &walls, &[(1, 3)], 3);
        assert!(solve(&g, &m, (1, 2), 100, 100_000) > 3);
    }

    #[test]
    fn a_blocked_step_is_not_a_move_and_the_tail_cell_is() {
        let walls = [(3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (6, 4)];
        let (g, m, _) = setup(7, 5, &[(2, 1), (2, 0), (1, 0)], &walls, &[], 100);
        assert_eq!(solve(&g, &m, (3, 1), 100, 1000), 0);
        // A 2x2 loop: stepping onto the tail cell is legal and following it never ends.
        let (g, m, _) = setup(7, 5, &[(1, 1), (1, 0), (0, 0), (0, 1)], &walls, &[], 100);
        assert_eq!(solve(&g, &m, (0, 1), 100, 100_000), CAP);
        // A stacked start (a snake that just ate): the stacked tail stays one more turn.
        let (g, m, _) = setup(7, 5, &[(1, 1), (1, 0), (1, 0)], &walls, &[], 100);
        assert_eq!(solve(&g, &m, (1, 0), 100, 1000), 0);
    }

    /// Random small rooms: with no search limits the solver must equal the reference exactly; with the engine's limits it
    /// must stay close to it.
    #[test]
    fn matches_the_reference_on_random_rooms() {
        let mut seed = 12345u64;
        let mut rnd = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let (w, h) = (5, 4);
        let (mut cases, mut exact_total, mut limited_total) = (0, 0usize, 0usize);
        while cases < 300 {
            // A self-avoiding walk for my body, then some wall cells and a food cell elsewhere.
            let mut my = vec![(rnd(w as u64) as i32, rnd(h as u64) as i32)];
            for _ in 0..rnd(5) {
                let (x, y) = *my.last().unwrap();
                let (dx, dy) = [(0, 1), (0, -1), (-1, 0), (1, 0)][rnd(4) as usize];
                let c = (x + dx, y + dy);
                if c.0 >= 0 && c.1 >= 0 && c.0 < w && c.1 < h && !my.contains(&c) {
                    my.push(c);
                }
            }
            let mut walls: HashSet<(i32, i32)> = HashSet::new();
            for _ in 0..rnd(4) + 2 {
                let c = (rnd(w as u64) as i32, rnd(h as u64) as i32);
                if !my.contains(&c) {
                    walls.insert(c);
                }
            }
            if walls.is_empty() {
                continue;
            }
            // No food here: a meal resets health to 100 and the reference would walk for ever; food has its own test.
            let food: HashSet<(i32, i32)> = HashSet::new();
            let health = 6 + rnd(8) as i32;
            let wall_vec: Vec<_> = walls.iter().copied().collect();
            let food_vec: Vec<_> = food.iter().copied().collect();
            let (g, m, _) = setup(w, h, &my, &wall_vec, &food_vec, health);
            let want = brute(w, h, &my, &walls, &food, health);
            if want >= CAP {
                continue;
            }
            // `solve` takes the first step as an argument: take the best over the four, which is what `brute` is.
            let head = my[0];
            let best_of = |max_disc: u32, budget: u32| {
                [(0, 1), (0, -1), (-1, 0), (1, 0)]
                    .iter()
                    .map(|&(dx, dy)| {
                        let c = (head.0 + dx, head.1 + dy);
                        if c.0 < 0 || c.1 < 0 || c.0 >= w || c.1 >= h { 0 } else { solve(&g, &m, c, max_disc, budget) }
                    })
                    .max()
                    .unwrap()
            };
            let exact = best_of(1000, 5_000_000);
            assert_eq!(exact, want, "body {my:?} walls {walls:?} food {food:?} health {health}");
            exact_total += want;
            limited_total += best_of(MAX_DISC, FILL_NODES);
            cases += 1;
        }
        println!("limited solver reaches {:.1}% of the optimum over {cases} rooms", 100.0 * limited_total as f64 / exact_total as f64);
        assert!(limited_total * 100 >= exact_total * 97);
    }
}
