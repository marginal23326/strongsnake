//! Training-data generator for the learned eval (nn/gen.py runs it):
//!
//!   harness gen seed=N games=N board=WxH turns=1500 depth=2 teacher=6 every=12 explore=2 leaf=1 leaf_dev=15 secs=5400 out=FILE
//!               [close=0] [teacher_eat=100]
//!
//! Plays self-play games with the `base` build (both snakes at `depth`) and writes sampled positions, with how the game ended, to
//! the binary file `out` (appended; one game at a time, so a killed worker leaves whole games). It changes nothing about how the
//! engine plays except for the optional exploration: with probability `explore_pct`/100 a snake plays a random move that does not
//! die at once instead of its search's move, which keeps the positions from being only those one deterministic line reaches.
//!
//! `leaf` > 0 also records tree samples: from every sampled position, `leaf` more positions (a fraction is a chance; 2.5 = two or three) are
//! reached by playing 2 to 6 turns with both snakes making random moves that do not die at once, and each is labelled with the teacher search
//! like any other. They look like what the search's leaves look like (positions after moves nobody would play) and a game's own moves never reach
//! them. They are written after the game's own records, with flag bit 1 set; their `left` and result are those of the game they started from and
//! mean nothing for them, so train.py takes only the teacher's score as their label. The game itself is played, and its own records written,
//! exactly as with `leaf` 0 (the tree samples use random numbers of their own).
//!
//! `leaf_dev` > 0 changes how the tree samples are reached: both snakes play their search's move (at `depth`), except that one
//! move of one snake, chosen at random, is a random safe move, and every other move is one with a chance of `leaf_dev` percent. The lines then look
//! like what a search's leaves look like (good play with a few mistakes) rather than random play. 0 keeps the random lines above.
//!
//! A position is sampled every `every` turns (random phase per game, from turn 8 on). One record per position, both snakes in it:
//!
//!   header, 44 bytes, little endian
//!     0  u8   w            1  u8   h           2  u16 turn          4  u16 left (turns from here to the end of the game)
//!     6  i8   result of snake 0: +1 it won, 0 draw, -1 it lost      7  u8  flags (bit 0: the game hit the turn cap, so it was decided by length;
//!                                                                         bit 1: a tree sample, see above)
//!     8  u8   health 0     9  u8   health 1    10 u16 length 0      12 u16 length 1      14 u16 food count
//!     16 i32  score 0      20 i32  score 1     the search score at `depth` each snake's own search gave this position (from its own view)
//!     24 i32  eval 0       28 i32  eval 1      the hand-written static eval (`heuristics::evaluate`, without any learned correction) from each snake's view
//!     32 i32  teacher 0    36 i32  teacher 1   the score of a search at `teacher` (the same as `score` when teacher <= depth)
//!     40 i16  food turn 0  42 i16  food turn 1  the turn on which each snake's Voronoi front first reaches food (0 = never)
//!   then w*h u16 cells, index y*w + x (y up):
//!     bits 0-11:  0 empty, 1 food, 0x100 | k  segment k of snake 0 (k = 0 is the head), 0x200 | k  segment k of snake 1.
//!                 Where segments are stacked (just after eating, or at the start) the highest k is written: that is when the cell frees.
//!     bits 12-13: the Voronoi territory the eval uses (`heuristics::eval_voronoi`): 1 = snake 0's cell, 2 = snake 1's, 0 = nobody's.
//!                 Taken from snake 0's point of view.
//!
//! `close` > 0: the snakes do not start from the standard squares but from two random squares (one square from the edge, like the standard ones)
//! with an even head distance of at most `close` (and at least 4), so that the fight starts at once instead of after a long walk.
//!
//! `teacher_eat` (percent, default 100): the eat reward in the teacher's search, in percent of the engine's. The teacher's score is a leaf eval plus the
//! rewards for the eating on its line (some 6 to 13 territory cells for each), and the engine adds the same reward again when it searches with a net
//! trained on such a score; 0 labels positions without it. The games themselves are played as always.
//!
//! bench-depth/nn/train.py reads these files. `harness rescore` (nn/rescore.py) replaces their hand eval with the current one.
use std::{
    io::{Read, Write},
    time::Instant,
};

use snake_domain::{Direction, FoodSettings, GameState, LcgRng, Point, SNAKE_START_SIZE, SimConfig, Snake, place_initial_standard_food, simulate_turn};

use crate::{Args, Pos, alive, base, fail, init_state, winner};

mod eng {
    use snake_ai_base::{AgentState, AiConfig, decide_move, grid::Grid, heuristics::{evaluate, eval_voronoi}, model::FastBody};
    use snake_domain::{Direction, Point};

    use crate::Pos;

    fn points(v: &[(i32, i32)]) -> Vec<Point> {
        v.iter().map(|&(x, y)| Point { x, y }).collect()
    }

    /// Snake `i` of the position (as `me`), the other one, and the food.
    fn view(p: &Pos, i: usize) -> (AgentState, AgentState, Vec<Point>) {
        let agent = |s: usize| AgentState { body: FastBody::from_points(points(&p.body[s])), health: p.health[s] };
        (agent(i), agent(1 - i), points(&p.food))
    }

    /// The move and the score of a search of snake `i` at `depth`, with the eat reward at `eat_pct` percent (100 = the engine as it is).
    pub fn decide(p: &Pos, i: usize, depth: usize, eat_pct: i32) -> (Direction, i32) {
        let mut c = AiConfig::default();
        c.scores.eat_reward = (c.scores.eat_reward as i64 * eat_pct as i64 / 100) as i32;
        c.max_depth = depth;
        c.runtime.threads = 1;
        let (me, enemy, food) = view(p, i);
        let d = decide_move(me, enemy, &food, p.w, p.h, &c);
        (d.best_move, d.score)
    }

    /// Who owns each cell (0 nobody, 1 snake 0, 2 snake 1) in the Voronoi territory the eval uses, and the turn each front first reaches food.
    pub fn territory(p: &Pos) -> (Vec<u8>, i32, i32) {
        let (me, enemy, food) = view(p, 0);
        let mut grid = Grid::<3, 192>::from_state(p.w, p.h, &food, &me.body, &enemy.body);
        let (v, mine, theirs) = eval_voronoi(&mut grid, &me, &enemy);
        let owner = (0..(p.w * p.h) as usize).map(|i| if mine.get(i) { 1 } else if theirs.get(i) { 2 } else { 0 }).collect();
        (owner, v.my_food_turn, v.en_food_turn)
    }

    /// The hand-written static eval from snake `i`'s point of view, also when the engine that plays has a learned correction
    /// (prepare.py gives a build without one a `nn::hand_only` that does nothing).
    pub fn eval(p: &Pos, i: usize) -> i32 {
        let c = AiConfig::default();
        let (me, enemy, food) = view(p, i);
        let mut grid = Grid::<3, 192>::from_state(p.w, p.h, &food, &me.body, &enemy.body);
        snake_ai_base::nn::hand_only(|| evaluate(&mut grid, &me, &enemy, &c))
    }
}

const HEADER: usize = 44;
const FIRST_SAMPLE_TURN: u32 = 8;
/// A tree sample is this many turns (both snakes move) away from the game position it starts from, at least and at most.
const LEAF_TURNS: (u64, u64) = (2, 6);

struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A game that starts with the heads close: head 0 on a random square one square in from the edge, head 1 on another one at an even Manhattan distance
/// between 4 and `close`; bodies stacked on the head like the standard start; food placed the standard way. Square choices use `rng`, not the game's.
fn close_start(w: i32, h: i32, seed: u32, close: i32, rng: &mut Xorshift) -> (GameState, LcgRng) {
    let (a, b) = loop {
        let a = Point { x: 1 + (rng.next() % (w - 2) as u64) as i32, y: 1 + (rng.next() % (h - 2) as u64) as i32 };
        let near: Vec<Point> = (1..h - 1)
            .flat_map(|y| (1..w - 1).map(move |x| Point { x, y }))
            .filter(|p| {
                let d = (p.x - a.x).abs() + (p.y - a.y).abs();
                d >= 4 && d <= close && d % 2 == 0
            })
            .collect();
        if !near.is_empty() {
            break (a, near[(rng.next() % near.len() as u64) as usize]);
        }
    };
    let mut game_rng = LcgRng::new(seed);
    let snakes = vec![
        Snake::new("local", "local", vec![a; SNAKE_START_SIZE], 100),
        Snake::new("opponent", "opponent", vec![b; SNAKE_START_SIZE], 100),
    ];
    let mut food = Vec::new();
    place_initial_standard_food(&mut game_rng, w, h, &snakes, &mut food, FoodSettings::default());
    let state = GameState { turn: 0, seed: seed as u64, board: snake_domain::Board { width: w, height: h, food, snakes } };
    (state, game_rng)
}

/// Moves of snake `i` that stay on the board and do not run into a body (a tail is about to leave, so it counts as free).
fn safe_moves(p: &Pos, i: usize) -> Vec<Direction> {
    let head = p.body[i][0];
    Direction::ALL
        .into_iter()
        .filter(|d| {
            let (dx, dy) = d.vector();
            let cell = (head.0 + dx, head.1 + dy);
            cell.0 >= 0 && cell.1 >= 0 && cell.0 < p.w && cell.1 < p.h && !p.body.iter().any(|b| b[..b.len() - 1].contains(&cell))
        })
        .collect()
}

/// The position `state` after a random line of play (both snakes moving at random among the moves that do not die at once); None when a snake dies on the way.
///
/// With `searched` = Some((depth, chance)) the snakes play searched moves instead, with deviations (see the module comment).
fn leaf_line(state: &GameState, sim_rng: &LcgRng, rng: &mut Xorshift, searched: Option<(usize, f64)>) -> Option<GameState> {
    let mut s = state.clone();
    let mut lrng = sim_rng.clone();
    let turns = LEAF_TURNS.0 + rng.next() % (LEAF_TURNS.1 - LEAF_TURNS.0 + 1);
    // The one move that is always random in a searched line, so that the line leaves the game's own.
    // (Drawn only for a searched line, so that random lines use the random numbers they always did.)
    let forced = if searched.is_some() { (rng.next() % turns, (rng.next() % 2) as usize) } else { (u64::MAX, 0) };
    for step in 0..turns {
        let pos = Pos::of(&s);
        let mut intents = [Direction::Up; 2];
        for i in 0..2 {
            let safe = safe_moves(&pos, i);
            let random = match searched {
                None => true,
                Some((_, chance)) => (step, i) == forced || rng.unit() < chance,
            };
            intents[i] = if let (false, Some((depth, _))) = (random, searched) {
                eng::decide(&pos, i, depth, 100).0
            } else if safe.is_empty() {
                Direction::ALL[(rng.next() % 4) as usize]
            } else {
                safe[(rng.next() % safe.len() as u64) as usize]
            };
        }
        simulate_turn(&mut s, &intents, &mut lrng, SimConfig::default());
        if !(alive(&s, 0) && alive(&s, 1)) {
            return None;
        }
    }
    Some(s)
}

/// How the positions of a run are labelled.
#[derive(Clone, Copy)]
struct Labels {
    depth: usize,
    teacher: usize,
    teacher_eat: i32,
}

/// The record of a position: the hand eval, the teacher's score from each snake's view (a search at `teacher`, or at `depth` when there is no
/// deeper one; `scores` are the game's own searches at `depth` when it has them), and the territory.
fn sample(turn: u32, p: &Pos, scores: Option<[i32; 2]>, l: Labels) -> Vec<u8> {
    let evals = [0, 1].map(|i| eng::eval(p, i));
    let search = |at: usize, eat: i32| [0, 1].map(|i| eng::decide(p, i, at, eat).1);
    // With another eat reward the teacher is always a search of its own: the play scores carry the engine's reward.
    let teach = match scores {
        Some(s) if l.teacher <= l.depth && l.teacher_eat == 100 => s,
        _ => search(l.teacher.max(l.depth), l.teacher_eat),
    };
    let scores = scores.unwrap_or_else(|| if l.teacher_eat == 100 { teach } else { search(l.depth, 100) });
    let (owner, ft0, ft1) = eng::territory(p);
    record(turn, p, scores, evals, teach, &owner, [ft0, ft1])
}

fn record(turn: u32, p: &Pos, scores: [i32; 2], evals: [i32; 2], teacher: [i32; 2], owner: &[u8], food_turns: [i32; 2]) -> Vec<u8> {
    let (w, h, bodies, hp, food) = (p.w, p.h, &p.body, &p.health, &p.food);
    let mut r = Vec::with_capacity(HEADER + 2 * (w * h) as usize);
    r.push(w as u8);
    r.push(h as u8);
    r.extend_from_slice(&(turn.min(u16::MAX as u32) as u16).to_le_bytes());
    r.extend_from_slice(&[0u8; 2]); // left, patched at the end of the game
    r.push(0); // result, patched
    r.push(0); // flags, patched
    r.push(hp[0].clamp(0, 255) as u8);
    r.push(hp[1].clamp(0, 255) as u8);
    r.extend_from_slice(&(bodies[0].len() as u16).to_le_bytes());
    r.extend_from_slice(&(bodies[1].len() as u16).to_le_bytes());
    r.extend_from_slice(&(food.len() as u16).to_le_bytes());
    for v in scores.iter().chain(evals.iter()).chain(teacher.iter()) {
        r.extend_from_slice(&v.to_le_bytes());
    }
    for t in food_turns {
        r.extend_from_slice(&(t.clamp(0, i16::MAX as i32) as i16).to_le_bytes());
    }
    debug_assert_eq!(r.len(), HEADER);
    let mut cells = vec![0u16; (w * h) as usize];
    for &(x, y) in food {
        cells[(y * w + x) as usize] = 1;
    }
    for (s, body) in bodies.iter().enumerate() {
        for (k, &(x, y)) in body.iter().enumerate() {
            cells[(y * w + x) as usize] = ((s as u16 + 1) << 8) | k.min(255) as u16;
        }
    }
    for (c, o) in cells.iter_mut().zip(owner) {
        *c |= (*o as u16) << 12;
    }
    for c in cells {
        r.extend_from_slice(&c.to_le_bytes());
    }
    r
}

/// The position of a record. A stacked segment is not written (only the highest k of its square is), so every k without a square of its own lies
/// where the next recorded one does.
fn position(w: i32, h: i32, r: &[u8]) -> Pos {
    let mut food = Vec::new();
    let mut seen: [Vec<(usize, (i32, i32))>; 2] = [Vec::new(), Vec::new()];
    for i in 0..(w * h) as usize {
        let c = u16::from_le_bytes([r[HEADER + 2 * i], r[HEADER + 2 * i + 1]]) & 0xFFF;
        let at = (i as i32 % w, i as i32 / w);
        match c >> 8 {
            0 if c == 1 => food.push(at),
            0 => {}
            s => seen[s as usize - 1].push(((c & 0xFF) as usize, at)),
        }
    }
    let body = std::array::from_fn(|s| {
        seen[s].sort_by_key(|&(k, _)| k);
        let len = u16::from_le_bytes([r[10 + 2 * s], r[11 + 2 * s]]) as usize;
        let mut body = Vec::with_capacity(len);
        for &(k, at) in &seen[s] {
            body.resize(k + 1, at);
        }
        assert_eq!(body.len(), len, "a record whose squares do not add up to its snake's length");
        body
    });
    Pos { w, h, body, health: [r[8] as i32, r[9] as i32], food }
}

/// `harness rescore < data > data`: the same records with the hand eval, the territory and the first food turns as the `base` build computes them
/// now, so that data can be trained on with another hand eval than the one it was made with. The labels (search scores, teacher, results) stay.
pub fn rescore(args: Args) {
    args.finish();
    let mut data = Vec::new();
    std::io::stdin().read_to_end(&mut data).expect("cannot read the data");
    let (mut at, mut records, mut changed) = (0, 0u64, 0u64);
    while data.len() - at >= HEADER {
        let (w, h) = (data[at] as i32, data[at + 1] as i32);
        let size = HEADER + 2 * (w * h) as usize;
        if w == 0 || h == 0 {
            fail("not a data file");
        }
        if data.len() - at < size {
            break; // cut off by a killed worker: train.py drops it too
        }
        let r = &mut data[at..at + size];
        let pos = position(w, h, r);
        let evals = [0, 1].map(|i| eng::eval(&pos, i));
        let recorded = [24, 28].map(|o| i32::from_le_bytes(r[o..o + 4].try_into().unwrap()));
        changed += (evals != recorded) as u64;
        let (owner, ft0, ft1) = eng::territory(&pos);
        r[24..28].copy_from_slice(&evals[0].to_le_bytes());
        r[28..32].copy_from_slice(&evals[1].to_le_bytes());
        for (o, t) in [(40, ft0), (42, ft1)] {
            r[o..o + 2].copy_from_slice(&(t.clamp(0, i16::MAX as i32) as i16).to_le_bytes());
        }
        for (i, &o) in owner.iter().enumerate() {
            let c = &mut r[HEADER + 2 * i + 1]; // the high byte: bits 12-13 of the cell are its bits 4-5
            *c = (*c & 0xCF) | (o << 4);
        }
        at += size;
        records += 1;
    }
    std::io::stdout().write_all(&data).expect("cannot write the data");
    eprintln!("{records} {changed}");
}

pub fn run(mut args: Args) {
    let seed0: u32 = args.take("seed");
    let games: u32 = args.take("games");
    let (w, h) = args.board();
    let max_turns: u32 = args.take("turns");
    let depth: usize = args.take("depth");
    let teacher: usize = args.take("teacher");
    let every: u32 = args.take::<u32>("every").max(1);
    let explore: f64 = args.take::<f64>("explore") / 100.0;
    let leaf: f64 = args.take::<f64>("leaf").max(0.0);
    let leaf_dev: f64 = args.take::<f64>("leaf_dev").max(0.0) / 100.0;
    let close: i32 = args.take_or("close", 0);
    let teacher_eat: i32 = args.take_or("teacher_eat", 100);
    let max_secs: f64 = args.take("secs");
    let path: String = args.take("out");
    args.finish();
    if close != 0 && (close < 4 || w < 4 || h < 4) {
        fail("close must be 0 or at least 4");
    }
    let labels = Labels { depth, teacher, teacher_eat };
    let searched = (leaf_dev > 0.0).then_some((depth, leaf_dev));
    let mut out = std::io::BufWriter::new(std::fs::OpenOptions::new().create(true).append(true).open(&path).expect("cannot open out"));
    base::warm(w, h, depth.max(teacher));

    let started = Instant::now();
    let (mut n_games, mut n_pos, mut n_leaf) = (0u64, 0u64, 0u64);
    for g in 0..games {
        if started.elapsed().as_secs_f64() > max_secs {
            break;
        }
        let seed = seed0 + g;
        let mut rng = Xorshift(0x9E37_79B9_7F4A_7C15 ^ ((seed as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03)));
        let mut leaf_rng = Xorshift(0xC2B2_AE3D_27D4_EB4F ^ ((seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let phase = (rng.next() % every as u64) as u32;
        let (mut state, mut sim_rng) = if close > 0 {
            // Its own random numbers, so that the other streams are the same with and without it.
            close_start(w, h, seed, close, &mut Xorshift(0x1656_67B1_9E37_79F9 ^ ((seed as u64 + 1).wrapping_mul(0xA24B_AED4_963E_E407))))
        } else {
            init_state(w, h, seed)
        };
        let mut records: Vec<(u32, Vec<u8>)> = Vec::new();
        let mut leaves: Vec<(u32, Vec<u8>)> = Vec::new();
        while state.turn < max_turns && alive(&state, 0) && alive(&state, 1) {
            let pos = Pos::of(&state);
            let mut intents = [Direction::Up; 2];
            let mut scores = [0i32; 2];
            let sampled = state.turn >= FIRST_SAMPLE_TURN && (state.turn + phase) % every == 0;
            for i in 0..2 {
                (intents[i], scores[i]) = eng::decide(&pos, i, depth, 100);
                if rng.unit() < explore {
                    let safe = safe_moves(&pos, i);
                    if !safe.is_empty() {
                        intents[i] = safe[(rng.next() % safe.len() as u64) as usize];
                    }
                }
            }
            if sampled {
                records.push((state.turn, sample(state.turn, &pos, Some(scores), labels)));
                if leaf > 0.0 {
                    let count = leaf as u32 + (leaf_rng.unit() < leaf.fract()) as u32;
                    for _ in 0..count {
                        let Some(s) = leaf_line(&state, &sim_rng, &mut leaf_rng, searched) else { continue };
                        leaves.push((s.turn, sample(s.turn, &Pos::of(&s), None, labels)));
                    }
                }
            }
            simulate_turn(&mut state, &intents, &mut sim_rng, SimConfig::default());
        }
        let capped = alive(&state, 0) && alive(&state, 1);
        let result: i8 = match winner(&state) {
            Some(0) => 1,
            Some(_) => -1,
            None => 0,
        };
        // The game's own records first, then its tree samples (train.py tells the games apart by the turn going back down, and the samples by flag bit 1).
        for (is_leaf, list) in [(false, records), (true, leaves)] {
            for (turn, mut r) in list {
                let left = state.turn.saturating_sub(turn).min(u16::MAX as u32) as u16;
                r[4..6].copy_from_slice(&left.to_le_bytes());
                r[6] = result as u8;
                r[7] = capped as u8 | (is_leaf as u8) << 1;
                out.write_all(&r).unwrap();
                if is_leaf {
                    n_leaf += 1;
                } else {
                    n_pos += 1;
                }
            }
        }
        n_games += 1;
        out.flush().unwrap();
    }
    eprintln!("gen {w}x{h}: {n_games} games, {n_pos} positions (and {n_leaf} tree samples), {:.0} s", started.elapsed().as_secs_f64());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_starts_are_close_and_legal() {
        for (w, h) in [(11, 11), (16, 9)] {
            for close in [4, 6, 10] {
                let mut rng = Xorshift(12345);
                for seed in 0..300 {
                    let (s, _) = close_start(w, h, seed, close, &mut rng);
                    let (a, b) = (s.board.snakes[0].body[0], s.board.snakes[1].body[0]);
                    let d = (a.x - b.x).abs() + (a.y - b.y).abs();
                    assert!(d >= 4 && d <= close && d % 2 == 0, "head distance {d} for close {close}");
                    for p in [a, b] {
                        assert!(p.x >= 1 && p.y >= 1 && p.x <= w - 2 && p.y <= h - 2);
                    }
                    assert_eq!(s.board.snakes[0].body.len(), SNAKE_START_SIZE);
                    assert!(!s.board.food.is_empty() && s.board.food.iter().all(|f| *f != a && *f != b));
                }
            }
        }
    }
}
