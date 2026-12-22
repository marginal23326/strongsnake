//! Training-data generator for a learned evaluation: `harness gen <seed0> <games> <w> <h> <max_turns> <depth> <teacher> <every> <explore_pct> <leaf> <max_secs> <out> [<leaf_dev>]`.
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
//! `leaf_dev` (optional, default 0) > 0 changes how the tree samples are reached: both snakes play their search's move (at `depth`), except that one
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
//!                 Taken from snake 0's point of view; the file's `asym` count at the end of the run says how often snake 1's view differed.
//!
//! Optional variety for the games themselves (all off by default; with them off the output is byte for byte what it was):
//!
//!   `weak_depth` > 0 and `weak_pct`: in `weak_pct` percent of the games (chosen at random) one snake, also chosen at random, searches only to
//!   `weak_depth` for the whole game, so the game is a mismatch and goes through positions that two equal snakes seldom reach. The records are the
//!   same: on a sampled position the score fields are still the searches at `depth` of both snakes (an extra search for the weak one), the teacher is
//!   unchanged, so only the positions differ.
//!
//!   `close` > 0: the snakes do not start from the standard squares but from two random squares (one square from the edge, like the standard ones)
//!   with an even head distance of at most `close` (and at least 4), so that the fight starts at once instead of after a long walk.
//!
//! `teacher_eat_pct` (default 100): the eat reward in the teacher's search, in percent of the engine's. The teacher's score is a leaf eval plus the
//! rewards for the eating on its line (some 6 to 13 territory cells for each), and the engine adds the same reward again when it searches with a net
//! trained on such a score; 0 labels positions without it. The games themselves are played as always.
//!
//! bench-depth/nn/train.py reads these files.
use std::io::Write;
use std::time::Instant;

use snake_domain::{Direction, FoodSettings, GameState, LcgRng, Point, SNAKE_START_SIZE, SimConfig, Snake, place_initial_standard_food, simulate_turn};

use crate::{Start, base, init_state};

mod eng {
    use snake_ai_base::{AgentState, AiConfig, decide_move, grid::Grid, heuristics::{evaluate, eval_voronoi}, model::FastBody};
    use snake_domain::{Direction, Point};

    fn points(v: &[(i32, i32)]) -> Vec<Point> {
        v.iter().map(|&(x, y)| Point { x, y }).collect()
    }

    fn cfg(depth: usize, eat_pct: i32) -> AiConfig {
        let mut c = AiConfig::default();
        c.scores.eat_reward = (c.scores.eat_reward as i64 * eat_pct as i64 / 100) as i32;
        c.max_depth = depth;
        c.runtime.threads = 1;
        c
    }

    /// The move and the score of the search at `depth`, with the eat reward at `eat_pct` percent (100 = the engine as it is).
    #[allow(clippy::too_many_arguments)]
    pub fn decide(me: &[(i32, i32)], me_hp: i32, en: &[(i32, i32)], en_hp: i32, food: &[(i32, i32)], w: i32, h: i32, depth: usize, eat_pct: i32) -> (Direction, i32) {
        let c = cfg(depth, eat_pct);
        let m = AgentState { body: FastBody::from_points(points(me)), health: me_hp };
        let e = AgentState { body: FastBody::from_points(points(en)), health: en_hp };
        let d = decide_move(m, e, &points(food), w, h, &c);
        (d.best_move, d.score)
    }

    /// Who owns each cell (0 nobody, 1 `me`, 2 the other) in the Voronoi territory the eval uses, and the turn each front first reaches food.
    pub fn territory(me: &[(i32, i32)], me_hp: i32, en: &[(i32, i32)], en_hp: i32, food: &[(i32, i32)], w: i32, h: i32) -> (Vec<u8>, i32, i32) {
        let m = AgentState { body: FastBody::from_points(points(me)), health: me_hp };
        let e = AgentState { body: FastBody::from_points(points(en)), health: en_hp };
        let mut grid = Grid::<7, 448>::from_state(w, h, &points(food), &m.body, &e.body);
        let (v, mine, theirs) = eval_voronoi(&mut grid, &m, &e);
        let owner = (0..(w * h) as usize).map(|i| if mine.get(i) { 1 } else if theirs.get(i) { 2 } else { 0 }).collect();
        (owner, v.my_food_turn, v.en_food_turn)
    }

    /// The static eval from `me`'s point of view.
    pub fn eval(me: &[(i32, i32)], me_hp: i32, en: &[(i32, i32)], en_hp: i32, food: &[(i32, i32)], w: i32, h: i32) -> i32 {
        let c = AiConfig::default();
        let m = AgentState { body: FastBody::from_points(points(me)), health: me_hp };
        let e = AgentState { body: FastBody::from_points(points(en)), health: en_hp };
        let mut grid = Grid::<7, 448>::from_state(w, h, &points(food), &m.body, &e.body);
        // The hand eval alone, also when the engine that plays has a learned correction (prepare.sh sets `has_nn` then).
        #[cfg(has_nn)]
        return snake_ai_base::nn::hand_only(|| evaluate(&mut grid, &m, &e, &c));
        #[cfg(not(has_nn))]
        evaluate(&mut grid, &m, &e, &c)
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
fn safe_moves(bodies: &[Vec<(i32, i32)>], i: usize, w: i32, h: i32) -> Vec<Direction> {
    let head = bodies[i][0];
    Direction::ALL
        .into_iter()
        .filter(|d| {
            let (dx, dy) = d.vector();
            let cell = (head.0 + dx, head.1 + dy);
            cell.0 >= 0 && cell.1 >= 0 && cell.0 < w && cell.1 < h && !bodies.iter().any(|b| b[..b.len() - 1].contains(&cell))
        })
        .collect()
}

/// The position `state` after a random line of play (both snakes moving at random among the moves that do not die at once); None when a snake dies on the way.
///
/// With `searched` = Some((depth, chance)) the snakes play searched moves instead, with deviations (see the module comment).
fn leaf_line(
    state: &snake_domain::GameState, sim_rng: &snake_domain::LcgRng, rng: &mut Xorshift, w: i32, h: i32, searched: Option<(usize, f64)>,
) -> Option<snake_domain::GameState> {
    let mut s = state.clone();
    let mut lrng = sim_rng.clone();
    let turns = LEAF_TURNS.0 + rng.next() % (LEAF_TURNS.1 - LEAF_TURNS.0 + 1);
    // The one move that is always random in a searched line, so that the line leaves the game's own.
    // (Drawn only for a searched line, so that random lines use the random numbers they always did.)
    let forced = if searched.is_some() { (rng.next() % turns, (rng.next() % 2) as usize) } else { (u64::MAX, 0) };
    for step in 0..turns {
        let bodies: Vec<Vec<(i32, i32)>> = s.board.snakes.iter().map(|x| x.body.iter().map(|p| (p.x, p.y)).collect()).collect();
        let food: Vec<(i32, i32)> = s.board.food.iter().map(|p| (p.x, p.y)).collect();
        let hp: Vec<i32> = s.board.snakes.iter().map(|x| x.health).collect();
        let mut intents = [Direction::Up; 2];
        for i in 0..2 {
            let safe = safe_moves(&bodies, i, w, h);
            let random = match searched {
                None => true,
                Some((_, chance)) => (step, i) == forced || rng.unit() < chance,
            };
            intents[i] = if let (false, Some((depth, _))) = (random, searched) {
                eng::decide(&bodies[i], hp[i], &bodies[1 - i], hp[1 - i], &food, w, h, depth, 100).0
            } else if safe.is_empty() {
                Direction::ALL[(rng.next() % 4) as usize]
            } else {
                safe[(rng.next() % safe.len() as u64) as usize]
            };
        }
        simulate_turn(&mut s, &intents, &mut lrng, SimConfig::default());
        if s.board.snakes.iter().filter(|x| x.alive && !x.body.is_empty()).count() != 2 {
            return None;
        }
    }
    Some(s)
}

/// The record of a position: the hand eval, the teacher's score from each snake's view (a search at `teacher`, or at `depth` when there is no deeper one;
/// `scores` are the game's own searches at `depth` when it has them), and the territory. `asym` counts how often the two views' territories differ.
#[allow(clippy::too_many_arguments)]
fn sample(
    turn: u32, w: i32, h: i32, bodies: &[Vec<(i32, i32)>], hp: &[i32], food: &[(i32, i32)], scores: Option<[i32; 2]>, depth: usize, teacher: usize, teacher_eat: i32, asym: &mut u64,
) -> Vec<u8> {
    let evals = [0, 1].map(|i| eng::eval(&bodies[i], hp[i], &bodies[1 - i], hp[1 - i], food, w, h));
    let search = |at: usize, eat: i32| [0, 1].map(|i| eng::decide(&bodies[i], hp[i], &bodies[1 - i], hp[1 - i], food, w, h, at, eat).1);
    // With another eat reward the teacher is always a search of its own: the play scores carry the engine's reward.
    let teach = match scores {
        Some(s) if teacher <= depth && teacher_eat == 100 => s,
        _ => search(teacher.max(depth), teacher_eat),
    };
    let scores = scores.unwrap_or_else(|| if teacher_eat == 100 { teach } else { search(depth, 100) });
    let (owner, ft0, ft1) = eng::territory(&bodies[0], hp[0], &bodies[1], hp[1], food, w, h);
    // The same territory from snake 1's side must be the mirror image (counts: how often it is not).
    let (back, bt1, bt0) = eng::territory(&bodies[1], hp[1], &bodies[0], hp[0], food, w, h);
    let mirror = |o: u8| match o { 1 => 2, 2 => 1, x => x };
    if back.iter().map(|&o| mirror(o)).ne(owner.iter().copied()) || (bt0, bt1) != (ft0, ft1) {
        *asym += 1;
    }
    record(turn, w, h, bodies, hp, food, scores, evals, teach, &owner, [ft0, ft1])
}

#[allow(clippy::too_many_arguments)]
fn record(
    turn: u32, w: i32, h: i32, bodies: &[Vec<(i32, i32)>], hp: &[i32], food: &[(i32, i32)], scores: [i32; 2], evals: [i32; 2], teacher: [i32; 2],
    owner: &[u8], food_turns: [i32; 2],
) -> Vec<u8> {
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

pub fn run(a: &[String]) {
    if a.len() < 14 || a.len() > 19 {
        eprintln!("usage: harness gen <seed0> <games> <w> <h> <max_turns> <depth> <teacher> <every> <explore_pct> <leaf> <max_secs> <out> [<leaf_dev> [<weak_depth> <weak_pct> [<close> [<teacher_eat_pct>]]]]");
        std::process::exit(2);
    }
    let seed0: u32 = a[2].parse().unwrap();
    let games: u32 = a[3].parse().unwrap();
    let (w, h): (i32, i32) = (a[4].parse().unwrap(), a[5].parse().unwrap());
    let max_turns: u32 = a[6].parse().unwrap();
    let depth: usize = a[7].parse().unwrap();
    let teacher: usize = a[8].parse().unwrap();
    let every: u32 = a[9].parse::<u32>().unwrap().max(1);
    let explore: f64 = a[10].parse::<f64>().unwrap() / 100.0;
    let leaf: f64 = a[11].parse::<f64>().unwrap().max(0.0);
    let max_secs: f64 = a[12].parse().unwrap();
    let leaf_dev: f64 = a.get(14).map_or(0.0, |v| v.parse::<f64>().unwrap().max(0.0) / 100.0);
    let weak_depth: usize = a.get(15).map_or(0, |v| v.parse().unwrap());
    let weak_pct: f64 = a.get(16).map_or(0.0, |v| v.parse::<f64>().unwrap().clamp(0.0, 100.0) / 100.0);
    let close: i32 = a.get(17).map_or(0, |v| v.parse().unwrap());
    let teacher_eat: i32 = a.get(18).map_or(100, |v| v.parse().unwrap());
    assert!(weak_depth == 0 || weak_depth < depth, "weak_depth must be below depth");
    assert!(close == 0 || (close >= 4 && w >= 4 && h >= 4), "close must be at least 4");
    let searched = (leaf_dev > 0.0).then_some((depth, leaf_dev));
    let mut out = std::io::BufWriter::new(std::fs::OpenOptions::new().create(true).append(true).open(&a[13]).expect("cannot open out"));
    base::warm(w, h, depth.max(teacher));

    let started = Instant::now();
    let (mut n_games, mut n_pos, mut n_leaf, mut asym) = (0u64, 0u64, 0u64, 0u64);
    for g in 0..games {
        if started.elapsed().as_secs_f64() > max_secs {
            break;
        }
        let seed = seed0 + g;
        let mut rng = Xorshift(0x9E37_79B9_7F4A_7C15 ^ ((seed as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03)));
        let mut leaf_rng = Xorshift(0xC2B2_AE3D_27D4_EB4F ^ ((seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let phase = (rng.next() % every as u64) as u32;
        // Their own random numbers, drawn only when an option is on, so the game's and the tree samples' are the same as ever.
        let mut opt_rng = Xorshift(0x1656_67B1_9E37_79F9 ^ ((seed as u64 + 1).wrapping_mul(0xA24B_AED4_963E_E407)));
        let weak_side = (weak_depth > 0 && opt_rng.unit() < weak_pct).then(|| (opt_rng.next() % 2) as usize);
        let (mut state, mut sim_rng) = if close > 0 { close_start(w, h, seed, close, &mut opt_rng) } else { init_state(w, h, Start::Standard, seed) };
        let mut records: Vec<(u32, Vec<u8>)> = Vec::new();
        let mut leaves: Vec<(u32, Vec<u8>)> = Vec::new();
        while state.turn < max_turns && state.board.snakes.iter().filter(|s| s.alive && !s.body.is_empty()).count() == 2 {
            let food: Vec<(i32, i32)> = state.board.food.iter().map(|p| (p.x, p.y)).collect();
            let bodies: Vec<Vec<(i32, i32)>> = state.board.snakes.iter().map(|s| s.body.iter().map(|p| (p.x, p.y)).collect()).collect();
            let hp: Vec<i32> = state.board.snakes.iter().map(|s| s.health).collect();
            let mut intents = [Direction::Up; 2];
            let mut scores = [0i32; 2];
            let sampled = state.turn >= FIRST_SAMPLE_TURN && (state.turn + phase) % every == 0;
            for i in 0..2 {
                let weak = weak_side == Some(i);
                let (mv, mut score) = eng::decide(&bodies[i], hp[i], &bodies[1 - i], hp[1 - i], &food, w, h, if weak { weak_depth } else { depth }, 100);
                if weak && sampled {
                    score = eng::decide(&bodies[i], hp[i], &bodies[1 - i], hp[1 - i], &food, w, h, depth, 100).1;
                }
                intents[i] = mv;
                scores[i] = score;
                if rng.unit() < explore {
                    let safe = safe_moves(&bodies, i, w, h);
                    if !safe.is_empty() {
                        intents[i] = safe[(rng.next() % safe.len() as u64) as usize];
                    }
                }
            }
            if sampled {
                records.push((state.turn, sample(state.turn, w, h, &bodies, &hp, &food, Some(scores), depth, teacher, teacher_eat, &mut asym)));
                if leaf > 0.0 {
                    let count = leaf as u32 + (leaf_rng.unit() < leaf.fract()) as u32;
                    for _ in 0..count {
                        let Some(s) = leaf_line(&state, &sim_rng, &mut leaf_rng, w, h, searched) else { continue };
                        let lfood: Vec<(i32, i32)> = s.board.food.iter().map(|p| (p.x, p.y)).collect();
                        let lbodies: Vec<Vec<(i32, i32)>> = s.board.snakes.iter().map(|x| x.body.iter().map(|p| (p.x, p.y)).collect()).collect();
                        let lhp: Vec<i32> = s.board.snakes.iter().map(|x| x.health).collect();
                        leaves.push((s.turn, sample(s.turn, w, h, &lbodies, &lhp, &lfood, None, depth, teacher, teacher_eat, &mut asym)));
                    }
                }
            }
            simulate_turn(&mut state, &intents, &mut sim_rng, SimConfig::default());
        }
        let alive = |i: usize| state.board.snakes[i].alive && !state.board.snakes[i].body.is_empty();
        let len = |i: usize| state.board.snakes[i].body.len();
        let capped = alive(0) && alive(1);
        let result: i8 = match (alive(0), alive(1)) {
            (true, false) => 1,
            (false, true) => -1,
            (true, true) if len(0) > len(1) => 1,
            (true, true) if len(1) > len(0) => -1,
            _ => 0,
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
    eprintln!("gen {w}x{h}: {n_games} games, {n_pos} positions (and {n_leaf} tree samples), {asym} with a territory that differs between the two snakes' views, {:.0} s", started.elapsed().as_secs_f64());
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
