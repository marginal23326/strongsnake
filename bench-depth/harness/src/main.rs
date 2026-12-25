//! Plays two builds of the engine against each other or generates training data. `base` and `cand` are the repo's `crates/` with the variants
//! chosen for ../prepare.py applied. Arguments are `key=value`; an unknown or missing one stops with a message.
//!
//!   harness match seed=N pairs=N board=WxH turns=N a=ENGINE:DEPTH b=ENGINE:DEPTH secs=S      (run.py calls this)
//!   harness gen   ...training positions, see datagen.rs                                       (nn/gen.py calls this)
//!   harness rescore  < data > data: the hand eval of recorded positions computed again (nn/rescore.py)
//!   harness cost  ...nodes and time per node of both builds on the same positions, see cost.rs
//!
//! ENGINE is `base` or `cand`. DEPTH is a number, or `7~8` for a time-matched mix (each move is searched at 8 with a probability that makes
//! the side's average time per move equal its opponent's, see `Clock`); `@N` after it gives the side N search threads (`6@2`), else 1.
//!
//! Every seed is played twice with the sides swapped, and one line is printed per seed:
//!   PAIR seed w h  r1 r2 turns1 turns2 | A: moves secs depth_sum max_secs | B: the same | end1 end2
//! r is A's result (1, 0.5, 0); end is `<A's death><B's death>:A's length:B's length` with W wall, S starved, B body, H head-on, - alive.
use std::{collections::HashMap, str::FromStr, time::Instant};

use snake_domain::{
    Board, Direction, FoodSettings, GameState, LcgRng, SNAKE_START_SIZE, SimConfig, Snake, place_initial_standard_food, simulate_turn,
    standard_start_points,
};

mod cost;
mod datagen;

/// The `key=value` arguments of a mode. Each is taken once; `finish` rejects what is left.
struct Args(HashMap<String, String>);

impl Args {
    fn new(args: &[String]) -> Self {
        Args(args.iter().map(|a| a.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())).unwrap_or_else(|| fail(&format!("expected key=value, got {a}")))).collect())
    }

    fn take<T: FromStr>(&mut self, key: &str) -> T {
        let v = self.0.remove(key).unwrap_or_else(|| fail(&format!("missing {key}=")));
        v.parse().unwrap_or_else(|_| fail(&format!("bad value in {key}={v}")))
    }

    fn take_or<T: FromStr>(&mut self, key: &str, default: T) -> T {
        if self.0.contains_key(key) { self.take(key) } else { default }
    }

    fn board(&mut self) -> (i32, i32) {
        let v: String = self.take("board");
        v.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))).unwrap_or_else(|| fail("board must be WxH"))
    }

    fn finish(self) {
        if !self.0.is_empty() {
            fail(&format!("unknown arguments: {:?}", self.0.keys().collect::<Vec<_>>()));
        }
    }
}

fn fail(message: &str) -> ! {
    eprintln!("harness: {message} (see the top of bench-depth/harness/src/main.rs)");
    std::process::exit(2);
}

/// A position in plain coordinates: each engine build has its own types.
struct Pos {
    w: i32,
    h: i32,
    body: [Vec<(i32, i32)>; 2],
    health: [i32; 2],
    food: Vec<(i32, i32)>,
}

impl Pos {
    fn of(state: &GameState) -> Self {
        let snakes = &state.board.snakes;
        Pos {
            w: state.board.width,
            h: state.board.height,
            body: std::array::from_fn(|i| snakes[i].body.iter().map(|p| (p.x, p.y)).collect()),
            health: std::array::from_fn(|i| snakes[i].health),
            food: state.board.food.iter().map(|p| (p.x, p.y)).collect(),
        }
    }
}

/// 0 up, 1 down, 2 left, 3 right: how a move crosses from an engine build to the harness.
fn direction(code: u8) -> Direction {
    [Direction::Up, Direction::Down, Direction::Left, Direction::Right][code as usize]
}

/// One module per engine build.
macro_rules! engine {
    ($m:ident, $ai:ident, $dom:ident) => {
        mod $m {
            use $ai::{AgentState, AiConfig, decide_move, model::FastBody, warm_up_runtime};
            use $dom::{Direction, Point};

            use super::Pos;

            fn cfg(depth: usize, threads: usize) -> AiConfig {
                let mut c = AiConfig::default();
                c.max_depth = depth;
                c.runtime.threads = threads;
                c
            }

            pub fn warm(w: i32, h: i32, depth: usize) {
                warm_up_runtime(w, h, &cfg(depth, 1));
            }

            /// The move of snake `i` (see `direction`) and the nodes the search needed.
            pub fn decide(p: &Pos, i: usize, depth: usize, threads: usize) -> (u8, u64) {
                let points = |v: &[(i32, i32)]| v.iter().map(|&(x, y)| Point { x, y }).collect::<Vec<_>>();
                let agent = |s: usize| AgentState { body: FastBody::from_points(points(&p.body[s])), health: p.health[s] };
                let d = decide_move(agent(i), agent(1 - i), &points(&p.food), p.w, p.h, &cfg(depth, threads));
                let code = match d.best_move {
                    Direction::Up => 0,
                    Direction::Down => 1,
                    Direction::Left => 2,
                    Direction::Right => 3,
                };
                (code, d.search_nodes)
            }
        }
    };
}

engine!(base, snake_ai_base, snake_domain);
engine!(cand, snake_ai_cand, snake_domain_cand);

/// The standard start (heads an even distance apart, bodies stacked on one square) and food, from the seed.
fn init_state(width: i32, height: i32, seed: u32) -> (GameState, LcgRng) {
    let mut rng = LcgRng::new(seed);
    let p = standard_start_points(&mut rng, width, height, 2).expect("board too small for two snakes");
    let snakes = vec![
        Snake::new("local", "local", vec![p[0]; SNAKE_START_SIZE], 100),
        Snake::new("opponent", "opponent", vec![p[1]; SNAKE_START_SIZE], 100),
    ];
    let mut state = GameState { turn: 0, seed: seed as u64, board: Board { width, height, food: Vec::new(), snakes } };
    let snakes = state.board.snakes.clone();
    place_initial_standard_food(&mut rng, width, height, &snakes, &mut state.board.food, FoodSettings::default());
    (state, rng)
}

fn alive(state: &GameState, i: usize) -> bool {
    state.board.snakes[i].alive && !state.board.snakes[i].body.is_empty()
}

/// Which snake won a finished game: the survivor, or the longer one when both are alive at the turn cap.
fn winner(state: &GameState) -> Option<usize> {
    let len = |i: usize| state.board.snakes[i].body.len();
    match (alive(state, 0), alive(state, 1)) {
        (true, false) => Some(0),
        (false, true) => Some(1),
        (true, true) if len(0) > len(1) => Some(0),
        (true, true) if len(1) > len(0) => Some(1),
        _ => None,
    }
}

/// A fixed depth (`8`) or a time-matched mix of two (`7~8`), and the search threads.
#[derive(Clone, Copy)]
struct DepthSpec {
    lo: usize,
    hi: usize,
    threads: usize,
}

#[derive(Clone, Copy)]
struct Player {
    cand: bool,
    spec: DepthSpec,
}

impl FromStr for Player {
    type Err = ();

    /// `base:6`, `cand:7~8@2`
    fn from_str(s: &str) -> Result<Self, ()> {
        let (engine, depth) = s.split_once(':').ok_or(())?;
        let (depth, threads) = depth.split_once('@').unwrap_or((depth, "1"));
        let (lo, hi) = depth.split_once('~').unwrap_or((depth, depth));
        let n = |x: &str| x.parse::<usize>().ok().filter(|&n| n > 0).ok_or(());
        let cand = match engine {
            "cand" => true,
            "base" => false,
            _ => return Err(()),
        };
        Ok(Player { cand, spec: DepthSpec { lo: n(lo)?, hi: n(hi)?, threads: n(threads)? } })
    }
}

/// Thinking time per side (0 = A, 1 = B) and depth class (0 = lo, 1 = hi) so far, and the share of moves each side searches at `hi`.
/// WHICH moves get `hi` is a random draw that does not look at the position or at the clocks: letting the second mover see how long the
/// first one just thought, and spend `hi` on exactly the expensive positions, is worth about +4 Elo even for two identical engines.
struct Clock {
    time: [[f64; 2]; 2],
    moves: [[u64; 2]; 2],
    hi_share: [f64; 2],
    rng: u64,
}

impl Clock {
    fn new() -> Self {
        Clock { time: [[0.0; 2]; 2], moves: [[0; 2]; 2], hi_share: [0.5; 2], rng: 0x9E37_79B9_7F4A_7C15 }
    }

    /// True when this move of `side` is to be searched at its `hi` depth (xorshift64*).
    fn draw_hi(&mut self, side: usize) -> bool {
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64) < self.hi_share[side]
    }

    fn record(&mut self, side: usize, hi: bool, secs: f64) {
        self.time[side][hi as usize] += secs;
        self.moves[side][hi as usize] += 1;
    }

    fn mean(&self, side: usize, class: usize) -> Option<f64> {
        (self.moves[side][class] >= 30).then(|| self.time[side][class] / self.moves[side][class] as f64)
    }

    fn mean_all(&self, side: usize) -> Option<f64> {
        let n = self.moves[side][0] + self.moves[side][1];
        (n >= 60).then(|| (self.time[side][0] + self.time[side][1]) / n as f64)
    }

    /// Between pairs: each side's `hi` share makes its average time per move equal to its opponent's
    /// (share = (target - mean lo) / (mean hi - mean lo), clamped to 0..=1; 0.5 until there are enough moves to know).
    fn retune(&mut self) {
        for side in 0..2 {
            if let (Some(lo), Some(hi), Some(target)) = (self.mean(side, 0), self.mean(side, 1), self.mean_all(1 - side)) {
                if hi > lo {
                    self.hi_share[side] = ((target - lo) / (hi - lo)).clamp(0.0, 1.0);
                }
            }
        }
    }
}

#[derive(Default)]
struct Side {
    moves: u64,
    secs: f64,
    depth_sum: u64,
    max_secs: f64,
}

/// Plays one game in which side `sides[i]` (0 = A, 1 = B) controls snake `i`, adding to that side's totals.
/// Returns the final state, how each snake died (`-` if it did not) and each snake's length (a dead one's as its last turn began).
fn play(seed: u32, w: i32, h: i32, players: [Player; 2], sides: [usize; 2], max_turns: u32, stats: &mut [Side; 2], clock: &mut Clock) -> (GameState, [char; 2], [usize; 2]) {
    let (mut state, mut rng) = init_state(w, h, seed);
    let mut death = ['-'; 2];
    let mut len = [SNAKE_START_SIZE; 2];
    while state.turn < max_turns && alive(&state, 0) && alive(&state, 1) {
        let pos = Pos::of(&state);
        len = [pos.body[0].len(), pos.body[1].len()];
        let mut intents = [Direction::Up; 2];
        for i in 0..2 {
            let side = sides[i];
            let Player { cand, spec } = players[side];
            let hi = spec.lo == spec.hi || clock.draw_hi(side);
            let depth = if hi { spec.hi } else { spec.lo };
            let t = Instant::now();
            let (code, _) = if cand { cand::decide(&pos, i, depth, spec.threads) } else { base::decide(&pos, i, depth, spec.threads) };
            let secs = t.elapsed().as_secs_f64();
            clock.record(side, hi, secs);
            let s = &mut stats[side];
            s.moves += 1;
            s.secs += secs;
            s.max_secs = s.max_secs.max(secs);
            s.depth_sum += depth as u64;
            intents[i] = direction(code);
        }
        let summary = simulate_turn(&mut state, &intents, &mut rng, SimConfig::default());
        for dead in &summary.dead {
            let i = state.board.snakes.iter().position(|s| s.id.0 == dead.snake_id.0).unwrap();
            death[i] = match &*dead.reason {
                "Wall" => 'W',
                "Starvation" => 'S',
                "Body" => 'B',
                "Head" => 'H',
                _ => '?',
            };
        }
    }
    for i in 0..2 {
        if death[i] == '-' {
            len[i] = state.board.snakes[i].body.len();
        }
    }
    (state, death, len)
}

fn run_match(mut args: Args) {
    let seed0: u32 = args.take("seed");
    let pairs: u32 = args.take("pairs");
    let (w, h) = args.board();
    let max_turns: u32 = args.take("turns");
    let players: [Player; 2] = [args.take("a"), args.take("b")];
    let max_secs: f64 = args.take("secs");
    args.finish();
    let deepest = players[0].spec.hi.max(players[1].spec.hi);
    base::warm(w, h, deepest);
    cand::warm(w, h, deepest);
    let mut clock = Clock::new();

    let started = Instant::now();
    for i in 0..pairs {
        // Stop between pairs, so every finished seed is a complete, side-swapped pair.
        if started.elapsed().as_secs_f64() > max_secs {
            break;
        }
        clock.retune();
        let seed = seed0 + i;
        let mut stats = [Side::default(), Side::default()]; // [A, B]
        let (mut score_a, mut turns, mut ends) = ([0.0f64; 2], [0u32; 2], [String::new(), String::new()]);
        // Game 0: A is snake 0. Game 1: A is snake 1.
        for a_is in 0..2 {
            let sides = [a_is, 1 - a_is];
            let (state, death, len) = play(seed, w, h, players, sides, max_turns, &mut stats, &mut clock);
            score_a[a_is] = match winner(&state) {
                Some(x) if x == a_is => 1.0,
                Some(_) => 0.0,
                None => 0.5,
            };
            turns[a_is] = state.turn;
            // `a_is` is also the snake A controls in this game.
            ends[a_is] = format!("{}{}:{}:{}", death[a_is], death[1 - a_is], len[a_is], len[1 - a_is]);
        }
        let [a, b] = &stats;
        println!(
            "PAIR {seed} {w} {h} {} {} {} {} | {} {:.6} {} {:.6} | {} {:.6} {} {:.6} | {} {}",
            score_a[0], score_a[1], turns[0], turns[1],
            a.moves, a.secs, a.depth_sum, a.max_secs,
            b.moves, b.secs, b.depth_sum, b.max_secs,
            ends[0], ends[1],
        );
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some((mode, rest)) = argv.split_first() else { fail("usage: harness match|gen|cost key=value ...") };
    let args = Args::new(rest);
    match mode.as_str() {
        "match" => run_match(args),
        "gen" => datagen::run(args),
        "rescore" => datagen::rescore(args),
        "cost" => cost::run(args),
        _ => fail("the mode is match, gen, rescore or cost"),
    }
}
