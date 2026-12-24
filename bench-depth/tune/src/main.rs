//! Persistent match worker for spsa.py. `tune info` prints the tunable parameters (name, default, step). Otherwise each stdin line
//! `depth seed pairs boards | A | B` (A and B: `name=value,...`, unnamed ones at their default) plays `pairs` seed pairs, sides
//! swapped within a pair, and prints `wins draws losses` for A.
use std::io::{BufRead, Write};

use snake_ai::{AgentState, AiConfig, decide_move, model::FastBody};
use snake_domain::*;

struct Param {
    name: &'static str,
    /// The perturbation SPSA starts with: about the change that could matter.
    step: f64,
    get: fn(&AiConfig) -> f64,
    set: fn(&mut AiConfig, f64),
}

macro_rules! int_param {
    ($name:literal, $step:expr, $($field:ident).+) => {
        Param { name: $name, step: $step, get: |c| c.scores.$($field).+ as f64, set: |c, v| c.scores.$($field).+ = v.round() as i32 }
    };
}

/// The food curve's parameters must stay positive.
macro_rules! curve_param {
    ($name:literal, $step:expr, $field:ident) => {
        Param { name: $name, step: $step, get: |c| c.scores.food.$field, set: |c, v| c.scores.food.$field = v.max(0.01) }
    };
}

/// Names are the config field names, so a result can be benched as the variants `set_<name>_<value>` (prepare.py).
/// The `shape` terms exist only with ../../patches/eval.patch applied (the spsa workflow applies it).
const PARAMS: &[Param] = &[
    int_param!("length", 200.0, length),
    int_param!("eat_reward", 2000.0, eat_reward),
    int_param!("eat_urgency", 6.0, eat_urgency),
    int_param!("territory_control", 300.0, territory_control),
    curve_param!("intensity", 700.0, intensity),
    curve_param!("threshold", 8.0, threshold),
    curve_param!("exponent", 0.06, exponent),
    int_param!("lead_late", 2000.0, shape.lead_late),
    int_param!("lead_two", 800.0, shape.lead_two),
    int_param!("center_late", 200.0, shape.center_late),
    int_param!("no_tail_early", 3000.0, shape.no_tail_early),
    int_param!("no_tail_late", 12000.0, shape.no_tail_late),
    int_param!("hungry", 2000.0, shape.hungry),
    int_param!("sealed", 2500.0, shape.sealed),
];

fn config(depth: usize, spec: &str) -> AiConfig {
    let mut cfg = AiConfig::default();
    cfg.max_depth = depth;
    cfg.runtime.threads = 1;
    for pair in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (name, value) = pair.split_once('=').expect("name=value");
        let param = PARAMS.iter().find(|p| p.name == name.trim()).unwrap_or_else(|| panic!("unknown parameter {name}"));
        (param.set)(&mut cfg, value.trim().parse().expect("number"));
    }
    cfg
}

/// 1 = the first config won, -1 = the second, 0 = draw.
fn play(seed: u32, width: i32, height: i32, cfgs: [&AiConfig; 2]) -> i32 {
    let mut rng = LcgRng::new(seed);
    let starts = standard_start_points(&mut rng, width, height, 2).expect("start points");
    let snakes = vec![Snake::new("a", "a", vec![starts[0]; 3], 100), Snake::new("b", "b", vec![starts[1]; 3], 100)];
    let mut state = GameState { turn: 0, seed: seed as u64, board: Board { width, height, food: Vec::new(), snakes } };
    let snakes = state.board.snakes.clone();
    place_initial_standard_food(&mut rng, width, height, &snakes, &mut state.board.food, FoodSettings::default());

    let alive = |s: &Snake| s.alive && !s.body.is_empty();
    while state.turn < 1500 && state.board.snakes.iter().all(alive) {
        let agents: Vec<AgentState> = state
            .board
            .snakes
            .iter()
            .map(|s| AgentState { body: FastBody::from_points(s.body.iter().copied()), health: s.health })
            .collect();
        let intents: [Direction; 2] =
            std::array::from_fn(|i| decide_move(agents[i].clone(), agents[1 - i].clone(), &state.board.food, width, height, cfgs[i]).best_move);
        simulate_turn(&mut state, &intents, &mut rng, SimConfig::default());
    }

    let [a, b] = [&state.board.snakes[0], &state.board.snakes[1]];
    match (alive(a), alive(b)) {
        (true, false) => 1,
        (false, true) => -1,
        // The turn cap: the longer snake wins, as in the bench harness.
        (true, true) => (a.body.len() as i64 - b.body.len() as i64).signum() as i32,
        _ => 0,
    }
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("info") {
        let default = AiConfig::default();
        for p in PARAMS {
            println!("{} {} {}", p.name, (p.get)(&default), p.step);
        }
        return;
    }
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("stdin");
        let parts: Vec<&str> = line.split('|').collect();
        let head: Vec<&str> = parts[0].split_whitespace().collect();
        let (depth, seed, pairs): (usize, u32, u32) = (head[0].parse().unwrap(), head[1].parse().unwrap(), head[2].parse().unwrap());
        let boards: Vec<(i32, i32)> = head[3]
            .split(',')
            .map(|b| b.split_once('x').map(|(w, h)| (w.parse().unwrap(), h.parse().unwrap())).expect("WxH"))
            .collect();
        let (a, b) = (config(depth, parts[1]), config(depth, parts[2]));
        let mut tally = [0u32; 3];
        for i in 0..pairs {
            let (w, h) = boards[i as usize % boards.len()];
            let seed = seed.wrapping_add(i);
            for result in [play(seed, w, h, [&a, &b]), -play(seed, w, h, [&b, &a])] {
                tally[(1 - result) as usize] += 1;
            }
        }
        println!("{} {} {}", tally[0], tally[1], tally[2]);
        std::io::stdout().flush().expect("stdout");
    }
}
