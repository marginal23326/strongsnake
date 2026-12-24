//! What a variant costs per move: `harness cost seed=1 games=60 board=11x11 depth=6 turns=1500`.
//!
//! Plays self-play games with the `base` build and asks both builds for a move at every turn, from both snakes' points of view, so both see
//! the very same positions. Search nodes are deterministic with one thread, so the node ratio is exact; the time ratio divided by it is the
//! cost per node (the eval and move generation). It says nothing about strength.
use std::time::Instant;

use snake_domain::{Direction, SimConfig, simulate_turn};

use crate::{Args, Pos, alive, base, cand, direction, init_state};

#[derive(Default)]
struct Tally {
    nodes: u64,
    secs: f64,
}

impl Tally {
    fn add(&mut self, decide: impl FnOnce() -> (u8, u64)) -> (u8, u64) {
        let t = Instant::now();
        let (code, nodes) = decide();
        self.secs += t.elapsed().as_secs_f64();
        self.nodes += nodes;
        (code, nodes)
    }
}

pub fn run(mut args: Args) {
    let seed0: u32 = args.take("seed");
    let games: u32 = args.take("games");
    let (w, h) = args.board();
    let depth: usize = args.take("depth");
    let max_turns: u32 = args.take("turns");
    args.finish();
    base::warm(w, h, depth);
    cand::warm(w, h, depth);

    let (mut tb, mut tc) = (Tally::default(), Tally::default());
    let (mut differ, mut positions) = (0usize, 0usize);
    // Per-position node ratios, to see whether a difference is everywhere or in a few positions.
    let mut ratios: Vec<f64> = Vec::new();
    for g in 0..games {
        let (mut state, mut rng) = init_state(w, h, seed0 + g);
        while state.turn < max_turns && alive(&state, 0) && alive(&state, 1) {
            let pos = Pos::of(&state);
            let mut intents = [Direction::Up; 2];
            for i in 0..2 {
                let (mb, nb) = tb.add(|| base::decide(&pos, i, depth, 1));
                let (mc, nc) = tc.add(|| cand::decide(&pos, i, depth, 1));
                positions += 1;
                differ += (mb != mc) as usize;
                ratios.push(nc as f64 / nb.max(1) as f64);
                intents[i] = direction(mb);
            }
            simulate_turn(&mut state, &intents, &mut rng, SimConfig::default());
        }
    }
    ratios.sort_by(f64::total_cmp);
    let q = |p: f64| ratios[((ratios.len() - 1) as f64 * p).round() as usize];
    let ns_per_node = |t: &Tally| t.secs * 1e9 / t.nodes.max(1) as f64;
    println!("| build | positions | nodes/move | ms/move | ns/node |");
    println!("|---|---:|---:|---:|---:|");
    for (name, t) in [("base", &tb), ("cand", &tc)] {
        println!("| {name} | {positions} | {:.0} | {:.3} | {:.0} |", t.nodes as f64 / positions as f64, t.secs * 1e3 / positions as f64, ns_per_node(t));
    }
    println!(
        "\ncand / base: nodes {:.3}x, time {:.3}x, ns per node {:.3}x. Per-position node ratio: p10 {:.2}, median {:.2}, p90 {:.2}. \
         Root move differs in {:.2}% of positions ({differ} of {positions}). {games} games of `base` at depth {depth} on {w}x{h}.",
        tc.nodes as f64 / tb.nodes as f64,
        tc.secs / tb.secs,
        ns_per_node(&tc) / ns_per_node(&tb),
        q(0.1),
        q(0.5),
        q(0.9),
        100.0 * differ as f64 / positions as f64,
    );
}
