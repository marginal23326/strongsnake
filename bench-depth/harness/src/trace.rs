//! Loss-position diagnostic: what did the position of a lost game look like a few turns before it ended?
//!
//! `run` keeps the last `KEEP` positions of a game (plain coordinates, nothing the engines see), and for a game with one loser
//! `match` prints a `LOSS` line next to the `PAIR` line. Nothing here touches the engines, the random numbers or the clock, so the
//! games and the `PAIR` lines stay exactly as they were. For each of `AHEAD` turns before the end the line holds
//!
//!   sep:shared:aL:aW:tail:hd:free:lenL:lenW
//!
//! computed on the position at the start of that turn, L = the loser, W = the winner, and "reach" meaning the cells a snake's head
//! can walk to over free cells (a tail that is about to leave counts as free; bodies and both heads block):
//!   sep     1 if no free cell is reachable by both heads (the snakes are in separate rooms), else 0
//!   shared  free cells reachable by both heads
//!   aL, aW  free cells the loser's / the winner's head reaches
//!   tail    1 if the loser's tail cell is in its reach (it can chase its own tail)
//!   hd      Manhattan distance between the heads
//!   free    free cells on the whole board
//!   lenL, lenW  body lengths
//! A turn too early for the game's length is written as `-`. `run.py analyze` turns the lines into tables.
use std::collections::VecDeque;

/// Positions kept; at least the largest of `AHEAD`.
const KEEP: usize = 24;
/// Turns before the end that are written out (1 = the position the final, deadly turn was played from).
const AHEAD: [usize; 4] = [24, 16, 10, 5];

type Body = Vec<(i32, i32)>;

/// The last positions of one game, oldest first. Index 0 of a body is the head.
#[derive(Default)]
pub struct Trace {
    snaps: VecDeque<[Body; 2]>,
}

impl Trace {
    pub fn push(&mut self, bodies: &[Body]) {
        if self.snaps.len() == KEEP {
            self.snaps.pop_front();
        }
        self.snaps.push_back([bodies[0].clone(), bodies[1].clone()]);
    }

    /// The `LOSS` line's tail for the loser `l` (0 or 1): one field per entry of `AHEAD`.
    pub fn fields(&self, w: i32, h: i32, l: usize) -> String {
        AHEAD
            .iter()
            .map(|&k| match self.snaps.len().checked_sub(k).and_then(|i| self.snaps.get(i)) {
                Some(b) => features(w, h, b, l),
                None => "-".to_string(),
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// The cells a head can walk to over free cells; the head's own cell is not part of it.
fn reach(w: i32, h: i32, occ: &[bool], head: (i32, i32)) -> Vec<bool> {
    let mut seen = vec![false; (w * h) as usize];
    let mut stack = vec![head];
    while let Some((x, y)) = stack.pop() {
        for (nx, ny) in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] {
            if nx < 0 || ny < 0 || nx >= w || ny >= h {
                continue;
            }
            let i = (ny * w + nx) as usize;
            if !occ[i] && !seen[i] {
                seen[i] = true;
                stack.push((nx, ny));
            }
        }
    }
    seen
}

fn features(w: i32, h: i32, b: &[Body; 2], l: usize) -> String {
    let wi = 1 - l;
    let mut occ = vec![false; (w * h) as usize];
    for body in b {
        let n = body.len();
        for (i, &(x, y)) in body.iter().enumerate() {
            // The tail leaves its cell this turn, unless the snake just ate (then the last two segments coincide).
            let leaves = i + 1 == n && n >= 2 && body[n - 1] != body[n - 2];
            if !leaves {
                occ[(y * w + x) as usize] = true;
            }
        }
    }
    let (rl, rw) = (reach(w, h, &occ, b[l][0]), reach(w, h, &occ, b[wi][0]));
    let count = |f: &dyn Fn(usize) -> bool| (0..occ.len()).filter(|&i| f(i)).count();
    let (al, aw) = (count(&|i| rl[i]), count(&|i| rw[i]));
    let shared = count(&|i| rl[i] && rw[i]);
    let free = count(&|i| !occ[i]);
    let tail = *b[l].last().unwrap();
    let tail_in = rl[(tail.1 * w + tail.0) as usize] as u8;
    let (hl, hw) = (b[l][0], b[wi][0]);
    let hd = (hl.0 - hw.0).abs() + (hl.1 - hw.1).abs();
    format!("{}:{}:{}:{}:{}:{}:{}:{}:{}", (shared == 0) as u8, shared, al, aw, tail_in, hd, free, b[l].len(), b[wi].len())
}
