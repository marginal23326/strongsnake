#!/usr/bin/env python3
"""Territory-shape variants for bench-depth/prepare.sh, from the Google AI Challenge 2010 (Tron) post-mortem by a1k0n, whose winning
bot scored Voronoi territory too and found that the *shape* of a region says how much of it a snake can really walk through:
https://www.a1k0n.net/2010/03/04/google-ai-postmortem.html. They change the eval (play) and add a few bit operations per eval.

    shape_variants.py <crates/snake-ai/src> <variant>

  edges_<P>   P/100 of a territory cell per edge (pair of neighbouring cells inside the territory), mine minus the enemy's. A compact
              blob has about 2 edges per cell, a thin corridor or a tree 1: edges tell fillable room from room with dead ends. In his
              fit of 11,700 logged games the edge count predicted the endgame better than the cell count did (weights 0.19 against
              0.055). Edges are counted inside each snake's own Voronoi territory.
  core_<P>    The cells of a territory that hang off it in dead-end branches count only as far as the longest branch: a snake
              can walk into one branch and never come back, not into all of them. Leaf cells are stripped round after round
              (head and cells next to the other territory kept: those are open ends, not dead ends); what remains plus the number of
              rounds is the usable room. P percent of the difference in unusable cells (territory minus usable room) is added to
              the score, so P=100 swaps the cell count for the usable count. His chamber evaluation (articulation points, the
              battlefront valued by steps to enter) was the biggest gain of his bot; this is its cheap form without the chamber tree.

Variants combine with `+` (`edges_25+core_50`) but not with the territory_variants ones (they rewrite the same result struct). Every
edit fails loudly if the text it expects is not in the file."""
import sys

VOR_FIELD = "    pub enemy_food: i32,\n}"
VOR_BUILD_HEAD = "    VoronoiResult {\n        my_count: my_territory.count_ones() as i32,\n"
VOR_BUILD_TAIL = "        enemy_food: (en_territory & grid.food).count_ones() as i32,\n    }\n}\n"
TERR_USE = "    score += (voronoi.my_count - voronoi.enemy_count) * unit;\n"

HELPERS = '''
/// Cells of `territory` that are dead ends: walking into one of the branches hanging off the rest can only be done once.
/// Leaf cells (at most one neighbour inside the region plus the head) are stripped round after round; the head, and cells next to
/// the other snake's territory (an open end, not a dead end), stay. Returns the cells of the territory minus the usable room: the
/// remaining cells plus one branch's length (the number of rounds).
pub(crate) fn dead_end_cells<const W: usize, const N: usize>(
    ctx: &crate::bitboard::SearchContext<W, N>,
    territory: BitBoard<W, N>,
    head: BitBoard<W, N>,
    other: BitBoard<W, N>,
) -> i32 {
    let front = ctx.expand_neighbors(other);
    let mut region = territory | head;
    let mut rounds = 0;
    loop {
        let (a, b, c, d) = (ctx.up(region), ctx.down(region), ctx.left(region), ctx.right(region));
        let two_or_more = (a & b) | (a & c) | (a & d) | (b & c) | (b & d) | (c & d);
        let leaves = region & !two_or_more & !head & !front;
        if leaves.is_empty() {
            break;
        }
        region &= !leaves;
        rounds += 1;
    }
    let usable = region.count_ones() as i32 - 1 + rounds;
    territory.count_ones() as i32 - usable
}

#[cfg(test)]
mod shape_tests {
    use super::*;
    use crate::bitboard::SearchContext;

    type B = BitBoard<2, 128>;

    fn set(cells: &[(usize, usize)]) -> B {
        let mut b = B::empty();
        for &(x, y) in cells {
            b.set(y * 8 + x);
        }
        b
    }

    fn dead(cells: &[(usize, usize)]) -> i32 {
        let ctx = SearchContext::<2, 128>::new(8, 8);
        dead_end_cells(&ctx, set(cells), set(&[(0, 0)]), B::empty())
    }

    #[test]
    fn a_corridor_is_all_usable_and_two_branches_are_not() {
        assert_eq!(dead(&[(1, 0), (2, 0), (3, 0), (4, 0)]), 0);
        // 2x2 block next to the head: nothing to strip.
        let block = [(1, 0), (2, 0), (1, 1), (2, 1)];
        assert_eq!(dead(&block), 0);
        // One branch of three hanging off the block is usable, two are not (only the longer one counts).
        let mut one = block.to_vec();
        one.extend([(3, 0), (4, 0), (5, 0)]);
        assert_eq!(dead(&one), 0);
        let mut two = one.clone();
        two.extend([(1, 2), (1, 3), (1, 4)]);
        assert_eq!(dead(&two), 3);
    }

    #[test]
    fn the_other_territory_keeps_a_frontier_open() {
        let ctx = SearchContext::<2, 128>::new(8, 8);
        // A corridor whose far end touches the other snake's territory is not a dead end.
        let corridor = set(&[(1, 0), (2, 0), (3, 0), (4, 0)]);
        let other = set(&[(5, 0)]);
        assert_eq!(dead_end_cells(&ctx, corridor, set(&[(0, 0)]), other), 0);
    }

    #[test]
    fn edges_of_a_block() {
        let ctx = SearchContext::<2, 128>::new(8, 8);
        let t = set(&[(1, 0), (2, 0), (1, 1), (2, 1)]);
        assert_eq!((t & ctx.up(t)).count_ones() + (t & ctx.right(t)).count_ones(), 4);
    }
}
'''


def swap(text, path, old, new, what):
    if old not in text:
        sys.exit(f"variant needs this text in {path} ({what}), which is not there (already applied, or the engine moved on):\n{old}")
    return text.replace(old, new, 1)


def edit(path, pairs):
    text = open(path).read()
    for old, new, what in pairs:
        text = swap(text, path, old, new, what)
    open(path, "w").write(text)


def ensure_substrate(src):
    vor = f"{src}/voronoi.rs"
    if "pub my_edges:" in open(vor).read():
        return
    edit(vor, [
        (VOR_FIELD, "    pub enemy_food: i32,\n"
                    "    /// Pairs of neighbouring cells inside each territory.\n    pub my_edges: i32,\n    pub en_edges: i32,\n"
                    "    /// Cells of each territory beyond what a snake could walk through (dead-end branches but the longest).\n"
                    "    pub my_dead: i32,\n    pub en_dead: i32,\n}", "result struct"),
        (VOR_BUILD_HEAD,
         "    let edges = |t: BitBoard<W, N>| (t & ctx.up(t)).count_ones() as i32 + (t & ctx.right(t)).count_ones() as i32;\n"
         "    let my_head_bit = BitBoard::<W, N>::with_bit(grid.idx(my_head.x, my_head.y));\n"
         "    let en_head_bit = BitBoard::<W, N>::with_bit(grid.idx(enemy_head.x, enemy_head.y));\n"
         + VOR_BUILD_HEAD, "result build"),
        (VOR_BUILD_TAIL,
         "        enemy_food: (en_territory & grid.food).count_ones() as i32,\n"
         "        my_edges: edges(my_territory),\n        en_edges: edges(en_territory),\n"
         "        my_dead: dead_end_cells(ctx, my_territory, my_head_bit, en_territory),\n"
         "        en_dead: dead_end_cells(ctx, en_territory, en_head_bit, my_territory),\n    }\n}\n" + HELPERS, "result build end"),
    ])


def apply(src, variant):
    heur = f"{src}/heuristics.rs"
    head, _, arg = variant.partition("_")
    if head not in ("edges", "core") or not arg.isdigit():
        sys.exit(f"unknown shape variant: {variant}")
    ensure_substrate(src)
    p = int(arg)
    if head == "edges":
        edit(heur, [(TERR_USE, TERR_USE + f"    score += (voronoi.my_edges - voronoi.en_edges) * unit * {p} / 100;\n", "territory term")])
    else:
        edit(heur, [(TERR_USE, TERR_USE + f"    score += (voronoi.en_dead - voronoi.my_dead) * unit * {p} / 100;\n", "territory term")])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    apply(sys.argv[1], sys.argv[2])
