#!/usr/bin/env python3
"""Territory-term variants for bench-depth/prepare.sh. All of them change play (the eval), and none changes the search.

    territory_variants.py <crates/snake-ai/src> <variant>

Ideas taken from other strong snakes (Shapeshifter, 2022's most successful Battlesnake; snork, 2nd in the Winter Classic 2021):

  parity         The territory difference counts checkerboard-usable cells instead of raw cells. A snake that walks through a region
                 alternates cells of the two colours, so a region with b black and w white cells holds at most 2*min(b, w) + 1 of
                 them (Shapeshifter: `checkered_area_size`, in both its area term and its endgame solver).
  parity_all     The same for the cramp (room per body segment) term as well.
  tail_<K>       Tail control: +1 for each snake's tail cell that lies in my territory, -1 for each in the enemy's, K cells per unit.
                 A tail inside my area is a way out I can follow. Shapeshifter's heaviest late-game weight (20, against 7 for area).
                 Tails are free cells in the eval (they leave this turn), unless the snake just ate; then they are in nobody's.
  ratio_<K>      Space advantage as a share: K cells times ((mine / (mine + theirs))^3 - 1/8), so a lead matters more the
                 smaller the room is (snork: `(space / (space + enemy_space))^3`). Added on top of the territory difference.

Sealed rooms (the loss-position diagnostic: more than half of lost games are already in separate rooms 24 turns before the end,
and in about a fifth of all losses the loser's room was equal or bigger, so the room count did not decide them):

  parity_sealed  Checkerboard-usable cells instead of raw cells in the territory difference, only when the two snakes are in separate
                 rooms (no cell of one territory touches the other's, heads included). There the room is closed, so the parity bound on
                 how many cells a snake can walk through is meaningful; in open play it is not (`parity` alone lost 2 Elo).
  sealed_<P>     The territory difference counted at P percent when the snakes are in separate rooms (100 elsewhere): is the room
                 count worth more, or less, against food and length once nobody can take the other's cells?

Variants combine with `+` in prepare.sh (`parity+tail_4`, `parity_sealed+sealed_150`). Every replacement fails loudly if the text it expects is not in the file."""
import sys

BIT_FIELD = "    pub not_right_edge: BitBoard<W, N>,\n}"
BIT_LET = "        let mut not_right = !BitBoard::empty();\n"
BIT_LOOP = "            for x in 0..w {\n                valid.set(y * w + x);\n            }"
BIT_INIT = "            not_right_edge: not_right,\n        }"

VOR_FIELD = "    pub enemy_food: i32,\n}"
VOR_BUILD = "    VoronoiResult {\n        my_count: my_territory.count_ones() as i32,\n"

TERR_USE = "    score += (voronoi.my_count - voronoi.enemy_count) * unit;\n"
TERR_PARITY = "    score += (voronoi.my_parity - voronoi.en_parity) * unit;\n"
CRAMP_USE = "    score += ((cramp(voronoi.enemy_count, enemy.body.len()) - cramp(voronoi.my_count, me.body.len())) * CRAMP_WEIGHT * unit as f64) as i32;\n"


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
    """A checkerboard mask in the search context, and parity counts and tail control in the Voronoi result."""
    bit, vor = f"{src}/bitboard.rs", f"{src}/voronoi.rs"
    if "pub checker:" in open(bit).read():
        return
    edit(bit, [
        (BIT_FIELD, "    pub not_right_edge: BitBoard<W, N>,\n    /// Cells with x + y even.\n    pub checker: BitBoard<W, N>,\n}", "context struct"),
        (BIT_LET, BIT_LET + "        let mut checker = BitBoard::empty();\n", "context constructor"),
        (BIT_LOOP, "            for x in 0..w {\n                valid.set(y * w + x);\n"
                   "                if (x + y) % 2 == 0 {\n                    checker.set(y * w + x);\n                }\n            }", "context fill"),
        (BIT_INIT, "            not_right_edge: not_right,\n            checker,\n        }", "context result"),
    ])
    edit(vor, [
        (VOR_FIELD, "    pub enemy_food: i32,\n"
                    "    /// Cells a snake can use in its territory when it alternates the two checkerboard colours: 2 * min(black, white) + 1.\n"
                    "    pub my_parity: i32,\n    pub en_parity: i32,\n"
                    "    /// Tails in my territory minus tails in the enemy's (both snakes' tails count).\n    pub tails: i32,\n}", "result struct"),
        (VOR_BUILD,
         "    let parity = |area: BitBoard<W, N>| {\n"
         "        let black = (area & ctx.checker).count_ones() as i32;\n"
         "        let white = area.count_ones() as i32 - black;\n"
         "        2 * black.min(white) + (black != white) as i32\n"
         "    };\n"
         "    let mut tails = 0;\n"
         "    for snake in [me, enemy] {\n"
         "        let tail = snake.body.last();\n"
         "        let cell = grid.idx(tail.x, tail.y);\n"
         "        if my_territory.get(cell) {\n            tails += 1;\n        } else if en_territory.get(cell) {\n            tails -= 1;\n        }\n"
         "    }\n\n"
         "    VoronoiResult {\n        my_parity: parity(my_territory),\n        en_parity: parity(en_territory),\n        tails,\n"
         "        my_count: my_territory.count_ones() as i32,\n", "result build"),
    ])


SEALED_FIELD = "    pub tails: i32,\n}"
SEALED_BUILD = "    VoronoiResult {\n        my_parity: parity(my_territory),\n"
CANON_TERR = ("    let sealed_territory = voronoi.my_count - voronoi.enemy_count;\n"
              "    let sealed_percent = 100;\n"
              "    score += sealed_territory * unit * sealed_percent / 100;\n")
CANON_USE = "    score += sealed_territory * unit * sealed_percent / 100;\n"


def ensure_sealed(src):
    """`sealed` in the Voronoi result, and the territory term in a form the sealed variants can each change one line of."""
    vor, heur = f"{src}/voronoi.rs", f"{src}/heuristics.rs"
    if "pub sealed:" not in open(vor).read():
        edit(vor, [
            (SEALED_FIELD, "    pub tails: i32,\n    /// No cell of either territory (heads included) touches the other's: the snakes are in separate rooms.\n    pub sealed: bool,\n}", "result struct"),
            (SEALED_BUILD,
             "    let sealed = (ctx.expand_neighbors(my_territory | BitBoard::<W, N>::with_bit(grid.idx(my_head.x, my_head.y)))\n"
             "        & (en_territory | BitBoard::<W, N>::with_bit(grid.idx(enemy_head.x, enemy_head.y))))\n"
             "        .is_empty();\n"
             "    VoronoiResult {\n        sealed,\n        my_parity: parity(my_territory),\n", "result build"),
        ])
    if CANON_USE not in open(heur).read():
        edit(heur, [(TERR_USE, CANON_TERR, "territory term")])


def apply(src, variant):
    heur = f"{src}/heuristics.rs"
    ensure_substrate(src)
    head, _, arg = variant.partition("_")
    # `tail` and `ratio` add a line after the territory term, which `parity` may already have rewritten (`parity+tail_4`).
    text = open(heur).read()
    anchor = next(a for a in (CANON_USE, TERR_PARITY, TERR_USE) if a in text)
    if variant == "parity":
        edit(heur, [(TERR_USE, TERR_PARITY, "territory term")])
    elif variant == "parity_all":
        edit(heur, [
            (TERR_USE, TERR_PARITY, "territory term"),
            (CRAMP_USE, CRAMP_USE.replace("voronoi.enemy_count", "voronoi.en_parity").replace("voronoi.my_count", "voronoi.my_parity"), "cramp term"),
        ])
    elif head == "tail" and arg.isdigit():
        edit(heur, [(anchor, anchor + f"    score += voronoi.tails * {int(arg)} * unit;\n", "territory term")])
    elif head == "ratio" and arg.isdigit():
        edit(heur, [(anchor, anchor +
                     "    let share = voronoi.my_count as f64 / (voronoi.my_count + voronoi.enemy_count).max(1) as f64;\n"
                     f"    score += ((share * share * share - 0.125) * {int(arg)}.0 * unit as f64) as i32;\n", "territory term")])
    elif variant == "parity_sealed":
        ensure_sealed(src)
        edit(heur, [("    let sealed_territory = voronoi.my_count - voronoi.enemy_count;\n",
                     "    let sealed_territory = if voronoi.sealed { voronoi.my_parity - voronoi.en_parity } else { voronoi.my_count - voronoi.enemy_count };\n",
                     "sealed territory")])
    elif head == "sealed" and arg.isdigit():
        ensure_sealed(src)
        edit(heur, [("    let sealed_percent = 100;\n", f"    let sealed_percent = if voronoi.sealed {{ {int(arg)} }} else {{ 100 }};\n", "sealed percent")])
    else:
        sys.exit(f"unknown territory variant: {variant}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    apply(sys.argv[1], sys.argv[2])
