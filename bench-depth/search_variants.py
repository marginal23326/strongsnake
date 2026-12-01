#!/usr/bin/env python3
"""Search-speed variants for bench-depth/prepare.sh.

    search_variants.py <crates/snake-ai/src> <variant>

  lmr_mild    late-move reductions: at depth >= 4, not at the root, a move after the first two (one that does not eat and
              does not land next to the enemy head) is probed one turn short with a zero window and dropped if the probe
              fails low, otherwise searched as before. About 0.94x nodes, root move differs in about 2.7% of positions.

  contact_ext_<D>  the leaf extension also runs, in any position (not only the long-snake endgames), when the two heads are at most D
              steps apart (Manhattan). At D=2 the heads can meet on the very next move, and the static score cannot see who wins
              that clash; the extension plays that one more turn, up to the same extension cap as today. Slower (about +27% time at
              depth 4): bench it at equal time (depth_cand 5 against depth_base 6 is a first guess), and at equal depth for the raw effect.

Cheaper forms of contact_ext (D = the head distance, 2 is the one that matters):
  contact_cap_<D>_<K>  only while the line has spent fewer than K extensions (contact_cap_2_1: at most one contact ply per line).
  contact_dense_<D>    only in the long-snake endgames the extension already runs in (both snakes 16 or longer).
  contact_short_<D>    only when my snake is not longer than the enemy's, i.e. when I would not win the clash.

One-ply tactical extensions in any position (equal-time results: the first extension ply is the one that pays; contact_cap_2_1 +6.0):
  forced_cap_<K>   while the line has spent fewer than K extensions, a leaf where either snake has at most one safe move is
                   played one more turn (today that only happens in the long-snake endgames, and with two safe moves).
  tactical_<D>_<K> both of the above in one: heads within D steps, or a snake with at most one safe move, while fewer than K
                   extensions are spent. Not combinable with the contact_* variants (they rewrite the same function head).

  contact_eat_<D>_<K>  contact_cap_<D>_<K> plus: a leaf where either head has a food cell next to it is also played one more turn
                   (an eat changes length, health and the territory split, none of which the static score sees coming).
                   Compare against contact_cap_2_1, not against none.

Move ordering and root window. These change the order the search visits moves, or the root window, not what it evaluates; judge them by
`harness cost` (nodes, and the share of root moves that change) before any arena run. Measured on the landed engine at depth 6: the
history is what orders the moves (without it +63% nodes), the first move cuts in about 91% of the nodes that cut, and the food and
centre tie-breaks are worth under 1%, so the headroom here is small.
  ord_clash     per move of mine, the enemy reply onto the same cell is tried first when it beats me (a head-on I do not win) and
                last when I beat it. Same moves, -3% nodes.
  hist_malus    at a cutoff, the moves of mine tried before the cutting move lose the history the cutting move gains. -4% nodes.
                ord_clash+hist_malus together: -7% nodes and time on 11x11 and 16x9, root move changes in 0.00% of positions.
  aspire_<K>    from depth 2 the root is searched with a window of +-K*1000 around the previous iteration's score (the territory
                unit is 3265), and again with the full window when the score falls outside. K=40: -6% time, K=100: -4%,
                K=20 and K=5 cost more nodes than they save. It changes play (root move differs in 0.1-0.3% of positions).

Every replacement fails loudly if the text it expects is not in the file (the engine moved on)."""
import os
import sys

LMR_EDITS = ("search.rs", [
    ("const PV_MAX_TURNS: usize = 32;\n", """const PV_MAX_TURNS: usize = 32;

/// Late-move reductions: a move after the first `LMR_FROM_INDEX` is first probed `LMR_REDUCTION` turns short with a
/// zero window. If that probe fails low the move is dropped, otherwise it is searched as before. Never at the root, never
/// for a move that eats or lands next to the enemy head.
const LMR_MIN_DEPTH: usize = 4;
const LMR_FROM_INDEX: usize = 2;
const LMR_REDUCTION: usize = 1;
"""),
    ("    node_depth: usize,\n", "    node_depth: usize,\n    /// Turns the positions below are searched short of `node_depth - 1`.\n    reduction: usize,\n"),
    ("depth: query.node_depth - 1,", "depth: query.node_depth - 1 - query.reduction,"),
    ("""        let probe = |alpha: i32, beta: i32| ReplySearch {
            my_mv: mv,
            replies,
            node_depth: depth,
""", """        let probe = |alpha: i32, beta: i32, reduction: usize| ReplySearch {
            my_mv: mv,
            replies,
            node_depth: depth,
            reduction,
"""),
    ("""            worst_case_reply(grid, me, enemy, &probe(alpha, beta), ctx)
        } else {
            let probed = worst_case_reply(grid, me, enemy, &probe(alpha, alpha + 1), ctx);
            if probed.0 > alpha && probed.0 < beta {
                worst_case_reply(grid, me, enemy, &probe(alpha, beta), ctx)
            } else {
                probed
            }
        };""", """            worst_case_reply(grid, me, enemy, &probe(alpha, beta, 0), ctx)
        } else {
            let reducible = depth >= LMR_MIN_DEPTH && !is_root && i >= LMR_FROM_INDEX && !ate_food && manhattan(mv.cell(), en_head) != 1;
            let reduced = reducible.then(|| worst_case_reply(grid, me, enemy, &probe(alpha, alpha + 1, LMR_REDUCTION), ctx)).filter(|probed| probed.0 <= alpha);
            if let Some(result) = reduced {
                result
            } else {
                let probed = worst_case_reply(grid, me, enemy, &probe(alpha, alpha + 1, 0), ctx);
                if probed.0 > alpha && probed.0 < beta {
                    worst_case_reply(grid, me, enemy, &probe(alpha, beta, 0), ctx)
                } else {
                    probed
                }
            }
        };"""),
])

VARIANTS = {"lmr_mild": LMR_EDITS}


CONTACT_OLD = "    if !is_dense_tail_race(me.body.len(), enemy.body.len()) {\n        return false;\n    }\n"


def contact_edits(d):
    return ("search.rs", [(CONTACT_OLD, f"    if manhattan(me.body.head(), enemy.body.head()) <= {d} {{\n        return true;\n    }}\n" + CONTACT_OLD)])


SIG_OLD = "fn should_extend_leaf<const W: usize, const N: usize>(grid: &Grid<W, N>, me: &AgentState, enemy: &AgentState) -> bool"
CALL_OLD = "should_extend_leaf(grid, me, enemy)"
HEADS = "manhattan(me.body.head(), enemy.body.head())"


def forced_edits(variant):
    """forced_cap_<K> and tactical_<D>_<K>, or None."""
    parts = variant.split("_")
    if parts[0] == "forced" and len(parts) == 3 and parts[1] == "cap" and parts[2].isdigit():
        d, k = None, int(parts[2])
    elif parts[0] == "tactical" and len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
        d, k = int(parts[1]), int(parts[2])
    else:
        return None
    cond = "get_safe_neighbors(grid, me, enemy).count <= 1 || get_safe_neighbors(grid, enemy, me).count <= 1"
    if d is not None:
        cond = f"{HEADS} <= {d} || " + cond
    return ("search.rs", [
        (SIG_OLD, SIG_OLD.replace("enemy: &AgentState)", "enemy: &AgentState, q_depth: usize)")),
        (CALL_OLD, "should_extend_leaf(grid, me, enemy, q_depth)"),
        (CONTACT_OLD, f"    if q_depth < {k} && ({cond}) {{\n        return true;\n    }}\n" + CONTACT_OLD)])


ORDER_ANCHOR_LOOP = "    for &reply in query.replies {\n        let outcome = resolve_turn(grid, me, enemy, query.my_mv, reply);\n"
ROOT_OLD = """    let mut depth = 1;
    loop {
        ctx.root_depth = depth;
        let result = search(
            grid,
            me,
            enemy,
            SearchFrame {
                depth,
                alpha: SCORE_MIN,
                beta: SCORE_MAX,
                current_hash: root_hash,
                q_depth: 0,
            },
            ctx,
        );
"""


def ordering_edits(variant):
    if variant == "ord_clash":
        new = ORDER_ANCHOR_LOOP.replace("    for &reply in query.replies {\n", """    let mut buf = [query.replies[0]; 4];
    let n = query.replies.len();
    buf[..n].copy_from_slice(query.replies);
    // Loss, draw, continue, win for me; only the reply onto my own cell can differ from "continue" without a search.
    let rank = |r: &SearchMove| {
        if r.cell() != query.my_mv.cell() {
            return 2;
        }
        match resolve_turn(grid, me, enemy, query.my_mv, *r) {
            TurnOutcome::Loss => 0,
            TurnOutcome::Draw => 1,
            TurnOutcome::Continue => 2,
            TurnOutcome::Win => 3,
        }
    };
    buf[..n].sort_by_key(rank);
    for &reply in &buf[..n] {
""")
        return ("search.rs", [(ORDER_ANCHOR_LOOP, new)])
    if variant == "hist_malus":
        return ("search.rs", [
            ("    let mut best_score = SCORE_MIN;\n\n    for (i, &mv) in my_moves.iter().enumerate() {", "    let mut best_score = SCORE_MIN;\n    let mut cut_at = None;\n\n    for (i, &mv) in my_moves.iter().enumerate() {"),
            ("        if alpha >= beta {\n            break;\n        }\n    }\n\n    let history_bonus = (depth * depth) as i32;\n",
             "        if alpha >= beta {\n            cut_at = Some(i);\n            break;\n        }\n    }\n\n    let history_bonus = (depth * depth) as i32;\n"
             "    if let Some(c) = cut_at {\n        for earlier in &my_moves[..c] {\n            ctx.history_table[0][grid.idx(my_head.x, my_head.y) * 4 + earlier.dir_int] -= history_bonus;\n        }\n    }\n")])
    if variant.startswith("aspire_") and variant[len("aspire_"):].isdigit():
        k = int(variant[len("aspire_"):]) * 1000
        new = f"""    let mut depth = 1;
    let mut prev: Option<i32> = None;
    loop {{
        ctx.root_depth = depth;
        let (lo, hi) = match prev {{
            Some(p) if !is_decided(p, ctx.cfg) => (p - {k}, p + {k}),
            _ => (SCORE_MIN, SCORE_MAX),
        }};
        let mut result = search(
            grid,
            me,
            enemy,
            SearchFrame {{
                depth,
                alpha: lo,
                beta: hi,
                current_hash: root_hash,
                q_depth: 0,
            }},
            ctx,
        );
        if lo > SCORE_MIN && (result.score <= lo || result.score >= hi) {{
            result = search(
                grid,
                me,
                enemy,
                SearchFrame {{
                    depth,
                    alpha: SCORE_MIN,
                    beta: SCORE_MAX,
                    current_hash: root_hash,
                    q_depth: 0,
                }},
                ctx,
            );
        }}
        prev = Some(result.score);
"""
        return ("search.rs", [(ROOT_OLD, new)])
    return None


def eat_edits(variant):
    parts = variant.split("_")
    if not (len(parts) == 4 and parts[0] == "contact" and parts[1] == "eat" and parts[2].isdigit() and parts[3].isdigit()):
        return None
    d, k = int(parts[2]), int(parts[3])
    adj = ("let adj_food = |h: Point| DIRECTIONS.iter().any(|&(dx, dy, _, _)| {\n"
           "        let (x, y) = (h.x + dx, h.y + dy);\n"
           "        x >= 0 && y >= 0 && x < grid.width && y < grid.height && grid.food.get(grid.idx(x, y))\n"
           "    });\n")
    return ("search.rs", [
        (SIG_OLD, SIG_OLD.replace("enemy: &AgentState)", "enemy: &AgentState, q_depth: usize)")),
        (CALL_OLD, "should_extend_leaf(grid, me, enemy, q_depth)"),
        (CONTACT_OLD, "    " + adj +
         f"    if q_depth < {k} && ({HEADS} <= {d} || adj_food(me.body.head()) || adj_food(enemy.body.head())) {{\n        return true;\n    }}\n" + CONTACT_OLD)])


def cheap_edits(variant):
    """contact_cap_<D>_<K>, contact_dense_<D>, contact_short_<D>, or None."""
    parts = variant.split("_")
    if parts[0] != "contact" or not all(p.isdigit() for p in parts[2:]) or len(parts) < 3:
        return None
    kind, nums = parts[1], [int(p) for p in parts[2:]]
    if kind == "cap" and len(nums) == 2:
        d, k = nums
        return ("search.rs", [
            (SIG_OLD, SIG_OLD.replace("enemy: &AgentState)", "enemy: &AgentState, q_depth: usize)")),
            (CALL_OLD, "should_extend_leaf(grid, me, enemy, q_depth)"),
            (CONTACT_OLD, f"    if q_depth < {k} && {HEADS} <= {d} {{\n        return true;\n    }}\n" + CONTACT_OLD)])
    if kind == "dense" and len(nums) == 1:
        return ("search.rs", [(CONTACT_OLD, CONTACT_OLD + f"    if {HEADS} <= {nums[0]} {{\n        return true;\n    }}\n")])
    if kind == "short" and len(nums) == 1:
        return ("search.rs", [(CONTACT_OLD, f"    if me.body.len() <= enemy.body.len() && {HEADS} <= {nums[0]} {{\n        return true;\n    }}\n" + CONTACT_OLD)])
    return None


def apply(src_dir, variant):
    if ordering_edits(variant):
        name, edits = ordering_edits(variant)
    elif eat_edits(variant):
        name, edits = eat_edits(variant)
    elif forced_edits(variant):
        name, edits = forced_edits(variant)
    elif cheap_edits(variant):
        name, edits = cheap_edits(variant)
    elif variant.startswith("contact_ext_") and variant[len("contact_ext_"):].isdigit():
        name, edits = contact_edits(int(variant[len("contact_ext_"):]))
    elif variant not in VARIANTS:
        sys.exit(f"unknown search variant: {variant}")
    else:
        name, edits = VARIANTS[variant]
    path = os.path.join(src_dir, name)
    text = open(path).read()
    for old, new in edits:
        if text.count(old) != 1:
            sys.exit(f"variant {variant} needs this text exactly once in {path} (the engine moved on):\n{old}")
        text = text.replace(old, new, 1)
    open(path, "w").write(text)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    apply(sys.argv[1], sys.argv[2])
