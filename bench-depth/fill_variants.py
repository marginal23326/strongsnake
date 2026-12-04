#!/usr/bin/env python3
"""Sealed-room fill solver for bench-depth/prepare.sh. It changes play (the move chosen) and costs time in sealed positions.

    fill_variants.py <crates/snake-ai/src> <variant>

  fill                 the solver with its defaults: 4000 nodes per move, replaces the search's move if another fills 2+ more
  fill_<margin>_<nodes>  the same with that margin and node budget per move (fill_1_4000, fill_2_16000, ...)
  fill_<margin>_<nodes>_<h>  and with the sealed test looking `h` turns ahead (default 16): the last `h` segments of each body count as
                       open ground when asking whether the two snakes can reach each other, so a smaller `h` calls more positions sealed

When the two snakes are in separate rooms (bench-depth/fill_solver.rs explains the test) the search's move is replaced by the
one that lets me make the most moves in my room, if that is at least `margin` more than the search's move manages. Elsewhere,
and in short-snake games, play is exactly the engine's. Because it only runs in sealed positions, the extra time per move is
small on average; compare ms/move in the summary, and use depth_cand to equalise time if it matters.

The engine gets a new file, src/fill.rs (a copy of fill_solver.rs with the constants set), a `pub mod fill;` line and a call in
brain.rs after the hopeful-move step. Each edit fails loudly if the text it expects is not there."""
import os, sys

LIB_ANCHOR = "pub mod floodfill;\n"
BRAIN_IMPORT = "    search::{RootChildRecord, RootSearch, SearchContext, prefer_hopeful_move, reconstruct_pv, search_root},\n"
BRAIN_HOOK = """        root.result.mv = Some(mv);
    }

    crate::PERF_STATS.with(|s| s.borrow_mut().nodes += search_ctx.nodes_searched);
"""
BRAIN_HOOK_NEW = """        root.result.mv = Some(mv);
    }

    if thread_id == 0
        && let Some(mv) = crate::fill::prefer_fill_move(&task.grid, &task.me, &task.enemy, root.result.mv)
    {
        root.result.mv = Some(mv);
    }

    crate::PERF_STATS.with(|s| s.borrow_mut().nodes += search_ctx.nodes_searched);
"""


def swap(text, path, old, new, what):
    if old not in text:
        sys.exit(f"variant needs this text in {path} ({what}), which is not there (already applied, or the engine moved on):\n{old}")
    return text.replace(old, new, 1)


def apply(src, variant):
    parts = variant.split("_")
    if variant == "fill":
        margin, nodes, horizon = 2, 4000, 16
    elif parts[0] == "fill" and len(parts) in (3, 4) and all(p.isdigit() for p in parts[1:]):
        margin, nodes, horizon = int(parts[1]), int(parts[2]), int(parts[3]) if len(parts) == 4 else 16
    else:
        sys.exit(f"unknown fill variant: {variant}")
    if os.path.exists(f"{src}/fill.rs"):
        sys.exit("the fill solver is already in this copy (two fill variants cannot be combined)")
    code = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fill_solver.rs")).read()
    code = swap(code, "fill_solver.rs", "const FILL_NODES: u32 = 4000;", f"const FILL_NODES: u32 = {nodes};", "node budget")
    code = swap(code, "fill_solver.rs", "const FILL_MARGIN: usize = 2;", f"const FILL_MARGIN: usize = {margin};", "margin")
    code = swap(code, "fill_solver.rs", "const RELEASE_H: usize = 16;", f"const RELEASE_H: usize = {horizon};", "look-ahead")
    lib, brain = f"{src}/lib.rs", f"{src}/brain.rs"
    for path, pairs in ((lib, [(LIB_ANCHOR, "pub mod fill;\n" + LIB_ANCHOR, "module list")]),
                        (brain, [(BRAIN_HOOK, BRAIN_HOOK_NEW, "after the hopeful-move step")])):
        text = open(path).read()
        for old, new, what in pairs:
            text = swap(text, path, old, new, what)
        open(path, "w").write(text)
    open(f"{src}/fill.rs", "w").write(code)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    apply(sys.argv[1], sys.argv[2])
