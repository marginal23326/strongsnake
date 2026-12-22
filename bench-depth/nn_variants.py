#!/usr/bin/env python3
"""The learned eval correction for bench-depth/prepare.sh. It changes play (the eval) and costs time per leaf.

    nn_variants.py <crates/snake-ai/src> <variant>

  nn        the net's correction added to every leaf eval, in full
  nn_<P>    the same at P percent of its size (nn_50: half the correction)
  nn@<tag>, nn_<P>@<tag>   the nets in bench-depth/nn/weights/<tag>/ instead of the ones in bench-depth/nn/weights/ (to keep several side by side)
  nn_gate_<LO>_<HI>, nn_gate_<LO>_<HI>@<tag>   the net only where the two snakes' total length is at least LO and below HI (HI 999 = no upper
            limit); elsewhere the hand eval alone, which is cheaper, so the search goes deeper there at equal time. The check is made at every
            leaf, and the total length hardly differs between the leaves of one search

Weights come from bench-depth/nn/weights/ (nn_<w>x<h>.bin, and the .test file next to it, which train.py writes); a board without a
file is played as before. The engine gets src/nn.rs (bench-depth/nn/nn.rs with the weights files baked in), the files under
src/nn_weights/, a `pub mod nn;` line and a call at the end of `evaluate_inner`. The call needs the territory cells that `eval_voronoi` returns.
`cargo test -p snake-ai nn` runs the check that Rust and train.py give the same output on the same positions.

Each edit fails loudly if the text it expects is not there."""
import glob, os, re, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def swap(text, path, old, new, what):
    if old not in text:
        sys.exit(f"variant needs this text in {path} ({what}), which is not there (already applied, or the engine moved on):\n{old}")
    return text.replace(old, new, 1)


def apply(src, variant):
    percent, gate = 100, (0, 1_000_000)
    variant, _, tag = variant.partition("@")
    if variant != "nn":
        m = re.fullmatch(r"nn_gate_(\d+)_(\d+)", variant)
        if m:
            gate = (int(m[1]), int(m[2]))
        else:
            head, _, arg = variant.partition("_")
            if head != "nn" or not arg.isdigit():
                sys.exit(f"unknown nn variant: {variant}")
            percent = int(arg)
    folder = f"{HERE}/nn/weights" + (f"/{tag}" if tag else "")
    weights = sorted(glob.glob(f"{folder}/nn_*x*.bin"))
    if not weights:
        sys.exit(f"no nets in {folder} (train.py writes nn_<w>x<h>.bin)")
    os.makedirs(f"{src}/nn_weights", exist_ok=True)
    entries, tests = [], []
    for path in weights:
        name = os.path.basename(path)
        w, h = re.fullmatch(r"nn_(\d+)x(\d+)\.bin", name).groups()
        shutil.copy(path, f"{src}/nn_weights/{name}")
        entries.append(f'    ({w}, {h}, include_bytes!("nn_weights/{name}")),')
        test = path[:-4] + ".test"
        if os.path.exists(test):
            shutil.copy(test, f"{src}/nn_weights/{os.path.basename(test)}")
            tests.append(f'        ({w}, {h}, include_bytes!("nn_weights/{os.path.basename(test)}")),')
    text = open(f"{HERE}/nn/nn.rs").read()
    text = swap(text, "nn.rs", "    /*WEIGHTS*/\n", "\n".join(entries) + "\n", "weights marker")
    text = swap(text, "nn.rs", "        /*TESTS*/\n", "\n".join(tests) + ("\n" if tests else ""), "tests marker")
    text = swap(text, "nn.rs", "const NN_PERCENT: i32 = 100;", f"const NN_PERCENT: i32 = {percent};", "percent constant")
    text = swap(text, "nn.rs", "const NN_GATE: (i32, i32) = (0, i32::MAX);", f"const NN_GATE: (i32, i32) = ({gate[0]}, {gate[1]});", "gate constant")
    open(f"{src}/nn.rs", "w").write(text)

    lib = f"{src}/lib.rs"
    t = open(lib).read()
    open(lib, "w").write(swap(t, lib, "pub mod model;\n", "pub mod model;\npub mod nn;\n", "module list"))

    heur = f"{src}/heuristics.rs"
    t = open(heur).read()
    # The hand eval may or may not keep the territory cells already (the eval terms of eval.patch do).
    plain = "    let voronoi = eval_voronoi(grid, me, enemy).0;\n"
    kept = "    let (voronoi, my_cells, enemy_cells) = eval_voronoi(grid, me, enemy);\n"
    if kept in t:
        t = swap(t, heur, kept, kept + "    let (nn_mine, nn_theirs) = (my_cells, enemy_cells);\n", "voronoi call")
    else:
        t = swap(t, heur, plain, "    let (voronoi, nn_mine, nn_theirs) = eval_voronoi(grid, me, enemy);\n", "voronoi call")
    t = swap(t, heur, "\n    score\n}\n", "\n    score += crate::nn::delta(grid, me, enemy, &voronoi, &nn_mine, &nn_theirs, score);\n    score\n}\n", "end of evaluate_inner")
    open(heur, "w").write(t)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    apply(sys.argv[1], sys.argv[2])
