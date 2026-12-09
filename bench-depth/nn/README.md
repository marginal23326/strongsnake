# Learned eval (NNUE-style correction of the hand-written eval)

1. `nn-data` workflow: self-play games, sampled positions with the result, both snakes' scores and territories (`gen.py`, record layout in `harness/src/datagen.rs`).
2. `nn-train` workflow (or `python3 nn/train.py --data DIR --board 11x11`, e.g. on Colab): trains one net per board, prints the validation
   log-loss of the net next to the hand eval, the search score and the teacher score, writes `nn_<w>x<h>.bin` and `.test`, and checks that the Rust engine
   gives train.py's output on the test positions.
3. Commit the files to `bench-depth/nn/weights/`, then bench the variants `nn` and `nn_<P>` (P percent of the correction) with `bench-depth`.

`nn.rs` is the engine side (copied into the engine by `nn_variants.py`); its features must stay in step with `build` in `train.py`.

Net shape options (off by default; pass them through the `extra_args` box of the `nn-train` workflow): `--buckets B` gives each of B game phases its own
two upper layers (the phase is the total length of the two snakes, cut at quantiles of the training data; the engine picks one set per position, so
the cost is the same), and `--linear` adds a direct linear path from the cells and the dense numbers to the output, per bucket. Either one writes the
`SNN2` file layout (`nn.rs` describes it and still reads `SNN1`, so older nets keep working).

`--contact D` (D even: the distance between the two heads is always even) doubles the buckets: every phase bucket is split by whether the heads are at most D
steps apart, so close fights and far-apart positions get their own upper layers. (The search's own contact distance is 2.) The self-test now draws its
64 positions from all over the validation games instead of from the first ones.

`--sealed` doubles the buckets again: every bucket is also split by whether the two snakes are already in separate rooms (no cell that a head can
step into next turn is reachable from the other head; a segment that frees its cell this turn does not close it). The engine finds this out with a
flood fill over the free cells that stops as soon as the rooms meet, which is the usual case, so the cost is small but not zero. The flag is bit 15 of the
`SNN2` flags, so older files still load. `--buckets 4 --contact 2 --sealed` is 16 buckets, the most the engine has room for.

`--td M [--td-steps S]` changes the target: a share M of its teacher part comes from the teacher score of the same snake S samples later in the same game
(about 12 turns each) instead of from this position, and from the game result when the game ends first. The later verdict has seen further and knows how
the game went, which makes the label less noisy in the middle of a game. 0 (the default) is the target as before.
