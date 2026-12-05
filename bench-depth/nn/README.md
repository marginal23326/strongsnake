# Learned eval (NNUE-style correction of the hand-written eval)

1. `nn-data` workflow: self-play games, sampled positions with the result, both snakes' scores and territories (`gen.py`, record layout in `harness/src/datagen.rs`).
2. `nn-train` workflow (or `python3 nn/train.py --data DIR --board 11x11`, e.g. on Colab): trains one net per board, prints the validation
   log-loss of the net next to the hand eval, the search score and the teacher score, writes `nn_<w>x<h>.bin` and `.test`, and checks that the Rust engine
   gives train.py's output on the test positions.
3. Commit the files to `bench-depth/nn/weights/`, then bench the variants `nn` and `nn_<P>` (P percent of the correction) with `bench-depth`.

`nn.rs` is the engine side (copied into the engine by `nn_variants.py`); its features must stay in step with `build` in `train.py`.
