# Learned eval (NNUE-style correction of the hand-written eval)

1. `nn-data` workflow: self-play games, sampled positions with the result, both snakes' scores and territories (`gen.py`, record layout in `harness/src/datagen.rs`).
2. `nn-train` workflow (or `python3 nn/train.py --data DIR --board 11x11`, e.g. on Colab): trains one net per board, prints the validation
   log-loss of the net next to the hand eval, the search score and the teacher score, writes `nn_<w>x<h>.bin` and `.test`, and checks that the Rust engine
   gives train.py's output on the test positions.
3. Commit the files to `bench-depth/nn/weights/`, then bench the variants `nn` and `nn_<P>` (P percent of the correction) with `bench-depth`.

## One command per experiment (the `nn-exp` workflow)

`nn-exp` chains the steps above: it trains a net on named data, benches it, and prints a short result, without anything being committed or any run id copied
around. It only calls the `nn-train` and `bench-depth` workflows (same steps, same defaults), so results are the same as doing it by hand.

```
gh workflow run nn-exp.yml -R OWNER/REPO -f name=t5x -f data="mix lf15 it" -f train_args="--label-temp 0.4" -f base=nn@t5itall
```

- `name`: letters, digits and `_`. The nets are saved as `weights-<name>-<board>` and benched as the variant `nn@<name>`.
- `data`: names from `datasets.txt` (one line per name, ids on the right side), or the name given to an `nn-data` run (`gh workflow run nn-data.yml -f name=lf15 ...`;
  the run is then titled `data lf15 | ...` and found by that), or plain run ids. `resolve_data.py` does the lookup and the log shows which run ids a name became.
- `train_args`: extra `train.py` options; everything else is `train.py`'s defaults. `hidden`, `epochs`, `lam`, `max_pos` have their own boxes.
- `base`: a committed net (`nn@t5itall`) or `none`. `cand` defaults to `nn@{name}`; write `nn@{name}+qext_3` to add a search variant. `depth`, `depth_cand`,
  `minutes` are the bench's (defaults 4, empty, 30).
- The result is the last job's summary (`digest.py`): what was trained on which run ids, then the Elo rows. The full bench summary (with how games ended) is
  in the `bench` job's summary. Run titles in the Actions list say what each run is (`exp <name> | data ... | options | vs <base>`).
- To keep a net that won, the digest prints a PowerShell command that copies its files into `bench-depth/nn/weights/<name>/`; commit them, then
  `nn@<name>` also works in any other bench. A bench can also use an uncommitted net directly: `bench-depth` has the inputs `weights_tag` and `weights_run`.

`nn.rs` is the engine side (copied into the engine by `nn_variants.py`); its features must stay in step with `build` in `train.py`.

Net shape options (off by default; pass them through the `extra_args` box of the `nn-train` workflow): `--buckets B` gives each of B game phases its own
two upper layers (the phase is the total length of the two snakes, cut at quantiles of the training data; the engine picks one set per position, so
the cost is the same), and `--linear` adds a direct linear path from the cells and the dense numbers to the output, per bucket. Either one writes the
`SNN2` file layout (`nn.rs` describes it and still reads `SNN1`, so older nets keep working).

`--contact D` (D even: the distance between the two heads is always even) doubles the buckets: every phase bucket is split by whether the heads are at most D
steps apart, so close fights and far-apart positions get their own upper layers. (The search's own contact distance is 2.) The self-test now draws its
64 positions from all over the validation games instead of from the first ones.

`--lead` (needs `--contact`, not with `--sealed`) splits the close-heads buckets again by whether this snake is shorter than, as long as, or longer than the other:
four buckets per phase (heads not close, close and shorter, close and equal, close and longer) instead of two, 16 with `--buckets 4`. In a head-on clash the longer
snake survives and equal lengths kill both, so this is where length decides the position; nothing changes per move. It is bit 12 of the `SNN2` flags, so older
files still load.

`--sealed` doubles the buckets again: every bucket is also split by whether the two snakes are already in separate rooms (no cell that a head can
step into next turn is reachable from the other head; a segment that frees its cell this turn does not close it). The engine finds this out with a
flood fill over the free cells that stops as soon as the rooms meet, which is the usual case, so the cost is small but not zero. The flag is bit 15 of the
`SNN2` flags, so older files still load. `--buckets 4 --contact 2 --sealed` is 16 buckets, the most the engine has room for.

`--bands margin:T` or `--bands dist:T` splits the territory planes by how far a cell is from the heads (Manhattan distance; `d_o` = to the cell's owner's
head, `d_e` = to the other head). `margin:T` puts a cell into the "special" territory plane when `d_e - d_o <= T` (close to the border between the two
territories), `dist:T` when `d_o >= T` (far from its owner); the rest stay in the plain plane. It adds two planes (17, 18) but each cell is still in exactly one
territory plane, so the first layer sums the same number of rows; the engine only adds one extra "difference" row per special cell, which costs about 10% per
node in our test, so judge it with an equal-time bench. Flags: bit 14 = bands, bit 13 = the `dist` rule, and an i16 T after the edges. `d_e - d_o` has the same
parity as the head distance (always even), so for `margin` only even T give different nets. Needs the territory group (`--groups` bit 8, the default).

Tree samples. The net is judged at the search's leaves, which are positions after moves nobody plays, while a game's own positions never get there. `nn-data` with
`leaf` N (`gen.py --leaf N`) adds N more positions per sampled position: 2 to 6 turns of random play (moves that do not die at once) away from it, labelled
by the teacher search like any other. They are written after the game's own records with flag bit 1, and the game itself is played and recorded exactly as
without `leaf`. train.py trains on them with the teacher's score alone (they have no result of their own), never validates on them, and fits the scales and
cuts the buckets on the game's own positions only, so a net trained with them is directly comparable. `--tree-only` leaves out the game's own positions of the
files that have tree samples, so that only the samples are added to older data (`data_run="<mix runs> <leaf run>"`). `--td` does not work with them.

Game variety. `weak_depth` D (`gen.py --weak-depth D --weak-pct P`) makes P percent of the games mismatches: one snake (random) searches only to depth D for the
whole game. The records are as always (the score fields are still the searches at `depth` of both snakes, the teacher is unchanged), only the positions differ.
`close` C (`--close C`) starts the snakes on random squares with an even head distance of 4 to C instead of the standard start. Both are off by default and the
data is then byte for byte what it was. (Depth-3 self-play added to the mix helped 16x9 by +21 and hurt 11x11 by -11, hence these.)

`--td M [--td-steps S]` changes the target: a share M of its teacher part comes from the teacher score of the same snake S samples later in the same game
(about 12 turns each) instead of from this position, and from the game result when the game ends first. The later verdict has seen further and knows how
the game went, which makes the label less noisy in the middle of a game. 0 (the default) is the target as before.
