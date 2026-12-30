# bench-depth: measuring and training the engine

For AI agents working on this repo. Everything that costs real CPU runs on GitHub Actions (20 runners x 3 workers per job); the owner
dispatches the runs and pastes the summaries back.

## Working with the owner

- Deliver changes as patches that pass `git apply --check --whitespace=nowarn` on a fresh clone of the latest `main`. The owner commits.
- Do not run benches, data generation or real training locally; only tiny smoke tests.
- The owner uses PowerShell on Windows. Variable names there ignore case (`$r` and `$R` are one variable).
- Say for every change whether it changes play. Byte-identical output is not required when something else is stronger.
- Goal: the strongest engine, and a training set that gets the same result from much less data. Weight tuning and picking lucky seeds come last.

## Map

| | |
|---|---|
| `prepare.py` | builds `cand/` and `base/` (two copies of `crates/` with variants applied); the header lists the variant forms |
| `harness/` | the Rust program: `match` (play), `gen` (training data), `cost` (nodes and ns per node). `key=value` arguments, see `src/main.rs` |
| `run.py` | runs `match` workers, and turns their `PAIR` lines into the summary tables |
| `patches/` | variants that are more than a constant: `patches/<name>.patch` is the variant `<name>` |
| `../crates/snake-ai/src/nn.rs`, `../crates/snake-ai/nets/` | the engine's eval on boards with a net, and the nets (`t27e` 11x11, `final9` 9x9). `prepare.py` swaps the nets for `nn@<tag>` |
| `nn/train.py`, `fastcells.{py,c}` | the trainer. The features are defined in all of `nn.rs`, `train.py` and `fastcells.c`: change them together |
| `nn/gen.py`, `resolve_data.py`, `datasets.txt` | data generation; names of data runs and their download |
| `nn/rescore.py` | computes the hand eval of recorded positions again (`nn-train` does it before every training) |
| `nn/score.py` | scores nets on a yardstick data set in minutes |
| `nn/weights/<tag>/` | trial nets, used as `nn@<tag>`; none are committed (an `nn-exp` run keeps its net as an artifact) |

Workflows (`.github/workflows/`): `nn-data` (positions) -> `nn-exp` (= `nn-train` + `bench-depth`); `nn-score`, `cost-diag`.
`trainer.yml` belongs to the engine's own trainer (`src/services/trainer`), not to this folder.

## Commands

```powershell
$repo = "marginal23326/strongsnake"
# bench a variant against the engine
gh workflow run bench-depth.yml -R $repo -f depth=5 -f cand=const_CONTACT_DISTANCE_4 -f base=none
# data (the defaults are the current recipe), then a net trained on named data and benched against the base
gh workflow run nn-data.yml -R $repo -f name=sh9 -f boards=9x9
gh workflow run nn-exp.yml -R $repo -f name=t9a -f data="std sh9" -f train_args="--near 3"
# adopt a net that won (then commit crates/snake-ai/nets)
.\bench-depth\nn\keep.ps1 t9a
```

Smoke test locally (Linux, seconds):

```bash
cd bench-depth && python3 prepare.py && cargo build --release --manifest-path harness/Cargo.toml
./harness/target/release/harness match seed=1 pairs=2 board=11x11 turns=1500 a=cand:3 b=base:3 secs=60
(cd cand && cargo test --release -p snake-ai-cand nn)     # parity: the engine computes what train.py computed (the nets' .test files)
```

## Reading results

- One bench is noisy, about +-10 Elo. Decide on the interval, and repeat or lengthen a run before trusting a small gain. Both boards
  (11x11, 9x9) are reported; a change can help one and hurt the other.
- `depth=N` compares at equal depth. A variant that costs time per node needs `depth_cand=N~M` (a time-matched mix); `cost-diag` says
  whether it does.
- The first line of an `nn-exp` summary says which data and options made the net.
- Validation loss is for watching one run. It does not compare across data mixes, and it goes flat long before strength does.

## Data

- A data run is found by the title `data <name> | ...` and an experiment by `exp <name> | ...`; renaming `nn-data.yml`, `nn-exp.yml` or their
  `run-name` breaks `resolve_data.py`, `keep.ps1` and `nn-score.yml`.
- GitHub deletes artifacts (the training data) after 90 days by default. Data that matters has to be kept elsewhere or made again.
- Seeds differ by data run number, and `train.py` drops repeated positions.
- The teacher's score is a leaf eval plus the eat rewards on its line (`teacher_eat`).
- When another net wins: `nn/keep.ps1 <name>` copies its `.bin` and `.test` files into `crates/snake-ai/nets/`. The defaults of `nn-exp` `base` and `nn-data`
  `engine` are `none`, the engine as it is, so nothing else changes; a data run's commit says which nets played it.
- A running or queued workflow uses the commit it was dispatched at, so changing `main` does not disturb it.

## Already tried

Net training, Elo against `t5it2all` at depth 4 (all / 11x11 / 16x9), 2026-12; a plain retrain, the control, scored +14 / -1 / +34:

- `--canon`: +48 / +31 / +73. Adopted (`t6canon`).
- Shared "factorised" first-layer weights: -39 / -52 / -21. Dropped.
- Half the data: -9. Half the data with twice the epochs: +8. Training is limited by steps, not by data.
- Warm start (`--init`, 3 data sets, 2 epochs): +9. Labels from the playing search (`--label score`): +12. One side's labels (`--one-side`):
  +12. Without `mix`: +15. Two depth-2 11x11 sets: +12. All about the control: cheaper data costs little or nothing measurable.
- Against `t6canon`: `--near 3` +47 at equal depth and +30 at equal time (`--near 5` +27, `--near 2` +40 at equal depth), 12 epochs +8,
  `--canon-diag` +3 (not shown), `--lr 2e-3` -16, `--label score --one-side` -8.
- `t10all` (`--canon-diag --near 3`, 12 epochs, the data of `std`): +72 at equal depth. Adopted.
  Experiments stay at 6 epochs (half the time); 12 is for the final training.
- One new 11x11 run from a stronger engine, added to the old data, gave +30. That run alone was several times all of the old 11x11 data
  (and so several times the training steps), so how much came from the stronger engine is not known. Compare data at equal amounts
  (`--subsample`); the bench summary lists the amounts.
- Teacher 3 did as well as teacher 4, both better than 6. Labels without the eat reward: +9 on 16x9 once, no difference on 11x11.
- The limit on the net's correction was 100 territory cells (0.65 logits on 11x11). Lifted to about 2 logits: +15 on 11x11 with `t11fresh`,
  no difference on 9x9. Now set in logits (`const_NN_CAP_LOGITS_<x>`).
- The eat reward is added by the search on top of the net, so it has to be chosen with the net on, per board. With `t11fresh`: 11x11 did
  best near 35 percent of the engine's (+24), 9x9 near 160 percent (+10); `nn.rs` sets these (`const_EAT_PERCENT_11X11_<p>`). Hand eval
  weights tuned without a net (eat reward 7 times larger) lost over 100 Elo on 11x11 under a net trained on them, mostly through this.
- With `t11fresh`'s data (6 epochs): `--no-hand`, the net as the whole eval, +12 on 11x11 and +5 on 9x9; its eat reward is not tuned
  yet. 3 epochs instead of 6: -2 and -5.
- `t15pure` (the `--no-hand` net) against the engine without a net: +320 at equal depth 4; with the net at a `5~6` mix against depth 6,
  +208 (11x11 +341, 9x9 +187). Its eat reward: 11x11 lost 6 at both 15 and 70 percent; 9x9 was level at 100 and lost 18 at 230. Kept.
- `--square` on top of `--no-hand` (`t17sq`): +12 on 11x11, +15 on 9x9 at equal depth. Adopted: the `nn-exp` defaults train this way.
- The engine carries `t17sq`'s nets (the lines above are from when a net was a variant; `none` now means the engine with them). The hand
  eval only judges boards without a net: its weights, and `trainer`'s tuning of them, change nothing on 11x11 and 9x9 except the eat reward
  and urgency, which belong to the search.
- The best values of `--lr`, `--lam`, `--label-temp`, `--buckets`, `--contact`, `--tree-keep` are noted in `train.py --help`.
- Depth-3 self-play added to the data: 16x9 +21, 11x11 -11.
- Labelling forced wins and losses as certain (1 and 0), though the game ends that way about 98 times in 100: -85 on 11x11, -30 on
  9x9 against `t17sq`. Removed. How certain a decided position is labelled matters a lot; `--certain` sets it.
- Fresh data from `t17sq` (`g17e0 g17n9`, 18.9M 11x11 and 18.1M 9x9 positions used) against `t17sq` itself (82M and 58M): +94 on
  9x9, -35 on 11x11 (`t19new`). The old 9x9 data had been played by the hand eval (its engine had no 9x9 net), the old 11x11 data by a
  net. Who plays the games counts for far more than how many positions there are. `g17e0 g17n9` with `t19new` as the base is the
  cheap screening setup (about 35 minutes of training a board).
- `--score-cut`, `g17e0 g17n9` against `t19new` (cut 1e6), 11x11 / 9x9: 5e5 +30 / +10, 2.5e5 -10 / +35, 1.5e5 -140 / +11. Made the
  default per board. The cut is in eval units, so what it means depends on how sure the net that labelled the data is: data from a
  net trained with these cuts has smaller scores, and the values need checking again on it.
- The cut is now `--certain` (the probability a teacher's score may reach, fitted scale per data folder): 0.71 on 11x11 and 0.75 on 9x9
  are what the best cuts came to on `g17`. Nets trained with them are only a little differently scaled (11x11 about a third surer per unit,
  9x9 the same).
- `d11e0 g17e0` with the cut at 5e5 (`t24mix`, 62.6M) against `t17sq` (82M): +46 on 11x11. At equal size (18.9M), old `d11e` data lost
  17 to fresh `g17e0`.
- Eat reward on the `--score-cut` nets (`t24mix`, `t22c25`), against 35 / 160 percent: 20 / 90 gave +6 on 11x11 and +14 on 9x9,
  60 / 240 lost 16 and 26. Now 20 / 90.
- More fresh data: `t25n9` (`g17n9 g19n9`, 78M) +36 on 9x9 over `t22c25` (18M); `t26big` (`g19e0 g17e0`, 76M) +7 on 11x11 over
  `t24mix` (`d11e0 g17e0`, 63M).
- Eat reward again, against 20 / 90, 11x11 / 9x9: 0 / 0 +5 / -5, 5 / 25 +5 / +9, 10 / 50 +10 / +11. Now 10 / 40.
- Next round of fresh data: `t27e` (`g19e0 g21e0`) +7 on 11x11, `t28n9` (`g19n9 g21n9`, subsample 0.65) +14 on 9x9, each against the
  net before at about the same number of positions. The gains from new data are getting smaller.
- First layer of 128 (`t29h128` 9x9, `t31h128` 11x11): +21 on 9x9 at equal depth; at equal time (`5~6` against 6) +4 on 9x9 and
  +8.5 on 11x11. Not adopted: small, and every evaluation costs about twice as much.
- Half of `t27e`'s positions (`--thin 0.5`): -21. On 11x11 more positions still help, and the full set is close to the runner's memory.
- The committed trial nets were deleted when the net work wound down; git history has them. Tags above are `nn-exp` runs.
- Longer training on the engine nets' data, against those nets: 12 epochs on 9x9 (`final9`) +10, adopted; 9 epochs on 11x11
  (`final11`) +2 (-0.1 to +3.8), not adopted. The net work ended here (2026-12-30).

Search and eval (Elo against the engine of that day):

- Landed: enemy food pull at 150 (+7.5; 100 and 200 about the same, 300 nothing); contact extension at distance 2, first extension of a line
  only (+6); ordering with clash hint and history malus (+2 to +3).
- Not better: contact extension with two plies (+3), distance 4 (-5), in every position (-1 at equal time), only when not longer (-1),
  next to food (-5); narrower root window (K=40 and below cost more nodes than they save); convex room term (+1.5); food-on-territory (-6),
  food race (+2); enemy length against me (0).

Removed from the code (find them in git history): trainer options `--linear --bands --lead --sealed --features --groups --td --loss-exp
--dropout --init-out --teach-scale --factor --hidden2 --tree-only --keep`, the eval, territory, shape and fill-solver variants, late move
reductions, weak-side data, the asymmetry and per-commit cost tools, the lost-position and proven-result reports.

Net speed (measured on one machine, 2026-12; the net is under half of the cost of a searched position):

- Tighter AVX2 code in `nn.rs`: about 18% less time per net evaluation, 6% less per searched position, same outputs.
- Not worth it: updating the first layer incrementally (about 64 of 105 active rows change between evaluations), a cache of net outputs (only
  7-9% of evaluations repeat), prefetching the rows (slower), a profile-guided build (no difference).
