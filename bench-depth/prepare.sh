#!/usr/bin/env bash
# Builds ./cand and ./base: two copies of the engine crates, each with one named variant applied. The harness plays
# one against the other. CAND and BASE name the variants (default: cand = none, base = none).
#
#   none         the engine as it is (it already has sym_tail, vor_len, vor_time, vor_eat, the enemy food pull and the head/tail Zobrist keys)
#   no_hopeful   the hopeful-move step (prefer_hopeful_move) never changes the move
#   food_fade_<LO>_<HI>
#                eval variant (bench-depth/eval_variants.py explains it): fades the food pull as the board fills. (sym_len,
#                sym_tail, vor_len, vor_time and vor_eat are settled or in the engine now, and the seal verdicts are gone.)
#   en_pull_<P>  the enemy's food pull (landed at 150) set to P percent of the one on my side; changes play
#   no_cramp, cramp_scale_<P>, cramp_c_<C>  the room term (a snake with under 1.3 Voronoi cells per body segment is penalised;
#                it is in the engine): no_cramp removes it, cramp_scale_<P> sets its weight to P percent, cramp_c_<C> its threshold to C/10
#   vor_time_<N> the Voronoi expansion frees body segments for the first N turns only (the engine uses 16)
#   qext_<N>     at most N quiescence extensions per line instead of the engine's value (no extension at all was clearly worse)
#   cext_<N>     at most N contact extensions per line instead of the engine's 1 (0 = the contact extension off; the long-snake one stays)
#   cdist_<N>    the contact extension fires for heads within N steps instead of 2 (the distance is always even; only even N differ)
#   dense_min_<N>  the quiescence extension runs when both snakes are at least N long (the engine: 16)
#   scale_<weight>_<pct>  one default weight of AiConfig at <pct>% of its value (bench-depth/weight_variants.py): weights are
#                length, eat, urg (eat_urgency), terr, fint, fthr, fexp (food curve), draw (score of a draw); e.g. scale_terr_140.
#                Same depth, same cost.
#   set_<weight>_<value>  one default weight set to that value (trainer results). Same depth, same cost.
#   rev_<sha>    the engine (snake-ai, snake-domain) of that commit, e.g. rev_2bf6527; first in a combination. Needs full git
#                history. Use it for `cand` only: the harness plays the games with `base`'s rules (start rules etc.), which
#                an older commit does not have. The harness is built without the asym diagnostic when one is used.
#   lmr_mild     mild late-move reductions (bench-depth/search_variants.py explains it)
#   forced_<N>, nomove  forced-move extension at the leaves (bench-depth/search_variants.py explains it); changes play, about 1.05x nodes
#   parity, parity_all, tail_<K>, ratio_<K>  territory-term ideas from other strong snakes (checkerboard-usable cells, tail control,
#                space as a share; bench-depth/territory_variants.py explains them); change play, no cost to speak of
#   parity_sealed, sealed_<P>  the same family, for positions where the snakes are already in separate rooms (checkerboard-usable cells
#                only there; the territory difference at P percent there); bench-depth/territory_variants.py explains them; change play
#   fill, fill_<margin>_<nodes>  sealed-room fill solver: when the snakes are in separate rooms, the move that lets me make the most moves in my
#                room replaces the search's if it fills <margin> more (bench-depth/fill_variants.py, fill_solver.rs explain it); changes play, costs time only in sealed positions
#   edges_<P>, core_<P>  territory shape from the Tron post-mortem (a1k0n): P/100 cell per edge inside each territory; dead-end branches but the
#                longest not counted, P percent of the difference added (bench-depth/shape_variants.py explains them); change play, a few bit operations per eval
#   nn_gate_<LO>_<HI>[@<tag>]  the net only while the two snakes' total length is in [LO, HI) (HI 999 = no limit), the hand eval alone elsewhere: cheaper there
#   nn, nn_<P>, nn@<tag>   the learned eval correction (bench-depth/nn: gen.py makes data, train.py trains, nn_variants.py explains the variant): the net's
#                output added to every leaf eval, in full or at P percent; needs nets in bench-depth/nn/weights; changes play, costs time per leaf
#   patch        bench-depth/candidate.patch applied (a diff against the repo root; the file is not shipped)
#
# Results already in, so they are not run twice (variants of these that were removed are in git history; arena Elo of the candidate
# against the engine of that day, at equal time when the cost differed):
#   en_pull_<P> (kept above): +7.2 at 100, +7.5 at 150, +8.2 at 200, 0 at 300; 150 is landed. en_len (the enemy's length counted against me): nothing.
#   Food terms: food_terr_50 -6.4, food_race_200 +2.4; the weights were tuned earlier (commits 3a82b29, 3e57e1f). cramp_sq_100 (convex room term): +1.5.
#   Contact extension (heads within 2 steps, one more turn at the leaf, first extension of a line only): +6.0, landed. Not better: two plies
#   (+3.0), distance 4 (-5.4), in every position with no cap (+21 at equal depth but -1.4 at equal time), only when my snake is not longer (-1.4),
#   only in dense endgames (+5.1), plus a head next to food (-5.2), plus forced moves (-1.1 and -0.6). Head distance keeps its parity, so
#   distance 3 is the same test as 2; only even distances differ.
#   Move ordering: ord_clash+hist_malus (pure speed, -6.5% time) +1.8 to +2.9, landed. Narrower root window: K=100 +2.7, K=40 -0.4, K=20 and K=5 cost more
#   nodes than they save. Little is left there: the first move cuts about 91% of the time and the history does the ordering.
#
# Variants combine with `+`: `qext_5+no_hopeful` is the extension cap 5 with the hopeful-move step off.
set -euo pipefail
cd "$(dirname "$0")"
CAND="${CAND:-none}"
BASE="${BASE:-none}"

# Rewrites `file` and fails loudly if the text it was meant to change is not there (the engine source moved on).
swap() { # file old new
  python3 - "$1" "$2" "$3" <<'PY'
import sys
path, old, new = sys.argv[1:]
text = open(path).read()
if old not in text:
    sys.exit(f"variant needs `{old}` in {path}, which is not there")
open(path, "w").write(text.replace(old, new, 1))
PY
}

# Sets `const NAME: usize = <old>;` to a new value, whatever the old one is; fails loudly if the constant is not there.
swap_const() { # file name value
  python3 - "$1" "$2" "$3" <<'PY'
import re, sys
path, name, value = sys.argv[1:]
text = open(path).read()
new, n = re.subn(rf"(const {name}: usize = )[^;]+;", rf"\g<1>{value};", text, count=1)
if n != 1:
    sys.exit(f"variant needs `const {name}: usize = ...;` in {path}, which is not there")
open(path, "w").write(new)
PY
}

apply_variant() { # dir variant
  local d=$1 search=$1/crates/snake-ai/src/search.rs
  case "$2" in
    none) ;;
    no_hopeful) swap "$search" "if depth == 0 || !is_proven_loss(root.score, cfg) {" "if true {" ;;
    patch) patch -p1 -d "$d" --no-backup-if-mismatch < candidate.patch ;;
    speed|eval) patch -p1 -d "$d" --no-backup-if-mismatch < "$2.patch" ;;
    rev_*) # the engine of an older commit (needs full git history); put it first in a combination
      rm -rf "${d:?}/crates/snake-domain" "${d:?}/crates/snake-ai"
      git -C .. archive "${2#rev_}" crates/snake-domain crates/snake-ai | tar -x -m -C "$d" ;; # -m: fresh mtimes, git archive stamps the commit time and cargo would reuse a stale build
    qext_*) swap_const "$search" QUIESCENCE_MAX_EXTENSIONS "${2#qext_}" ;;
    cext_*) swap_const "$search" CONTACT_MAX_EXTENSIONS "${2#cext_}" ;;
    cdist_*) swap "$search" "const CONTACT_DISTANCE: i32 = 2;" "const CONTACT_DISTANCE: i32 = ${2#cdist_};" ;;
    vor_time_*) swap_const "$d/crates/snake-ai/src/voronoi.rs" RELEASE_TURNS "${2#vor_time_}" ;;
    dense_min_*) swap_const "$d/crates/snake-ai/src/heuristics.rs" DENSE_MIN_LEN "${2#dense_min_}" ;;
    scale_*) # scale_<weight>_<percent>, e.g. scale_terr_70: that default weight at 70% of its value
      IFS=_ read -r _ w pct <<< "$2"
      python3 weight_variants.py "$d/crates/snake-ai/src/config.rs" "$w" "$pct" ;;
    set_*) # set_<weight>_<value>, e.g. set_eat_6436: that default weight set to the value (a trainer result)
      IFS=_ read -r _ w val <<< "$2"
      python3 weight_variants.py "$d/crates/snake-ai/src/config.rs" "$w" "$val" set ;;
    food_fade_*|en_pull_*|no_cramp|cramp_scale_*|cramp_c_*) python3 eval_variants.py "$d/crates/snake-ai/src/heuristics.rs" "$2" ;;
    lmr_mild|nomove|forced_*) python3 search_variants.py "$d/crates/snake-ai/src" "$2" ;;
    parity|parity_all|parity_sealed|sealed_*|tail_*|ratio_*) python3 territory_variants.py "$d/crates/snake-ai/src" "$2" ;;
    fill|fill_*) python3 fill_variants.py "$d/crates/snake-ai/src" "$2" ;;
    edges_*|core_*) python3 shape_variants.py "$d/crates/snake-ai/src" "$2" ;;
    nn|nn_*|nn@*) python3 nn_variants.py "$d/crates/snake-ai/src" "$2" ;;
    *) echo "unknown variant: $2" >&2; exit 1 ;;
  esac
}

rm -rf cand base
for pair in "cand:$CAND" "base:$BASE"; do
  d=${pair%%:*}
  mkdir -p $d/crates
  cp -r ../crates/snake-domain ../crates/snake-ai $d/crates/
  cat > $d/Cargo.toml <<'TOML'
[workspace]
members = ["crates/snake-domain", "crates/snake-ai"]
resolver = "2"

[workspace.package]
edition = "2024"
license = "MIT"
version = "0.1.0"
TOML
  IFS=+ read -ra variants <<< "${pair#*:}"
  for v in "${variants[@]}"; do apply_variant "$d" "$v"; done
done
# Cargo cannot hold two different packages with the same name in one lockfile, so the candidate gets its own names.
sed -i 's/^name = "snake-domain"/name = "snake-domain-cand"/' cand/crates/snake-domain/Cargo.toml
sed -i 's/^name = "snake-ai"/name = "snake-ai-cand"/' cand/crates/snake-ai/Cargo.toml
sed -i 's|^snake-domain = .*|snake-domain = { package = "snake-domain-cand", path = "../snake-domain" }|' cand/crates/snake-ai/Cargo.toml
# The symmetry diagnostic calls the eval directly, whose signature differs in older engines.
mkdir -p .cargo
# `has_nn`: the base engine has the learned correction, which the data generator must then switch off to record the hand eval.
flags=()
[[ "$CAND+$BASE" == *rev_* ]] && flags+=('"--cfg", "no_asym"')
[[ "+$BASE" =~ \+nn(_[0-9]+)?(@[A-Za-z0-9_.-]+)?(\+|$) ]] && flags+=('"--cfg", "has_nn"')
if (( ${#flags[@]} )); then
  printf '[build]\nrustflags = [%s]\n' "$(IFS=,; echo "${flags[*]}")" > .cargo/config.toml
else
  rm -f .cargo/config.toml
fi
echo "ready: cand = $CAND, base = $BASE"
