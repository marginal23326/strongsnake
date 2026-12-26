#!/usr/bin/env python3
"""Builds the sources of ./cand and ./base: two copies of the engine crates, each with a variant applied. The harness (harness/) plays one
against the other; after this, `cargo build --release --manifest-path harness/Cargo.toml`.

    CAND=<variant> BASE=<variant> python3 prepare.py        (default: none for both)

A variant is one of these, or several joined with `+` (applied in that order):

  none
  nn@<tag>               the learned eval correction with the nets of nn/weights/<tag>/ (nn_<w>x<h>.bin; the .test file next to it, if
                         there is one, goes into the parity test `cargo test -p snake-ai-cand nn`). Costs time per leaf.
  set_<field>_<value>    a default of AiConfig, by its field name: set_territory_control_3000, set_eat_urgency_16, set_draw_-5000000
  const_<NAME>_<value>   any `const NAME: type = ...;` of the engine: const_CONTACT_MAX_EXTENSIONS_0, const_RELEASE_TURNS_8
  <name>                 patches/<name>.patch, a diff against the repo root. A new idea that is more than a constant goes here.
  rev_<sha>              the engine as of that commit (needs full git history). First in a combination, and for CAND only: the harness
                         plays the games, and generates data, with BASE's rules and eval.

Everything fails loudly when what it wants to change is not there (the engine moved on)."""
import glob, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CRATES = ("snake-domain", "snake-ai")

WORKSPACE = """[workspace]
members = ["crates/snake-domain", "crates/snake-ai"]
resolver = "2"

[workspace.package]
edition = "2024"
license = "MIT"
version = "0.1.0"
"""

# The data generator records the hand eval through this switch; a build without the learned eval gets one that does nothing.
NO_NET_STUB = """
/// bench-depth stand-in: this build has no learned correction, so the eval is the hand eval already.
pub mod nn {
    pub fn hand_only<R>(f: impl FnOnce() -> R) -> R {
        f()
    }
}
"""


def read(path):
    with open(path) as f:
        return f.read()


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def swap(path, old, new):
    text = read(path)
    if text.count(old) != 1:
        sys.exit(f"expected this text exactly once in {path} (found it {text.count(old)} times; the engine moved on?):\n{old}")
    write(path, text.replace(old, new))


def apply_set(crates, spec):
    field, _, value = spec.rpartition("_")
    path = f"{crates}/snake-ai/src/config.rs"
    text = read(path)
    hits = list(re.finditer(rf"^(\s*{field}: )(-?\d[\d_]*(\.[\d_]+)?),", text, re.M))
    if len(hits) != 1:
        sys.exit(f"set_{spec}: expected one default `{field}: <number>,` in {path}, found {len(hits)}")
    m = hits[0]
    if m[3]:  # a float
        new = repr(float(value))
    else:
        if float(value) != int(float(value)):
            sys.exit(f"set_{spec}: {field} is a whole number")
        new = str(int(float(value)))
    write(path, text[: m.start(2)] + new + text[m.end(2):])
    print(f"{field}: {m[2]} -> {new}")


def apply_const(crates, spec):
    name, _, value = spec.rpartition("_")
    pattern = rf"(\bconst {name}: [^=;]+= )[^;]+;"
    hits = [p for p in glob.glob(f"{crates}/snake-ai/src/*.rs") if re.search(pattern, read(p))]
    if len(hits) != 1:
        sys.exit(f"const_{spec}: expected `const {name}: ...` in one source file, found it in {len(hits)}")
    write(hits[0], re.sub(pattern, lambda m: f"{m[1]}{value};", read(hits[0]), count=1))


def apply_nn(crates, tag):
    """Puts nn/nn.rs, with the nets of the tag baked in, into the engine as `nn`, and adds its output to every leaf eval."""
    folder = f"{HERE}/nn/weights/{tag}"
    weights = sorted(glob.glob(f"{folder}/nn_*x*.bin"))
    if not weights:
        sys.exit(f"no nets in {folder} (nn/train.py --out writes nn_<w>x<h>.bin)")
    src = f"{crates}/snake-ai/src"
    os.makedirs(f"{src}/nn_weights", exist_ok=True)
    entries, tests = [], []
    for path in weights:
        name = os.path.basename(path)
        w, h = re.fullmatch(r"nn_(\d+)x(\d+)\.bin", name).groups()
        shutil.copy(path, f"{src}/nn_weights/{name}")
        entries.append(f'    ({w}, {h}, include_bytes!("nn_weights/{name}")),\n')
        test = path[:-4] + ".test"
        if os.path.exists(test):
            shutil.copy(test, f"{src}/nn_weights/{os.path.basename(test)}")
            tests.append(f'        ({w}, {h}, include_bytes!("nn_weights/{os.path.basename(test)}")),\n')
    shutil.copy(f"{HERE}/nn/nn.rs", f"{src}/nn.rs")
    swap(f"{src}/nn.rs", "    /*WEIGHTS*/\n", "".join(entries))
    swap(f"{src}/nn.rs", "        /*TESTS*/\n", "".join(tests))
    swap(f"{src}/lib.rs", "pub mod model;\n", "pub mod model;\npub mod nn;\n")
    heur = f"{src}/heuristics.rs"
    # The call needs the territory cells. The eval may keep them already (patches/eval.patch does).
    kept = "    let (voronoi, my_cells, enemy_cells) = eval_voronoi(grid, me, enemy);\n"
    if kept in read(heur):
        swap(heur, kept, kept + "    let (nn_mine, nn_theirs) = (my_cells, enemy_cells);\n")
    else:
        swap(heur, "    let voronoi = eval_voronoi(grid, me, enemy).0;\n", "    let (voronoi, nn_mine, nn_theirs) = eval_voronoi(grid, me, enemy);\n")
    swap(f"{src}/brain.rs", "cfg: Arc::new(cfg.clone()),", "cfg: Arc::new(crate::nn::board_config(cfg, cols, rows)),")
    swap(heur, "\n    score\n}\n", "\n    score += crate::nn::delta(grid, me, enemy, &voronoi, &nn_mine, &nn_theirs, score);\n    score\n}\n")


def apply_variant(tree, variant):
    crates = f"{tree}/crates"
    patch = f"{HERE}/patches/{variant}.patch"
    if variant == "none":
        return
    if variant.startswith("nn@"):
        apply_nn(crates, variant[3:])
    elif variant.startswith("set_"):
        apply_set(crates, variant[4:])
    elif variant.startswith("const_"):
        apply_const(crates, variant[6:])
    elif variant.startswith("rev_"):
        for crate in CRATES:
            shutil.rmtree(f"{crates}/{crate}")
        archive = subprocess.run(["git", "-C", REPO, "archive", variant[4:], *(f"crates/{c}" for c in CRATES)], check=True, capture_output=True)
        # -m: fresh mtimes. git archive stamps the commit time, and cargo would reuse a stale build.
        subprocess.run(["tar", "-x", "-m", "-C", tree], input=archive.stdout, check=True)
    elif os.path.exists(patch):
        subprocess.run(["patch", "-p1", "-d", tree, "--no-backup-if-mismatch", "-i", patch], check=True)
    else:
        known = ", ".join(sorted(os.path.basename(p)[:-6] for p in glob.glob(f"{HERE}/patches/*.patch")))
        sys.exit(f"unknown variant: {variant} (see the top of prepare.py; patches: {known})")


def build(name, variant):
    tree = f"{HERE}/{name}"
    shutil.rmtree(tree, ignore_errors=True)
    for crate in CRATES:
        shutil.copytree(f"{REPO}/crates/{crate}", f"{tree}/crates/{crate}", copy_function=shutil.copyfile)
    write(f"{tree}/Cargo.toml", WORKSPACE)
    for part in variant.split("+"):
        apply_variant(tree, part)
    return tree


def main():
    cand_variant, base_variant = os.environ.get("CAND") or "none", os.environ.get("BASE") or "none"
    cand = build("cand", cand_variant)
    base = build("base", base_variant)
    lib = f"{base}/crates/snake-ai/src/lib.rs"
    if "mod nn;" not in read(lib):
        write(lib, read(lib) + NO_NET_STUB)
    # Cargo cannot hold two packages of one name in a lockfile, so the candidate gets its own names.
    for crate in CRATES:
        manifest = f"{cand}/crates/{crate}/Cargo.toml"
        swap(manifest, f'name = "{crate}"\n', f'name = "{crate}-cand"\n')
    manifest = f"{cand}/crates/snake-ai/Cargo.toml"
    text, n = re.subn(r"^snake-domain = .*$", 'snake-domain = { package = "snake-domain-cand", path = "../snake-domain" }', read(manifest), flags=re.M)
    if n != 1:
        sys.exit(f"no single `snake-domain = ...` line in {manifest}")
    write(manifest, text)
    print(f"ready: cand = {cand_variant}, base = {base_variant}")


if __name__ == "__main__":
    main()
