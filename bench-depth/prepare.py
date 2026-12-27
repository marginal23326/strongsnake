#!/usr/bin/env python3
"""Builds the sources of ./cand and ./base: two copies of the engine crates, each with a variant applied. The harness (harness/) plays one
against the other; after this, `cargo build --release --manifest-path harness/Cargo.toml`.

    CAND=<variant> BASE=<variant> python3 prepare.py        (default: none for both)

A variant is one of these, or several joined with `+` (applied in that order):

  none                   the engine as it is, with its nets (crates/snake-ai/nets)
  nn@<tag>               the engine with the nets of nn/weights/<tag>/ instead (nn_<w>x<h>.bin; the .test file next to it, if there is
                         one, goes into the parity test `cargo test -p snake-ai-cand nn`); a board the tag has no net for gets the hand eval
  set_<field>_<value>    a default of AiConfig, by its field name: set_territory_control_3000, set_eat_urgency_16, set_draw_-5000000
  const_<NAME>_<value>   any `const NAME: type = ...;` of the engine: const_CONTACT_MAX_EXTENSIONS_0, const_RELEASE_TURNS_8
  <name>                 patches/<name>.patch, a diff against the repo root. A new idea that is more than a constant goes here.
  rev_<sha>              the engine as of that commit (needs full git history). First in a combination, and for CAND only: the harness
                         plays the games, and generates data, with BASE's rules and eval. Not combined with nn@ for commits
                         from before the net was part of the engine.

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
    """Replaces the engine's nets (crates/snake-ai/nets) by those of the tag."""
    folder = f"{HERE}/nn/weights/{tag}"
    weights = sorted(glob.glob(f"{folder}/nn_*x*.bin"))
    if not weights:
        sys.exit(f"no nets in {folder} (nn/train.py --out writes nn_<w>x<h>.bin)")
    nets = f"{crates}/snake-ai/nets"
    shutil.rmtree(nets, ignore_errors=True)
    os.makedirs(nets)
    entries, tests = [], []
    for path in weights:
        name = os.path.basename(path)
        w, h = re.fullmatch(r"nn_(\d+)x(\d+)\.bin", name).groups()
        shutil.copy(path, f"{nets}/{name}")
        entries.append(f'    ({w}, {h}, include_bytes!("../nets/{name}")),\n')
        test = path[:-4] + ".test"
        if os.path.exists(test):
            shutil.copy(test, f"{nets}/{os.path.basename(test)}")
            tests.append(f'        ({w}, {h}, include_bytes!("../nets/{os.path.basename(test)}")),\n')
    source = f"{crates}/snake-ai/src/nn.rs"
    for mark, lines in (("nets", entries), ("tests", tests)):
        text, n = re.subn(rf"(// {mark} begin\n).*?([ ]*// {mark} end\n)", lambda m: m[1] + "".join(lines) + m[2], read(source), flags=re.S)
        if n != 1:
            sys.exit(f"no `// {mark} begin` ... `// {mark} end` in {source}")
        write(source, text)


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
