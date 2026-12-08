# Gates for the workspace: `concorde-index`, `concorde-rank`, `concorde-segment`, `concorde-highlight`,
# `concorde-stem` and the `concorde-eval` harness.

# The library crates; proofs and mutation testing cover these, not the harness.
libs := "-p concorde-index -p concorde-rank -p concorde-segment -p concorde-highlight -p concorde-stem"

# Every gate; CI and pre-commit run this.
gate: fmt clippy test doc deslop smells

fmt:
    cargo fmt --all --check

clippy:
    cargo clippy --workspace --all-targets --all-features -- -D warnings

# The modules' documentation is the specification: every link in it must resolve.
doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --document-private-items --no-deps

# Architecture: modules depend one way, stay deep, and keep their fields to themselves
# (deslop-please: `cargo install deslop-please`).
deslop:
    deslop-please --all-features

# Includes the public API snapshot (`tests/public_api.rs`).
test:
    cargo test --workspace --all-features

# Retrieval quality and cost on the evaluation datasets (crates/eval/README.md).
# `just fetch-datasets` once, then `just eval` (extra arguments go to `concorde-eval`).
datasets := "target/eval-datasets"

fetch-datasets *args:
    python3 crates/eval/scripts/fetch_datasets.py {{datasets}} {{args}}

eval *args:
    cargo run --release -p concorde-eval -- --json target/eval-report.json {{args}} $(find {{datasets}} -mindepth 1 -maxdepth 1 -type d -not -name '.*' | sort)

# The compiled mecab-ipadic 2.7.0 (PyPI `ipadic` 1.0.0) for the `ipadic-*` analyzers of `just eval`.
ipadic:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p target/ipadic
    curl -fsSL https://files.pythonhosted.org/packages/source/i/ipadic/ipadic-1.0.0.tar.gz \
        | tar xz -C target/ipadic --strip-components=3 ipadic-1.0.0/ipadic/dicdir

# Proofs over every input of the decoders (`#[cfg(kani)] mod proofs`). Needs Kani
# (`cargo install --locked kani-verifier && cargo kani setup`).
kani:
    cargo kani {{libs}}

# Every surviving mutant is a test the suite is missing. A timed-out mutant hung the suite, so the
# tests noticed it. cargo-mutants exits 3 when any mutant timed out even if others were missed, so
# the recipe fails on the list of missed mutants, not on the exit code. Extra arguments go to
# cargo-mutants: CI passes `--shard k/n` and, on a pull request, `--in-diff`.
mutants *args:
    #!/usr/bin/env bash
    set -uo pipefail
    rm -f mutants.out/missed.txt
    cargo mutants {{libs}} {{args}}
    status=$?
    # 0 all caught, 2 some missed, 3 some timed out; anything else (a failing baseline) fails.
    case $status in 0|2|3) ;; *) exit "$status" ;; esac
    if [ -s mutants.out/missed.txt ]; then
        echo "missed mutants:" >&2
        cat mutants.out/missed.txt >&2
        exit 1
    fi

# Duplication and complexity (thresholds in `.qlty/qlty.toml`). `qlty smells` exits 0 even with
# findings, so the gate counts the SARIF results and prints them before failing.
smells:
    #!/usr/bin/env bash
    set -euo pipefail
    count=$(qlty smells --all --sarif --no-upgrade-check | jq '[.runs[].results[]] | length')
    if [ "$count" -ne 0 ]; then
        qlty smells --all --no-snippets --no-upgrade-check
        echo "qlty: $count smell(s)" >&2
        exit 1
    fi

# Use the repository's git hooks (`.githooks`): format and lints before a commit, the gate before a
# push. Once per clone.
hooks:
    git config core.hooksPath .githooks

# Regenerate every crate's `tests/public-api.txt` after a deliberate API change; review the diff.
bless-api:
    UPDATE_EXPECT=1 cargo test --workspace --test public_api
