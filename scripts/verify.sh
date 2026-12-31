#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows -type f \( -name '*.yml' -o -name '*.yaml' \) | grep . >/dev/null; then
  echo "Hosted workflows prohibited" >&2
  exit 1
fi
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo build --release --bins
clang -O3 -ffp-contract=off -pthread benchmarks/reference.c -o target/reference -lm
python3 benchmarks/check.py
