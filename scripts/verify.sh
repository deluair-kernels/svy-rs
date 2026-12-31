#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows -type f \( -name '*.yml' -o -name '*.yaml' \) | grep . >/dev/null; then
  echo "Hosted workflows prohibited" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|target/.*|__pycache__/.*|.*\.(DONE|log|dta))$'; then
  echo "Tracked runner or generated files" >&2
  exit 1
fi
export RUSTFLAGS="-C target-cpu=native"
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --release
cargo build --locked --release --bins
clang -O3 -mcpu=native -Wall -Wextra -Werror -pthread benchmarks/paired.c -o target/paired
clang -O3 -mcpu=native -ffp-contract=off -pthread benchmarks/reference.c -o target/reference -lm
"${PYTHON:-/tmp/sota-venv/bin/python}" benchmarks/check.py
