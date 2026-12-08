#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
example_dir="$repo_dir/data/enumerations/otava"
python_bin="${PYTHON_BIN:-python3}"

"$python_bin" \
  "$repo_dir/scripts/enumerate.py" \
  "$example_dir/YAT_R010_gapars.new" \
  --out "$example_dir/YAT_R010.enumerated.smi" \
  --max-products 100 \
  --log-level INFO

echo "Wrote $example_dir/YAT_R010.enumerated.smi"
