#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    python_bin="$PYTHON_BIN"
elif [[ -x /usr/local/src/anaconda2/envs/p37env/bin/python3 ]]; then
    python_bin="/usr/local/src/anaconda2/envs/p37env/bin/python3"
else
    python_bin="python3"
fi

enumeration_root="${ENUMERATION_ROOT:-$repo_root/data/enumerations}"
test_output="${TEST_OUTPUT:-$repo_root/data/selections/wuxi/arthor_smoke}"
arthor_dir="${ARTHOR_DIR:-/opt/nextmove/arthor}"

"$python_bin" "$repo_root/scripts/ingest_data.py" \
    --outdir "$enumeration_root" \
    --features-only \
    --feature-workers 8 \
    --arthor-dir "$arthor_dir" \
    --arthor-jobs 8

"$python_bin" "$repo_root/scripts/select_enumerations.py" \
    --references "$repo_root/workflows/references.smi" \
    --reference 1 \
    --wuxi "$enumeration_root/wuxi" \
    --enumeration WXE0038 \
    --reactants "$enumeration_root/wuxi/reactants.tsv" \
    --feature-db "$enumeration_root/wuxi/features/reactants.atm_map.cfs" \
    --arthor-db "$enumeration_root/wuxi/features/reactants.atfp" \
    --arthor-smiles "$enumeration_root/wuxi/features/reactants.arthor.smi" \
    --arthor-dir "$arthor_dir" \
    --arthor-jobs 8 \
    --scoring-config "$repo_root/workflows/scoring/current_union.json" \
    --write-component-scores \
    --outdir "$test_output"

test -s "$test_output/selection.tsv"
test -s "$test_output/component_scores.tsv"
test -s "$test_output/scoring.json"
test -n "$(find "$test_output/masks" -name '*.npz' -print -quit)"

echo "Arthor smoke test passed: $test_output"
