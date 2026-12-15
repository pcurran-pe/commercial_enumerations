#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    python_bin="$PYTHON_BIN"
elif [[ -x /usr/local/src/anaconda2/envs/p37env/bin/python3 ]]; then
    python_bin="/usr/local/src/anaconda2/envs/p37env/bin/python3"
elif [[ -x /opt/anaconda3/envs/my_rdkit_env/bin/python ]]; then
    python_bin="/opt/anaconda3/envs/my_rdkit_env/bin/python"
else
    python_bin="python3"
fi

raw_root="${RAW_ROOT:-$repo_root/data/raw}"
enumeration_root="${ENUMERATION_ROOT:-$repo_root/data/enumerations}"
conversion_workers="${CONVERSION_WORKERS:-8}"
feature_workers="${FEATURE_WORKERS:-8}"
arthor_dir="${ARTHOR_DIR:-/opt/nextmove/arthor}"
arthor_jobs="${ARTHOR_JOBS:-8}"

args=(
    --raw-root "$raw_root"
    --outdir "$enumeration_root"
    --chemspace-only
    --conversion-workers "$conversion_workers"
)

if [[ "${GENERATE_FEATURES:-0}" == "1" ]]; then
    args+=(
        --generate-fragment-features
        --feature-workers "$feature_workers"
        --arthor-dir "$arthor_dir"
        --arthor-jobs "$arthor_jobs"
    )
fi

echo "Processing Chemspace Freedom 5 raw data"
"$python_bin" "$repo_root/scripts/ingest_data.py" "${args[@]}"
echo "Chemspace enumerations written under $enumeration_root/chemspace"
