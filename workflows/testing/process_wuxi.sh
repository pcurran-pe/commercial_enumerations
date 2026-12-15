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
feature_workers="${FEATURE_WORKERS:-8}"
arthor_dir="${ARTHOR_DIR:-/opt/nextmove/arthor}"
arthor_jobs="${ARTHOR_JOBS:-8}"

echo "Processing WuXi raw data"
echo "Generating fragment features with $feature_workers workers"

"$python_bin" "$repo_root/scripts/ingest_data.py" \
    --raw-root "$raw_root" \
    --outdir "$enumeration_root" \
    --wuxi-only \
    --generate-fragment-features \
    --feature-workers "$feature_workers" \
    --arthor-dir "$arthor_dir" \
    --arthor-jobs "$arthor_jobs"

echo "WuXi enumerations written under $enumeration_root/wuxi"
