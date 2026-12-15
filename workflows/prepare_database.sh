#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
database_root="${DATABASE_ROOT:-/work/Databases/commercial_enumerations}"
raw_root="$database_root/raw"
enumeration_root="$database_root/enumerations"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    python_bin="$PYTHON_BIN"
elif [[ -x /usr/local/src/anaconda2/envs/p37env/bin/python3 ]]; then
    python_bin="/usr/local/src/anaconda2/envs/p37env/bin/python3"
elif [[ -x /opt/anaconda3/envs/my_rdkit_env/bin/python ]]; then
    python_bin="/opt/anaconda3/envs/my_rdkit_env/bin/python"
else
    python_bin="python3"
fi

feature_workers="${FEATURE_WORKERS:-8}"
conversion_workers="${CONVERSION_WORKERS:-8}"
arthor_dir="${ARTHOR_DIR:-/opt/nextmove/arthor}"
arthor_jobs="${ARTHOR_JOBS:-8}"
gen_cs_command="${GEN_CS_COMMAND:-genCSfeats.py}"

mkdir -p \
    "$raw_root/wuxi" \
    "$raw_root/chemspace" \
    "$raw_root/otava" \
    "$enumeration_root"

echo "Raw data: $raw_root"
echo "Versioned enumerations: $enumeration_root"
echo "Generating ChemSailor, SYBYL and Arthor features"

exec "$python_bin" "$repo_root/scripts/ingest_data.py" \
    --raw-root "$raw_root" \
    --outdir "$enumeration_root" \
    --versioned-layout \
    --generate-fragment-features \
    --gen-cs-command "$gen_cs_command" \
    --feature-workers "$feature_workers" \
    --conversion-workers "$conversion_workers" \
    --arthor-dir "$arthor_dir" \
    --arthor-jobs "$arthor_jobs"
