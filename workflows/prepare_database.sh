#!/usr/bin/env bash
set -euo pipefail

skip_remote=0
force=0
for argument in "$@"; do
    case "$argument" in
        --skip-remote|--skip_remote)
            skip_remote=1
            ;;
        --force)
            force=1
            ;;
        *)
            echo "Unknown argument: $argument" >&2
            echo "Usage: $0 [--skip-remote] [--force]" >&2
            exit 2
            ;;
    esac
done

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
database_root="${DATABASE_ROOT:-/work/Databases/commercial_enumerations}"
raw_root="$database_root/raw"
enumeration_root="$database_root/enumerations"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    python_bin="$PYTHON_BIN"
elif command -v python >/dev/null 2>&1 && \
        python -c 'import rdkit, chembl_structure_pipeline' >/dev/null 2>&1; then
    python_bin="$(command -v python)"
elif [[ -x /usr/local/src/anaconda2/envs/p37env/bin/python3 ]]; then
    python_bin="/usr/local/src/anaconda2/envs/p37env/bin/python3"
elif [[ -x /opt/anaconda3/envs/my_rdkit_env/bin/python ]]; then
    python_bin="/opt/anaconda3/envs/my_rdkit_env/bin/python"
else
    python_bin="python3"
fi

max_local_workers=8

cap_workers() {
    local name="$1"
    local value="$2"
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "$name must be a positive integer, got: $value" >&2
        exit 2
    fi
    if (( value > max_local_workers )); then
        echo "Warning: capping $name=$value at $max_local_workers local CPUs" >&2
        value="$max_local_workers"
    fi
    echo "$value"
}

feature_workers="$(cap_workers FEATURE_WORKERS "${FEATURE_WORKERS:-8}")"
conversion_workers="$(cap_workers CONVERSION_WORKERS "${CONVERSION_WORKERS:-8}")"
arthor_dir="${ARTHOR_DIR:-/opt/nextmove/arthor}"
arthor_jobs="$(cap_workers ARTHOR_JOBS "${ARTHOR_JOBS:-8}")"

mkdir -p \
    "$raw_root/wuxi" \
    "$raw_root/chemspace" \
    "$raw_root/otava" \
    "$enumeration_root"

echo "Raw data: $raw_root"
echo "Versioned enumerations: $enumeration_root"
echo "Python: $python_bin"
if (( force )); then
    echo "Mode: force regeneration"
else
    echo "Mode: resume; completed conversion and feature outputs will be reused"
fi
if (( skip_remote )); then
    echo "ChemSailor remote deployment: disabled"
else
    echo "ChemSailor remote deployment: enabled only for missing CFS files"
fi
echo "Preparing ChemSailor, SYBYL and Arthor features"

args=(
    --raw-root "$raw_root"
    --outdir "$enumeration_root"
    --versioned-layout
    --generate-fragment-features
    --feature-workers "$feature_workers"
    --conversion-workers "$conversion_workers"
    --arthor-dir "$arthor_dir"
    --arthor-jobs "$arthor_jobs"
)

if [[ -n "${GEN_CS_COMMAND:-}" ]]; then
    args+=(--gen-cs-command "$GEN_CS_COMMAND")
fi
if [[ -n "${PROCESSING_VERSION:-}" ]]; then
    args+=(--processing-version "$PROCESSING_VERSION")
fi
if (( skip_remote )); then
    args+=(--skip-remote)
fi
if (( force )); then
    args+=(--force)
fi

exec "$python_bin" "$repo_root/scripts/ingest_data.py" "${args[@]}"
