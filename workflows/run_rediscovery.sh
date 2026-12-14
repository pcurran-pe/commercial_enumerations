#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 <GApars.new> <target-smiles>" >&2
    exit 2
fi

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ga_pars="$(cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")"
target_smiles="$2"

if [[ ! -f "$ga_pars" ]]; then
    echo "GApars file not found: $ga_pars" >&2
    exit 2
fi

if [[ -n "${PYTHON_BIN:-}" ]]; then
    python_bin="$PYTHON_BIN"
elif [[ -x /usr/local/src/anaconda2/envs/p37env/bin/python3 ]]; then
    python_bin="/usr/local/src/anaconda2/envs/p37env/bin/python3"
elif [[ -x /opt/anaconda3/envs/my_rdkit_env/bin/python ]]; then
    python_bin="/opt/anaconda3/envs/my_rdkit_env/bin/python"
else
    python_bin="python3"
fi

filename="$(basename -- "$ga_pars")"
name="${filename%_pars.new}"
if [[ "$name" == "$filename" ]]; then
    name="${filename%.*}"
fi

output_dir="${OUTPUT_DIR:-$(dirname -- "$ga_pars")/${name}_rediscovery}"
workers="${WORKERS:-8}"
role_top_k="${ROLE_TOP_K:-1000}"
max_combinations="${MAX_COMBINATIONS:-100000}"
proxy_pool="${PROXY_POOL:-100000}"
top_products="${TOP_PRODUCTS:-100}"
log_level="${LOG_LEVEL:-INFO}"
arthor_dir="${ARTHOR_DIR:-/opt/nextmove/arthor}"
arthor_jobs="${ARTHOR_JOBS:-8}"
chemsailor_model="${CHEMSAILOR_MODEL:-/opt/pharmenable/Models/ChemSpace.hdf5}"
production_path="${PRODUCTION_PATH:-/opt/pharmenable/Production}"

echo "Preparing exhaustive synthon features in $output_dir"
"$python_bin" "$repo_root/dev/rediscovery/prepare_rediscovery.py" \
    "$ga_pars" \
    --outdir "$output_dir" \
    --workers "$workers" \
    --production-path "$production_path" \
    --arthor-dir "$arthor_dir" \
    --arthor-jobs "$arthor_jobs" \
    --log-level "$log_level"

echo "Running diazepam rediscovery benchmark"
"$python_bin" "$repo_root/dev/rediscovery/test_rediscovery.py" \
    "$ga_pars" \
    --prepared "$output_dir" \
    --target "$target_smiles" \
    --outdir "$output_dir/results" \
    --role-top-k "$role_top_k" \
    --max-combinations "$max_combinations" \
    --proxy-pool "$proxy_pool" \
    --top "$top_products" \
    --chemsailor-model "$chemsailor_model" \
    --production-path "$production_path" \
    --arthor-dir "$arthor_dir" \
    --arthor-jobs "$arthor_jobs"

echo "Rediscovery results: $output_dir/results/rankings.tsv"
