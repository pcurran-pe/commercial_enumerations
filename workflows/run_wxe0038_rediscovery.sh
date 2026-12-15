#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

# WXE0038 is intentionally fixed for this benchmark. The directory name is
# the current database processing version on PEserver.
ga_pars="/work/Databases/commercial_enumerations/enumerations/wuxi/202612/WXE0038_gapars.new"
references="$repo_root/workflows/WXE0038_references.smi"
output_root="/work/Development/target_rediscovery"
prepared="$output_root/prepared"
results_root="$output_root/results"
summary="$output_root/WXE0038_rediscovery_summary.tsv"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    python_bin="$PYTHON_BIN"
elif [[ -x /usr/local/src/anaconda2/envs/p37env/bin/python3 ]]; then
    python_bin="/usr/local/src/anaconda2/envs/p37env/bin/python3"
else
    python_bin="python3"
fi

workers="${WORKERS:-8}"
role_top_k="${ROLE_TOP_K:-1000}"
max_combinations="${MAX_COMBINATIONS:-100000}"
top_products="${TOP_PRODUCTS:-100}"
arthor_jobs="${ARTHOR_JOBS:-8}"
arthor_dir="${ARTHOR_DIR:-/opt/nextmove/arthor}"
production_path="${PRODUCTION_PATH:-/opt/pharmenable/Production}"
chemsailor_model="${CHEMSAILOR_MODEL:-/opt/pharmenable/Models/ChemSpace.hdf5}"

if [[ ! -f "$ga_pars" ]]; then
    echo "WXE0038 GApars file not found: $ga_pars" >&2
    exit 2
fi
if [[ ! -f "$references" ]]; then
    echo "Reference file not found: $references" >&2
    exit 2
fi

mkdir -p "$output_root" "$results_root"

required_preparation=(
    "$prepared/preparation.json"
    "$prepared/roles.tsv"
    "$prepared/reactants.tsv"
    "$prepared/features/reactants.atm_map.cfs"
    "$prepared/features/reactants.atm_map.sybyl.npy"
    "$prepared/features/reactants.atfp"
    "$prepared/features/reactants.arthor.smi"
)
preparation_complete=1
for required_path in "${required_preparation[@]}"; do
    if [[ ! -f "$required_path" ]]; then
        preparation_complete=0
        break
    fi
done

if [[ "${REBUILD_PREPARATION:-0}" == "1" || "$preparation_complete" == "0" ]]; then
    echo "Preparing WXE0038 data in $prepared"
    "$python_bin" "$repo_root/dev/rediscovery/prepare_rediscovery.py" \
        "$ga_pars" \
        --outdir "$prepared" \
        --workers "$workers" \
        --production-path "$production_path" \
        --arthor-dir "$arthor_dir" \
        --arthor-jobs "$arthor_jobs"
else
    echo "Reusing prepared WXE0038 data in $prepared"
fi

summary_tmp="$summary.tmp"
first_result=1
: > "$summary_tmp"

while IFS=$'\t' read -r target_smiles reference_name remainder; do
    if [[ -z "$target_smiles" || "$target_smiles" == \#* ]]; then
        continue
    fi
    if [[ -z "$reference_name" || -n "${remainder:-}" ]]; then
        echo "Invalid reference row in $references" >&2
        exit 2
    fi

    result_dir="$results_root/$reference_name"
    echo "Running $reference_name"
    "$python_bin" "$repo_root/dev/rediscovery/test_rediscovery.py" \
        "$ga_pars" \
        --prepared "$prepared" \
        --target "$target_smiles" \
        --outdir "$result_dir" \
        --fragment-only \
        --role-top-k "$role_top_k" \
        --max-combinations "$max_combinations" \
        --top "$top_products" \
        --chemsailor-model "$chemsailor_model" \
        --production-path "$production_path" \
        --arthor-dir "$arthor_dir" \
        --arthor-jobs "$arthor_jobs"

    if (( first_result )); then
        awk -v reference="$reference_name" -v target="$target_smiles" \
            'BEGIN { FS=OFS="\t" }
             NR==1 { print "reference", "target_smiles", $0; next }
             { print reference, target, $0 }' \
            "$result_dir/rankings.tsv" >> "$summary_tmp"
        first_result=0
    else
        awk -v reference="$reference_name" -v target="$target_smiles" \
            'BEGIN { FS=OFS="\t" }
             NR>1 { print reference, target, $0 }' \
            "$result_dir/rankings.tsv" >> "$summary_tmp"
    fi
done < "$references"

if (( first_result )); then
    echo "No references found in $references" >&2
    exit 2
fi

mv "$summary_tmp" "$summary"
echo "WXE0038 rediscovery summary: $summary"
