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

enumeration_root="${ENUMERATION_ROOT:-$repo_root/data/enumerations}"
selection_root="${SELECTION_ROOT:-$repo_root/data/selections/wuxi}"
references="${REFERENCES:-$repo_root/workflows/references.smi}"
scoring_config="${SCORING_CONFIG:-$repo_root/workflows/scoring/current_union.json}"
min_hits="${MIN_HITS_PER_ROLE:-10}"
arthor_dir="${ARTHOR_DIR:-/opt/nextmove/arthor}"
arthor_jobs="${ARTHOR_JOBS:-8}"
bioml_root="${BIOML_ROOT:-/opt/pharmenable/Models/BIOmodels/MLmodels}"
max_proxy_combinations="${MAX_PROXY_COMBINATIONS:-10000}"
seed="${SELECTION_SEED:-2025}"

extra_args=()
if [[ -n "${UNIPROT:-}" ]]; then
    extra_args+=(--uniprot "$UNIPROT")
fi
if [[ "${WRITE_MASKS:-1}" == "0" ]]; then
    extra_args+=(--no-masks)
fi
if [[ "${WRITE_PROXY_SCORES:-0}" == "1" ]]; then
    extra_args+=(--write-proxy-scores)
fi

mkdir -p "$selection_root"
reference_number=0
while IFS=$'\t' read -r smiles reference_id; do
    [[ -z "$smiles" ]] && continue
    reference_number=$((reference_number + 1))
    echo "Selecting WuXi space for $reference_id"
    "$python_bin" "$repo_root/scripts/select_enumerations.py" \
        --references "$references" \
        --reference "$reference_number" \
        --wuxi "$enumeration_root/wuxi" \
        --reactants "$enumeration_root/wuxi/reactants.tsv" \
        --feature-db "$enumeration_root/wuxi/features/reactants.atm_map.cfs" \
        --arthor-db "$enumeration_root/wuxi/features/reactants.atfp" \
        --arthor-smiles "$enumeration_root/wuxi/features/reactants.arthor.smi" \
        --arthor-dir "$arthor_dir" \
        --arthor-jobs "$arthor_jobs" \
        --bioml-root "$bioml_root" \
        --max-proxy-combinations "$max_proxy_combinations" \
        --seed "$seed" \
        --scoring-config "$scoring_config" \
        --min-hits-per-role "$min_hits" \
        --outdir "$selection_root/$reference_id" \
        "${extra_args[@]}"
done < "$references"

echo "Selections written under $selection_root"
