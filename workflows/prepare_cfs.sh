#!/usr/bin/env bash
set -euo pipefail

force=0
for argument in "$@"; do
    case "$argument" in
        --force)
            force=1
            ;;
        *)
            echo "Unknown argument: $argument" >&2
            echo "Usage: $0 [--force]" >&2
            exit 2
            ;;
    esac
done

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
database_root="${DATABASE_ROOT:-/work/Databases/commercial_enumerations}"
processing_version="${PROCESSING_VERSION:-$(date +%Y%m)}"
enumeration_root="$database_root/enumerations"

p37_python="${CFS_PYTHON:-/usr/local/src/anaconda2/envs/p37env/bin/python3}"
gen_cs_script="${GEN_CS_SCRIPT:-/opt/pharmenable/Production/genCSfeats.py}"

if [[ ! "$processing_version" =~ ^[0-9]{6}$ ]]; then
    echo "PROCESSING_VERSION must use YYYYMM format: $processing_version" >&2
    exit 2
fi
if [[ ! -x "$p37_python" ]]; then
    echo "ChemSailor Python was not found or is not executable: $p37_python" >&2
    exit 2
fi
if [[ ! -f "$gen_cs_script" ]]; then
    echo "genCSfeats.py was not found: $gen_cs_script" >&2
    exit 2
fi

providers=(wuxi chemspace otava)
generated=0
reused=0
unavailable=0

cfs_exists() {
    local path="$1"
    if [[ -f "$path" ]]; then
        return 0
    fi
    if [[ -d "$path" ]] && find "$path" -maxdepth 1 -type f -name '*.cfs' -print -quit | grep -q .; then
        return 0
    fi
    return 1
}

echo "Preparing ChemSailor files sequentially"
echo "Database root: $database_root"
echo "Processing version: $processing_version"
echo "Provider order: ${providers[*]}"
echo

for provider in "${providers[@]}"; do
    provider_root="$enumeration_root/$provider/$processing_version"
    reactants_path="$provider_root/reactants.tsv"
    features_dir="$provider_root/features"
    mapped_input="$features_dir/reactants.atm_map.smi"
    cfs_path="$features_dir/reactants.atm_map.cfs"

    echo "## $provider"
    echo "Provider directory: $provider_root"

    if [[ ! -d "$provider_root" ]]; then
        echo "WARNING: provider version directory is absent; skipping $provider"
        unavailable=$((unavailable + 1))
        echo
        continue
    fi
    if [[ ! -f "$reactants_path" ]]; then
        echo "WARNING: reactants.tsv is absent; skipping $provider"
        unavailable=$((unavailable + 1))
        echo
        continue
    fi
    if cfs_exists "$cfs_path" && [[ "$force" == "0" ]]; then
        echo "CFS already exists; skipping ChemSailor: $cfs_path"
        reused=$((reused + 1))
        echo
        continue
    fi
    if [[ -e "$cfs_path" ]]; then
        backup_path="$cfs_path.before-force"
        echo "Force requested; moving existing CFS to: $backup_path"
        mv "$cfs_path" "$backup_path"
    fi

    mkdir -p "$features_dir"
    echo "Creating current mapped ChemSailor input from: $reactants_path"
    PYTHONPATH="$repo_root/scripts" "$p37_python" -c '
from pathlib import Path
import sys
from fragment.features import read_unique_synthons, write_feature_input

reactants_path = Path(sys.argv[1])
mapped_input = Path(sys.argv[2])
synthons = read_unique_synthons(reactants_path)
write_feature_input(mapped_input, synthons)
print("Mapped %d unique synthons to %s" % (len(synthons), mapped_input))
' "$reactants_path" "$mapped_input"

    echo "Starting remote ChemSailor generation for $provider"
    echo "Running: $p37_python $gen_cs_script -m $mapped_input -r"
    (
        cd "$features_dir"
        "$p37_python" "$gen_cs_script" -m "$mapped_input" -r
    )

    if ! cfs_exists "$cfs_path"; then
        echo "ERROR: ChemSailor completed without creating: $cfs_path" >&2
        exit 1
    fi
    echo "Created: $cfs_path"
    generated=$((generated + 1))
    echo
done

echo "ChemSailor preparation complete"
echo "Generated: $generated"
echo "Already present: $reused"
echo "Unavailable providers: $unavailable"
echo "Next, generate/reuse local SYBYL and Arthor features with:"
echo "PROCESSING_VERSION=$processing_version $repo_root/workflows/prepare_database.sh --skip-remote"
