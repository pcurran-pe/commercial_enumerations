#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${PYTHON_BIN:-}" ]]; then
    python_bin="$PYTHON_BIN"
elif python3 -c 'import chembl_structure_pipeline' >/dev/null 2>&1; then
    python_bin="python3"
elif [[ -x /opt/anaconda3/envs/my_rdkit_env/bin/python ]]; then
    python_bin="/opt/anaconda3/envs/my_rdkit_env/bin/python"
else
    python_bin="python3"
fi

exec "$python_bin" "$repo_root/scripts/ingest_data.py" "$@"
