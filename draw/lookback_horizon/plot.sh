#!/bin/bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python_bin="${PYTHON_BIN:-/opt/anaconda3/envs/wyk10/bin/python}"

"${python_bin}" "${script_dir}/draw_lookback.py" \
  --config "${script_dir}/checkpoints.json" \
  "$@"
