#!/bin/bash

set -e

gpu=${1:-0}
if [ "$#" -gt 0 ]; then
    shift
fi

export CUDA_VISIBLE_DEVICES="$gpu"

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
datasets=(ETTh1 ETTh2 ETTm1 ETTm2 ECL Traffic)

echo "Pathformer experiments will use GPU ${CUDA_VISIBLE_DEVICES}."

for dataset in "${datasets[@]}"; do
    echo "Running ${dataset}.sh"
    bash "${script_dir}/${dataset}.sh" "$@"
done

echo "All Pathformer experiments finished."
