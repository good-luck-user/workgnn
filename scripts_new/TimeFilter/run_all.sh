#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
for script in ECL ETTh1 ETTh2 ETTm1 ETTm2 Traffic; do
  bash "$(dirname "$0")/${script}.sh" "$@"
done
