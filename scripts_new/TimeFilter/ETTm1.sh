#!/bin/bash
mkdir -p ./logs/LongForecasting
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
extra_args=("$@")
run() {
  local pred_len=$1 dropout=$2 patch_len=$3
  local log_file="logs/LongForecasting/TimeFilter_ETTm1_96_${pred_len}.log"
  python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./data --data_path ETTm1.csv --model_id "ETTm1_96_${pred_len}" --model TimeFilter --data ETTm1 --features M --seq_len 96 --label_len 48 --pred_len "$pred_len" --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 --dropout "$dropout" --top_p 0.0 --patch_len "$patch_len" --des Exp --learning_rate 0.0001 --batch_size 32 --train_epochs 10 --d_model 256 --d_ff 256 --itr 1 "${extra_args[@]}" >> "${log_file}" 2>&1
}
run 96 0.3 8
run 192 0.5 8
run 336 0.5 8
run 720 0.7 16
