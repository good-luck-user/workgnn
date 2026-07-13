#!/bin/bash
mkdir -p ./logs/LongForecasting
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-5}"
extra_args=("$@")
run() {
  local seq_len=$1 pred_len=$2 patch_len=$3 dropout=$4 top_p=$5
  local log_file="logs/LongForecasting/TimeFilter_ECL_${seq_len}_${pred_len}.log"
  python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./data --data_path electricity.csv --model_id "ECL_${seq_len}_${pred_len}" --model TimeFilter --data custom --features M --seq_len "$seq_len" --label_len 48 --pred_len "$pred_len" --e_layers 2 --d_layers 1 --factor 3 --enc_in 321 --dec_in 321 --c_out 321 --patch_len "$patch_len" --des Exp --learning_rate 0.001 --batch_size 16 --train_epochs 15 --d_model 512 --d_ff 512 --dropout "$dropout" --top_p "$top_p" --itr 1 "${extra_args[@]}" >> "${log_file}" 2>&1
}
run 96 96 32 0.5 0.5
run 96 192 32 0.4 0.5
run 96 336 32 0.4 0.5
run 96 720 32 0.4 0.5
run 512 96 128 0.5 0.0
run 512 192 128 0.5 0.0
run 512 336 128 0.5 0.0
run 512 720 128 0.5 0.0
