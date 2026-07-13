#!/bin/bash
mkdir -p ./logs/LongForecasting
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
extra_args=("$@")
run() {
  local pred_len=$1 e_layers=$2 patch_len=$3 dropout=$4 alpha=$5 top_p=$6 d_model=$7
  local log_file="logs/LongForecasting/TimeFilter_ETTh2_96_${pred_len}.log"
  python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./data --data_path ETTh2.csv --model_id "ETTh2_96_${pred_len}" --model TimeFilter --data ETTh2 --features M --seq_len 96 --label_len 48 --pred_len "$pred_len" --e_layers "$e_layers" --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 --patch_len "$patch_len" --dropout "$dropout" --alpha "$alpha" --top_p "$top_p" --des Exp --learning_rate 0.0001 --batch_size 32 --train_epochs 10 --d_model "$d_model" --d_ff 256 --itr 1 "${extra_args[@]}" >> "${log_file}" 2>&1
}
run 96 1 4 0.8 0.1 0.0 128
run 192 1 4 0.6 0.8 0.5 128
run 336 2 8 0.7 0.4 0.0 256
run 720 2 8 0.3 0.9 0.0 256
