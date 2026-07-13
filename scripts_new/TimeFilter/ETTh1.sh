#!/bin/bash
mkdir -p ./logs/LongForecasting
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
extra_args=("$@")
run() {
  local pred_len=$1 d_ff=$2
  local log_file="logs/LongForecasting/TimeFilter_ETTh1_96_${pred_len}.log"
  python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./data --data_path ETTh1.csv --model_id "ETTh1_96_${pred_len}" --model TimeFilter --data ETTh1 --features M --seq_len 96 --label_len 48 --pred_len "$pred_len" --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 --dropout 0.8 --patch_len 2 --pos 0 --des Exp --learning_rate 0.0001 --batch_size 32 --train_epochs 10 --d_model 128 --d_ff "$d_ff" --itr 1 "${extra_args[@]}" >> "${log_file}" 2>&1
}
run 96 256
run 192 256
run 336 256
run 720 128
