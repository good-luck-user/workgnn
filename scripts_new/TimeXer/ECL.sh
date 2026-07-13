#!/bin/bash
mkdir -p ./logs/LongForecasting
export CUDA_VISIBLE_DEVICES=2
extra_args=("$@")
run() { local p=$1 e=$2 dm=$3 df=$4 bs=$5; local log_file="logs/LongForecasting/TimeXer_ECL_96_${p}.log"; python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./data --data_path electricity.csv --model_id "ECL_96_${p}" --model TimeXer --data custom --features M --seq_len 96 --label_len 48 --pred_len "$p" --e_layers "$e" --factor 3 --enc_in 321 --dec_in 321 --c_out 321 --d_model "$dm" --d_ff "$df" --n_heads 8 --batch_size "$bs" --des Exp --itr 1 "${extra_args[@]}" >> "${log_file}" 2>&1; }
run 96 4 512 512 4
run 192 3 512 2048 4
run 336 4 512 2048 4
run 720 3 512 2048 4
