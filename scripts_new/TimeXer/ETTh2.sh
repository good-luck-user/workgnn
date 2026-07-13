#!/bin/bash
mkdir -p ./logs/LongForecasting
export CUDA_VISIBLE_DEVICES=0
extra_args=("$@")
run() { local p=$1 e=$2 dm=$3 df=$4 bs=$5; local log_file="logs/LongForecasting/TimeXer_ETTh2_96_${p}.log"; python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./data --data_path ETTh2.csv --model_id "ETTh2_96_${p}" --model TimeXer --data ETTh2 --features M --seq_len 96 --label_len 48 --pred_len "$p" --e_layers "$e" --factor 3 --enc_in 7 --dec_in 7 --c_out 7 --d_model "$dm" --d_ff "$df" --n_heads 8 --batch_size "$bs" --des Exp --itr 1 "${extra_args[@]}" >> "${log_file}" 2>&1; }
run 96 1 256 1024 16
run 192 1 256 1024 32
run 336 2 512 1024 4
run 720 2 256 1024 16
