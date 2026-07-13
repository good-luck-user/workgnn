#!/bin/bash
mkdir -p ./logs/LongForecasting
export CUDA_VISIBLE_DEVICES=3
extra_args=("$@")
run() { local p=$1 e=$2; local log_file="logs/LongForecasting/TimeXer_Traffic_96_${p}.log"; python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./data --data_path traffic.csv --model_id "traffic_96_${p}" --model TimeXer --data custom --features M --seq_len 96 --label_len 48 --pred_len "$p" --e_layers "$e" --factor 3 --enc_in 862 --dec_in 862 --c_out 862 --d_model 512 --d_ff 512 --n_heads 8 --batch_size 16 --learning_rate 0.001 --des Exp --itr 1 "${extra_args[@]}" >> "${log_file}" 2>&1; }
run 96 3
run 192 3
run 336 2
run 720 2
