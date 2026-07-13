#!/bin/bash
mkdir -p ./logs/LongForecasting
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
for pred_len in 96 192 336 720; do
  log_file="logs/LongForecasting/PathFormer_ECL_96_${pred_len}.log"
  python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./data --data_path electricity.csv --model_id "electricity_96_${pred_len}" --model PathFormer --data custom --features M --seq_len 96 --label_len 48 --pred_len "$pred_len" --enc_in 321 --dec_in 321 --c_out 321 --num_nodes 321 --layer_nums 3 --residual_connection 1 --k 2 --d_model 16 --d_ff 128 --patch_size_list 16 12 8 32 12 8 6 4 8 6 4 2 --train_epochs 50 --patience 10 --lradj TST --pct_start 0.2 --itr 1 --batch_size 16 --learning_rate 0.001 "$@" >> "${log_file}" 2>&1
done
