#!/bin/bash
mkdir -p ./logs/LongForecasting
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
for pred_len in 96 192 336 720; do
  log_file="logs/LongForecasting/PathFormer_ETTm1_96_${pred_len}.log"
  python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./data --data_path ETTm1.csv --model_id "ETTm1_96_${pred_len}" --model PathFormer --data ETTm1 --features M --seq_len 96 --label_len 48 --pred_len "$pred_len" --enc_in 7 --dec_in 7 --c_out 7 --patch_size_list 16 12 8 4 12 8 6 4 8 6 2 12 --batch_norm 0 --residual_connection 1 --num_nodes 7 --layer_nums 3 --k 3 --d_model 8 --d_ff 64 --train_epochs 30 --patience 10 --lradj TST --itr 1 --batch_size 512 --learning_rate 0.0005 "$@" >> "${log_file}" 2>&1
done
