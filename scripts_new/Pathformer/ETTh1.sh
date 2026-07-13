#!/bin/bash
mkdir -p ./logs/LongForecasting
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
extra_args=("$@")
run() {
  local pred_len=$1 patches=$2 residual=$3 k=$4 batch_size=$5
  local log_file="logs/LongForecasting/PathFormer_ETTh1_96_${pred_len}.log"
  python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./data --data_path ETTh1.csv --model_id "ETTh1_96_${pred_len}" --model PathFormer --data ETTh1 --features M --seq_len 96 --label_len 48 --pred_len "$pred_len" --enc_in 7 --dec_in 7 --c_out 7 --patch_size_list $patches --num_nodes 7 --layer_nums 3 --batch_norm 0 --residual_connection "$residual" --k "$k" --d_model 4 --d_ff 64 --train_epochs 30 --patience 10 --lradj TST --itr 1 --batch_size "$batch_size" --learning_rate 0.0005 "${extra_args[@]}" >> "${log_file}" 2>&1
}
run 96 "16 12 8 32 12 8 6 4 8 6 4 2" 1 3 128
run 192 "16 12 8 32 12 8 6 4 8 6 4 2" 1 3 128
run 336 "16 12 8 32 12 8 6 16 8 6 4 16" 0 3 512
run 720 "16 12 8 32 12 8 6 4 8 6 4 2" 0 2 512
