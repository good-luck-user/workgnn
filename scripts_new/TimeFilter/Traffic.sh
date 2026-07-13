#!/bin/bash
mkdir -p ./logs/LongForecasting
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
extra_args=("$@")
run() {
  local seq_len=$1 pred_len=$2 patch_len=$3 dropout=$4
  local log_file="logs/LongForecasting/TimeFilter_Traffic_${seq_len}_${pred_len}.log"
  python -u run.py --task_name long_term_forecast --is_training 1 --root_path ./data --data_path traffic.csv --model_id "traffic_${seq_len}_${pred_len}" --model TimeFilter --data custom --features M --seq_len "$seq_len" --label_len 48 --pred_len "$pred_len" --e_layers 3 --d_layers 1 --factor 3 --enc_in 862 --dec_in 862 --c_out 862 --patch_len "$patch_len" --des Exp --d_model 512 --d_ff 2048 --dropout "$dropout" --top_p 0.5 --pos 0 --learning_rate 0.001 --batch_size 16 --train_epochs 30 --itr 1 "${extra_args[@]}" >> "${log_file}" 2>&1
}
run 96 96 96 0.3
run 96 192 96 0.3
run 96 336 96 0.3
run 96 720 96 0.3
