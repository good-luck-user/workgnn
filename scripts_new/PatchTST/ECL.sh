#!/bin/bash
mkdir -p ./logs/LongForecasting
export CUDA_VISIBLE_DEVICES=0
seq_len=336
for pred_len in 96 192 336 720; do
  log_file="logs/LongForecasting/PatchTST_ECL_${seq_len}_${pred_len}.log"
  python -u run.py --random_seed 2021 --task_name long_term_forecast --is_training 1 --root_path ./data --data_path electricity.csv --model_id "Electricity_${seq_len}_${pred_len}" --model PatchTST --data custom --features M --seq_len "$seq_len" --pred_len "$pred_len" --enc_in 321 --dec_in 321 --c_out 321 --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 --dropout 0.2 --fc_dropout 0.2 --head_dropout 0 --patch_len 16 --stride 8 --des Exp --train_epochs 100 --patience 10 --lradj TST --pct_start 0.2 --itr 1 --batch_size 32 --learning_rate 0.0001 "$@" >> "${log_file}" 2>&1
done
