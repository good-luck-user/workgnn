#!/bin/bash
set -o pipefail

mkdir -p ./logs/LongForecasting

export CUDA_VISIBLE_DEVICES=0

model_name=DUET
seq_len=96

for pred_len in 96 192 336 720
do
    log_file="logs/LongForecasting/${model_name}_ECL_${seq_len}_${pred_len}.log"
    python -u run.py \
        --task_name long_term_forecast \
        --is_training 1 \
        --root_path ./data \
        --data_path electricity.csv \
        --model_id ECL_${seq_len}_${pred_len} \
        --model $model_name \
        --data custom \
        --features M \
        --seq_len $seq_len \
        --label_len 48 \
        --pred_len $pred_len \
        --enc_in 321 \
        --dec_in 321 \
        --c_out 321 \
        --d_model 512 \
        --n_heads 1 \
        --e_layers 2 \
        --d_ff 1024 \
        --factor 3 \
        --dropout 0.5 \
        --fc_dropout 0 \
        --hidden_size 256 \
        --patch_len 48 \
        --num_experts 4 \
        --k 2 \
        --CI 1 \
        --norm 1 \
        --noisy_gating 1 \
        --moving_avg 25 \
        --loss MAE \
        --learning_rate 0.0005 \
        --lradj type3 \
        --train_epochs 100 \
        --patience 5 \
        --batch_size 32 \
        --num_workers 1 \
        --random_seed 2021 \
        --des 'Exp' \
        --itr 1 \
        "$@" >> "${log_file}" 2>&1
done
