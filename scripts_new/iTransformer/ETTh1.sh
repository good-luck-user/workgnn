#!/bin/bash
set -o pipefail

mkdir -p ./logs/LongForecasting

export CUDA_VISIBLE_DEVICES=0

model_name=iTransformer
seq_len=96

for pred_len in 96 192
do
    log_file="logs/LongForecasting/${model_name}_ETTh1_${seq_len}_${pred_len}.log"
    python -u run.py \
        --is_training 1 \
        --root_path ./data \
        --data_path ETTh1.csv \
        --model_id ETTh1_${seq_len}_${pred_len} \
        --model $model_name \
        --data ETTh1 \
        --features M \
        --seq_len $seq_len \
        --pred_len $pred_len \
        --e_layers 2 \
        --enc_in 7 \
        --dec_in 7 \
        --c_out 7 \
        --des 'Exp' \
        --d_model 256 \
        --d_ff 256 \
        --itr 1 \
        --random_seed 2023 \
        --n_heads 8 \
        --num_workers 10 \
        --lradj type1 \
        "$@" >> "${log_file}" 2>&1
done

for pred_len in 336 720
do
    log_file="logs/LongForecasting/${model_name}_ETTh1_${seq_len}_${pred_len}.log"
    python -u run.py \
        --is_training 1 \
        --root_path ./data \
        --data_path ETTh1.csv \
        --model_id ETTh1_${seq_len}_${pred_len} \
        --model $model_name \
        --data ETTh1 \
        --features M \
        --seq_len $seq_len \
        --pred_len $pred_len \
        --e_layers 2 \
        --enc_in 7 \
        --dec_in 7 \
        --c_out 7 \
        --des 'Exp' \
        --d_model 512 \
        --d_ff 512 \
        --itr 1 \
        --random_seed 2023 \
        --n_heads 8 \
        --num_workers 10 \
        --lradj type1 \
        "$@" >> "${log_file}" 2>&1
done
