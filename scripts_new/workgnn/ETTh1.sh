#!/bin/bash

if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi

export CUDA_VISIBLE_DEVICES=0

model_name=TimeFilter

seq_len=96

for pred_len in 96
do
    python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data \
    --data_path ETTh1.csv \
    --model_id ETTh1_$seq_len'_'$pred_len \
    --model $model_name \
    --data ETTh1 \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len $pred_len \
    --e_layers 2 \
    --d_layers 1 \
    --factor 3 \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --des 'Exp' \
    --learning_rate 0.0001 \
    --batch_size 32 \
    --train_epochs 10 \
    --d_model 128 \
    --d_ff 256 \
    --itr 1 \
    --pos 0 \
    --patch_len 2 \
    --dropout 0.3 \
    --use_patch_filters 1 \
    --use_frequency_filter 1 \
    --use_temporal_filter 0 \
    --num_freq_heads 2 \
    --filter_scale 0.01 \
    --sparsity_threshold 0.02 \
    --use_pcm_graph 1 \
    --pcm_strength 0.9 \
    --pcm_hard 0 \
    --pcm_patch_graph all_patches \
    --pcm_num_prototypes 4 \
    --pcm_prototype_tau 1.0 \
    --pcm_prototype_mix 1.0 \
    "$@" >> logs/LongForecasting/${model_name}_ETTh1_${seq_len}_${pred_len}.log
done

for pred_len in 192
do
    python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data \
    --data_path ETTh1.csv \
    --model_id ETTh1_$seq_len'_'$pred_len \
    --model $model_name \
    --data ETTh1 \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len $pred_len \
    --e_layers 2 \
    --d_layers 1 \
    --factor 3 \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --des 'Exp' \
    --learning_rate 0.0001 \
    --batch_size 32 \
    --train_epochs 10 \
    --d_model 128 \
    --d_ff 256 \
    --itr 1 \
    --pos 0 \
    --patch_len 2 \
    --dropout 0.3 \
    --use_patch_filters 1 \
    --use_frequency_filter 1 \
    --use_temporal_filter 0 \
    --num_freq_heads 2 \
    --filter_scale 0.01 \
    --sparsity_threshold 0.01 \
    --use_pcm_graph 1 \
    --pcm_strength 0.9 \
    --pcm_hard 0 \
    --pcm_patch_graph all_patches \
    --pcm_num_prototypes 2 \
    --pcm_prototype_tau 1.0 \
    --pcm_prototype_mix 0.75 \
    "$@" >> logs/LongForecasting/${model_name}_ETTh1_${seq_len}_${pred_len}.log
done

for pred_len in 336
do
    python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data \
    --data_path ETTh1.csv \
    --model_id ETTh1_$seq_len'_'$pred_len \
    --model $model_name \
    --data ETTh1 \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len $pred_len \
    --e_layers 2 \
    --d_layers 1 \
    --factor 3 \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --des 'Exp' \
    --learning_rate 0.0001 \
    --batch_size 32 \
    --train_epochs 10 \
    --d_model 128 \
    --d_ff 256 \
    --itr 1 \
    --pos 0 \
    --patch_len 2 \
    --dropout 0.3 \
    --use_patch_filters 1 \
    --use_frequency_filter 1 \
    --use_temporal_filter 0 \
    --num_freq_heads 2 \
    --filter_scale 0.02 \
    --sparsity_threshold 0.01 \
    --use_pcm_graph 1 \
    --pcm_strength 0.9 \
    --pcm_hard 0 \
    --pcm_patch_graph all_patches \
    --pcm_num_prototypes 2 \
    --pcm_prototype_tau 1.0 \
    --pcm_prototype_mix 1.0 \
    "$@" >> logs/LongForecasting/${model_name}_ETTh1_${seq_len}_${pred_len}.log
done

for pred_len in 720
do
    python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data \
    --data_path ETTh1.csv \
    --model_id ETTh1_$seq_len'_'$pred_len \
    --model $model_name \
    --data ETTh1 \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len $pred_len \
    --e_layers 2 \
    --d_layers 1 \
    --factor 3 \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --des 'Exp' \
    --learning_rate 0.0001 \
    --batch_size 32 \
    --train_epochs 10 \
    --d_model 128 \
    --d_ff 256 \
    --itr 1 \
    --pos 0 \
    --patch_len 2 \
    --dropout 0.3 \
    --use_patch_filters 1 \
    --use_frequency_filter 1 \
    --use_temporal_filter 0 \
    --num_freq_heads 2 \
    --filter_scale 0.02 \
    --sparsity_threshold 0.01 \
    --use_pcm_graph 1 \
    --pcm_strength 0.9 \
    --pcm_hard 0 \
    --pcm_patch_graph all_patches \
    --pcm_num_prototypes 8 \
    --pcm_prototype_tau 1.0 \
    --pcm_prototype_mix 1.0 \
    "$@" >> logs/LongForecasting/${model_name}_ETTh1_${seq_len}_${pred_len}.log
done
