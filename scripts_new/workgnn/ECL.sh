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
    --data_path electricity.csv \
    --model_id ECL_$seq_len'_'$pred_len \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len $pred_len \
    --e_layers 2 \
    --d_layers 1 \
    --factor 3 \
    --enc_in 321 \
    --dec_in 321 \
    --c_out 321 \
    --des 'Exp' \
    --learning_rate 0.001 \
    --batch_size 16 \
    --train_epochs 15 \
    --d_model 512 \
    --d_ff 512 \
    --itr 1 \
    --patch_len 32 \
    --dropout 0.3 \
    --use_patch_filters 1 \
    --use_frequency_filter 0 \
    --use_temporal_filter 0 \
    --num_freq_heads 2 \
    --filter_scale 0.02 \
    --sparsity_threshold 0.01 \
    --use_pcm_graph 1 \
    --pcm_strength 0.9 \
    --pcm_hard 0 \
    --pcm_patch_graph same_patch \
    --pcm_num_prototypes 8 \
    --pcm_prototype_tau 0.5 \
    --pcm_prototype_mix 1.0 \
    "$@" >> logs/LongForecasting/${model_name}_ECL_${seq_len}_${pred_len}.log
done

for pred_len in 192
do
    python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data \
    --data_path electricity.csv \
    --model_id ECL_$seq_len'_'$pred_len \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len $pred_len \
    --e_layers 2 \
    --d_layers 1 \
    --factor 3 \
    --enc_in 321 \
    --dec_in 321 \
    --c_out 321 \
    --des 'Exp' \
    --learning_rate 0.001 \
    --batch_size 16 \
    --train_epochs 15 \
    --d_model 512 \
    --d_ff 512 \
    --itr 1 \
    --patch_len 32 \
    --dropout 0.5 \
    --use_patch_filters 1 \
    --use_frequency_filter 1 \
    --use_temporal_filter 0 \
    --num_freq_heads 2 \
    --filter_scale 0.02 \
    --sparsity_threshold 0.01 \
    --use_pcm_graph 1 \
    --pcm_strength 0.9 \
    --pcm_hard 0 \
    --pcm_patch_graph same_patch \
    --pcm_num_prototypes 8 \
    --pcm_prototype_tau 0.5 \
    --pcm_prototype_mix 1.0 \
    "$@" >> logs/LongForecasting/${model_name}_ECL_${seq_len}_${pred_len}.log
done

for pred_len in 336
do
    python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data \
    --data_path electricity.csv \
    --model_id ECL_$seq_len'_'$pred_len \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len $pred_len \
    --e_layers 2 \
    --d_layers 1 \
    --factor 3 \
    --enc_in 321 \
    --dec_in 321 \
    --c_out 321 \
    --des 'Exp' \
    --learning_rate 0.001 \
    --batch_size 16 \
    --train_epochs 15 \
    --d_model 512 \
    --d_ff 512 \
    --itr 1 \
    --patch_len 48 \
    --dropout 0.4 \
    --use_patch_filters 1 \
    --use_frequency_filter 0 \
    --use_temporal_filter 0 \
    --num_freq_heads 2 \
    --filter_scale 0.02 \
    --sparsity_threshold 0.01 \
    --use_pcm_graph 1 \
    --pcm_strength 0.3 \
    --pcm_hard 0 \
    --pcm_patch_graph same_patch \
    --pcm_num_prototypes 8 \
    --pcm_prototype_tau 0.7 \
    --pcm_prototype_mix 1.0 \
    "$@" >> logs/LongForecasting/${model_name}_ECL_${seq_len}_${pred_len}.log
done

for pred_len in 720
do
    python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data \
    --data_path electricity.csv \
    --model_id ECL_$seq_len'_'$pred_len \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len $pred_len \
    --e_layers 2 \
    --d_layers 1 \
    --factor 3 \
    --enc_in 321 \
    --dec_in 321 \
    --c_out 321 \
    --des 'Exp' \
    --learning_rate 0.001 \
    --batch_size 16 \
    --train_epochs 15 \
    --d_model 512 \
    --d_ff 512 \
    --itr 1 \
    --patch_len 48 \
    --dropout 0.5 \
    --use_patch_filters 1 \
    --use_frequency_filter 0 \
    --use_temporal_filter 0 \
    --num_freq_heads 2 \
    --filter_scale 0.02 \
    --sparsity_threshold 0.01 \
    --use_pcm_graph 1 \
    --pcm_strength 0.5 \
    --pcm_hard 0 \
    --pcm_patch_graph same_patch \
    --pcm_num_prototypes 8 \
    --pcm_prototype_tau 0.7 \
    --pcm_prototype_mix 1.0 \
    "$@" >> logs/LongForecasting/${model_name}_ECL_${seq_len}_${pred_len}.log
done
