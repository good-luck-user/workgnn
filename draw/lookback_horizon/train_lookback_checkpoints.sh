#!/bin/bash
set -euo pipefail

# Train the checkpoint grid used by the look-back horizon sensitivity figure.
# The default grid contains 4 models x 2 datasets x 6 look-back horizons.

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../.." && pwd)"

gpu_id="${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}"
export CUDA_VISIBLE_DEVICES="${gpu_id}"

python_bin="${PYTHON_BIN:-python}"
pred_len="${PRED_LEN:-96}"
checkpoint_root="${CHECKPOINT_ROOT:-${script_dir}/checkpoints}"
log_root="${LOG_ROOT:-${script_dir}/logs}"
dry_run="${DRY_RUN:-0}"

read -r -a datasets <<< "${DATASETS:-ETTm1 ETTm2}"
read -r -a models <<< "${MODELS:-DUET iTransformer TimeFilter PPCG}"
read -r -a lookbacks <<< "${LOOKBACKS:-48 96 192 336 512 720}"
extra_args=("$@")

mkdir -p "${checkpoint_root}" "${log_root}"
cd "${repo_root}"

contains() {
    local expected=$1
    shift
    local item
    for item in "$@"; do
        [[ "${item}" == "${expected}" ]] && return 0
    done
    return 1
}

for dataset in "${datasets[@]}"; do
    if ! contains "${dataset}" ETTm1 ETTm2; then
        echo "Unsupported dataset: ${dataset}. Use ETTm1 and/or ETTm2." >&2
        exit 2
    fi
done

for model in "${models[@]}"; do
    if ! contains "${model}" DUET iTransformer TimeFilter PPCG; then
        echo "Unsupported model: ${model}." >&2
        exit 2
    fi
done

for seq_len in "${lookbacks[@]}"; do
    if [[ ! "${seq_len}" =~ ^[0-9]+$ ]] || (( seq_len < 1 )); then
        echo "Invalid look-back horizon: ${seq_len}." >&2
        exit 2
    fi
done

run_experiment() {
    local dataset=$1
    local model=$2
    local seq_len=$3
    shift 3

    local model_id="${dataset}_lookback_${seq_len}_${pred_len}"
    local log_dir="${log_root}/${model}"
    local log_file="${log_dir}/${model}_${dataset}_sl${seq_len}_pl${pred_len}.log"
    mkdir -p "${log_dir}"

    echo "Running ${model} ${dataset}: seq_len=${seq_len}, pred_len=${pred_len}"
    if [[ "${dry_run}" == "1" ]]; then
        printf '  %q' "${python_bin}" -u run.py \
            --task_name long_term_forecast \
            --is_training 1 \
            --root_path ./data \
            --data_path "${dataset}.csv" \
            --model_id "${model_id}" \
            --model "${model}" \
            --data "${dataset}" \
            --features M \
            --seq_len "${seq_len}" \
            --label_len 48 \
            --pred_len "${pred_len}" \
            --enc_in 7 \
            --dec_in 7 \
            --c_out 7 \
            --gpu 0 \
            --checkpoints "${checkpoint_root}" \
            "$@" "${extra_args[@]}"
        printf ' >> %q 2>&1\n' "${log_file}"
        return
    fi

    "${python_bin}" -u run.py \
        --task_name long_term_forecast \
        --is_training 1 \
        --root_path ./data \
        --data_path "${dataset}.csv" \
        --model_id "${model_id}" \
        --model "${model}" \
        --data "${dataset}" \
        --features M \
        --seq_len "${seq_len}" \
        --label_len 48 \
        --pred_len "${pred_len}" \
        --enc_in 7 \
        --dec_in 7 \
        --c_out 7 \
        --gpu 0 \
        --checkpoints "${checkpoint_root}" \
        "$@" "${extra_args[@]}" >> "${log_file}" 2>&1
}

run_duet() {
    local dataset=$1 seq_len=$2
    if [[ "${dataset}" == "ETTm1" ]]; then
        run_experiment "${dataset}" DUET "${seq_len}" \
            --d_model 512 --n_heads 8 --e_layers 2 --d_ff 512 \
            --factor 3 --dropout 0.1 --fc_dropout 0.2 \
            --hidden_size 256 --patch_len 48 --num_experts 6 --k 2 \
            --CI 1 --norm 1 --noisy_gating 1 --moving_avg 25 \
            --loss MAE --learning_rate 0.0005 --lradj type3 \
            --train_epochs 100 --patience 5 --batch_size 32 \
            --num_workers 1 --random_seed 2021 --des Lookback --itr 1
    else
        run_experiment "${dataset}" DUET "${seq_len}" \
            --d_model 128 --n_heads 1 --e_layers 1 --d_ff 512 \
            --factor 3 --dropout 0.2 --fc_dropout 0.2 \
            --hidden_size 512 --patch_len 48 --num_experts 4 --k 2 \
            --CI 1 --norm 1 --noisy_gating 1 --moving_avg 25 \
            --loss MAE --learning_rate 0.0005 --lradj type3 \
            --train_epochs 100 --patience 5 --batch_size 32 \
            --num_workers 1 --random_seed 2021 --des Lookback --itr 1
    fi
}

run_itransformer() {
    local dataset=$1 seq_len=$2
    run_experiment "${dataset}" iTransformer "${seq_len}" \
        --d_model 128 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 128 \
        --factor 1 --dropout 0.1 --class_strategy projection --use_norm 1 \
        --learning_rate 0.0001 --lradj type1 --train_epochs 10 \
        --patience 3 --batch_size 32 --num_workers 10 \
        --random_seed 2023 --des Lookback --itr 1
}

run_timefilter() {
    local dataset=$1 seq_len=$2
    if [[ "${dataset}" == "ETTm1" ]]; then
        (( seq_len % 8 == 0 )) || { echo "TimeFilter ETTm1 requires seq_len divisible by 8." >&2; return 2; }
        run_experiment "${dataset}" TimeFilter "${seq_len}" \
            --d_model 256 --n_heads 4 --e_layers 2 --d_layers 1 --d_ff 256 \
            --factor 3 --dropout 0.3 --top_p 0.0 --patch_len 8 \
            --learning_rate 0.0001 --train_epochs 10 --batch_size 32 \
            --des Lookback --itr 1
    else
        (( seq_len % 16 == 0 )) || { echo "TimeFilter ETTm2 requires seq_len divisible by 16." >&2; return 2; }
        run_experiment "${dataset}" TimeFilter "${seq_len}" \
            --d_model 128 --n_heads 4 --e_layers 2 --d_layers 1 --d_ff 128 \
            --factor 3 --dropout 0.6 --top_p 0.0 --patch_len 16 \
            --learning_rate 0.0001 --train_epochs 10 --batch_size 32 \
            --des Lookback --itr 1
    fi
}

run_ppcg() {
    local dataset=$1 seq_len=$2
    (( seq_len % 8 == 0 )) || { echo "PPCG requires seq_len divisible by 8." >&2; return 2; }
    if [[ "${dataset}" == "ETTm1" ]]; then
        run_experiment "${dataset}" PPCG "${seq_len}" \
            --d_model 256 --n_heads 4 --e_layers 2 --d_layers 1 --d_ff 256 \
            --factor 3 --dropout 0.5 --patch_len 8 \
            --use_patch_filters 1 --use_frequency_filter 0 --use_temporal_filter 1 \
            --num_freq_heads 2 --filter_scale 0.02 --sparsity_threshold 0.01 \
            --use_pcm_graph 1 --pcm_strength 0.5 --pcm_hard 0 \
            --pcm_patch_graph same_patch --pcm_num_prototypes 8 \
            --pcm_prototype_tau 0.7 --pcm_prototype_mix 1.0 \
            --learning_rate 0.0001 --train_epochs 20 --batch_size 64 \
            --des Lookback --itr 1
    else
        run_experiment "${dataset}" PPCG "${seq_len}" \
            --d_model 128 --n_heads 4 --e_layers 2 --d_layers 1 --d_ff 256 \
            --factor 3 --dropout 0.5 --patch_len 8 \
            --use_patch_filters 1 --use_frequency_filter 0 --use_temporal_filter 0 \
            --num_freq_heads 2 --filter_scale 0.02 --sparsity_threshold 0.01 \
            --use_pcm_graph 1 --pcm_strength 0.3 --pcm_hard 0 \
            --pcm_patch_graph same_patch --pcm_num_prototypes 8 \
            --pcm_prototype_tau 1.0 --pcm_prototype_mix 1.0 \
            --learning_rate 0.0001 --train_epochs 20 --batch_size 32 \
            --des Lookback --itr 1
    fi
}

for dataset in "${datasets[@]}"; do
    for model in "${models[@]}"; do
        for seq_len in "${lookbacks[@]}"; do
            case "${model}" in
                DUET) run_duet "${dataset}" "${seq_len}" ;;
                iTransformer) run_itransformer "${dataset}" "${seq_len}" ;;
                TimeFilter) run_timefilter "${dataset}" "${seq_len}" ;;
                PPCG) run_ppcg "${dataset}" "${seq_len}" ;;
            esac
        done
    done
done

echo "Finished. Checkpoints: ${checkpoint_root}"
echo "Logs: ${log_root}"
