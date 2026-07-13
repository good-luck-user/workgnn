#!/bin/bash
set -euo pipefail

CHECKPOINT_PATH="/lab/2025/wyk/mycode/workgnn/checkpoints/long_term_forecast_Electricity_autoregressive_AutoHFormer_custom_ftM_sl96_ll48_pl96_dm128_nh16_el3_dl1_df256_fc1_ebtimeF_dtTrue_ahf_hd64_ws32_gm0p5_dk128_dv128_bt0p1_adpowerLaw_as0p5_pa4_st8_test_0/checkpoint.pth"

python draw/forecast_visualization/plot_forecast.py \
  --mode ECL \
  --model_name AutoHFormer \
  --pred_len 96 \
  --checkpoint "${CHECKPOINT_PATH}" \
  --dump_from_checkpoint \
  --sample_index 10 \
  --variable_index -1 \
  --linewidth 0.9 \
  "$@"
