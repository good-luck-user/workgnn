# WorkGNN Forecast Visualization

This folder draws compact forecast curves from WorkGNN checkpoints or saved
arrays. The default output formats are `png` and `svg` only.

## From A Checkpoint

Run from the `workgnn` directory:

```bash
python draw/forecast_visualization/plot_forecast.py \
  --model_name PPCG \
  --pred_len 96 \
  --data_path electricity.csv \
  --script scripts_new/PPCG/ECL.sh \
  --dump_from_checkpoint
```

The script reconstructs the setting name from the selected shell block and
loads:

```text
checkpoints/<setting>/checkpoint.pth
```

To inspect the resolved checkpoint without running inference:

```bash
python draw/forecast_visualization/plot_forecast.py \
  --model_name PPCG \
  --pred_len 192 \
  --data_path electricity.csv \
  --script scripts_new/PPCG/ECL.sh \
  --print_checkpoint
```

You can also pass a checkpoint directly:

```bash
python draw/forecast_visualization/plot_forecast.py \
  --model_name PPCG \
  --pred_len 96 \
  --data_path electricity.csv \
  --script scripts_new/PPCG/ECL.sh \
  --dump_from_checkpoint \
  --checkpoint checkpoints/YOUR_SETTING/checkpoint.pth
```

## From Saved Arrays

If `input.npy`, `pred.npy`, and `true.npy` already exist:

```bash
python draw/forecast_visualization/plot_forecast.py \
  --model_name AutoHFormer \
  --pred_len 96 \
  --data_path ETTm2.csv \
  --result_dir draw/forecast_visualization/arrays/AutoHFormer_ETTm2_pl96
```

## Common Switches

```bash
--model_name PPCG
--pred_len 192
--data_path electricity.csv
--sample_index 10
--variable_index -1
```

`--variable_index -1` means the last variable. For ECL, that is variable 320.

## Shortcut Scripts

```bash
bash draw/forecast_visualization/plot_ecl_ppcg.sh --pred_len 192 --sample_index 10
bash draw/forecast_visualization/plot_ecl_autohformer.sh --pred_len 96
bash draw/forecast_visualization/plot_ettm2_autohformer.sh --pred_len 336
```

Outputs are written to:

```text
draw/forecast_visualization/outputs/
```

Each run writes only:

```text
<model>_<dataset>_pl<pred_len>_s<sample>_v<variable>.png
<model>_<dataset>_pl<pred_len>_s<sample>_v<variable>.svg
```
