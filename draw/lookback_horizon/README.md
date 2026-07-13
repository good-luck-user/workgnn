# Look-back Horizon Sensitivity

This folder evaluates WorkGNN checkpoints on ETTm1/ETTm2 and plots test MSE
against the true input length (`seq_len`). Traffic and Weather are rejected by
the script.

## Configure checkpoints

Edit `checkpoints.json`. Each experiment must provide:

- `dataset`: `ETTm1` or `ETTm2`
- `method`: legend label shared across panels
- `lookback`: the checkpoint's real `seq_len`
- `checkpoint`: checkpoint path, relative to this JSON file or absolute
- `args`: model arguments required to reconstruct the checkpoint

Keep `figure.pred_len` fixed so every point uses the same forecasting task.
The script checks `_sl..._` and `_pl..._` in checkpoint directory names when
those tags are available and rejects mismatches.

## Evaluate and draw

Run from any directory:

```bash
bash draw/lookback_horizon/plot.sh
```

Choose a GPU or force CPU:

```bash
bash draw/lookback_horizon/plot.sh --gpu 0
bash draw/lookback_horizon/plot.sh --cpu
bash draw/lookback_horizon/plot.sh --batch-size 128 --num-workers 0
```

Outputs are PNG (600 dpi) and SVG only. No PDF or CSV file is generated. Add
multiple checkpoints for each method and look-back value to obtain complete
curves. One checkpoint is one run; no error bars are shown unless
repeated-seed aggregation is added.

## Train the look-back checkpoint grid

The training launcher keeps `pred_len=96` fixed and trains DUET, iTransformer,
TimeFilter, and PPCG on ETTm1 and ETTm2 for look-back horizons 48, 96, 192,
336, 512, and 720:

```bash
GPU_ID=1 bash draw/lookback_horizon/train_lookback_checkpoints.sh
```

By default, checkpoints and file-only logs are stored inside this folder under
`checkpoints/` and `logs/`. The complete default grid contains 48 training
runs and is expected to take substantial time.

Run a smaller subset by setting environment variables:

```bash
GPU_ID=1 \
DATASETS="ETTm1" \
MODELS="TimeFilter PPCG" \
LOOKBACKS="48 96 192" \
bash draw/lookback_horizon/train_lookback_checkpoints.sh
```

`GPU_ID` is the physical GPU number. The script exposes only that device and
passes logical `--gpu 0` to `run.py`. The older
`CUDA_VISIBLE_DEVICES=1 bash ...` form remains supported as well.

Preview the generated commands without starting training:

```bash
DRY_RUN=1 DATASETS="ETTm2" MODELS="DUET" \
bash draw/lookback_horizon/train_lookback_checkpoints.sh
```

Additional `run.py` arguments are forwarded to every run. For example, a
short smoke test can override the epoch count:

```bash
DATASETS="ETTm1" MODELS="iTransformer" LOOKBACKS="48" \
bash draw/lookback_horizon/train_lookback_checkpoints.sh --train_epochs 1
```
