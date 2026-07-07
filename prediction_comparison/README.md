# Prediction Comparison Figure

This folder draws paper-style forecast comparison panels using the local
`TimeFilter` model code. It can reuse the best trial recorded in
`search_results/*/best_result.json`.

The plotting dependency is `matplotlib`; install it in the same environment as
the rest of `workgnn` if it is not already available.
If your default `python` is not the training environment, use the environment
Python directly, for example `/opt/anaconda3/envs/wyk10/bin/python`.

## ETTm1 pred96 best_result one-file workflow

The easiest workflow is to edit one config path and run one script.

Open `prediction_comparison/draw_from_config.py` and change only this line when
you want to use another config:

```python
CONFIG_PATH = PROJECT_ROOT / "prediction_comparison" / "configs" / "ettm1_pred96_best.json"
```

Then run from the `workgnn` directory:

```bash
/opt/anaconda3/envs/wyk10/bin/python prediction_comparison/draw_from_config.py
```

The default config uses:

```text
search_results/ETTm1_pred96_coordinate_20260618_133336/best_result.json
```

and saves figures to:

```text
prediction_comparison/figures_ettm1_pred96_best/
```

Important config fields in
`prediction_comparison/configs/ettm1_pred96_best.json`:

- `search_result`: folder containing `best_result.json`; the script reads the
  best parameters and finds the matching checkpoint automatically.
- `output_dir`: where `.svg/.pdf/.png/.tiff` files are saved.
- `filename`: output file prefix.
- `plot_feature`: feature name or channel index, for example `OT` or `6`.
- `sample_index`: set a fixed test sample, or use `null` for automatic sample
  selection.
- `auto_search`: how many test samples are scanned when `sample_index` is
  `null`.
- `highlight`: use `none` for a clean GroundTruth/Prediction comparison; use
  `auto` only if you want red/green error circles.
- `result_runs`: optional extra panels. Each item should have `label` and
  `dir`; `dir` must contain `pred.npy`, `true.npy`, and optionally `input.npy`.

Example extra panels:

```json
"result_runs": [
  {"label": "PatchTST", "dir": "/path/to/patchtst_results"},
  {"label": "DLinear", "dir": "/path/to/dlinear_results"}
]
```

## Default usage

Run from the `workgnn` directory:

```bash
python prediction_comparison/plot_ettm1_comparison.py
```

The script will:

- find a matching `TimeFilter` checkpoint;
- parse model parameters such as `patch_len`, `d_model`, `ff/tf`, and `pcm`
  from the checkpoint folder name or `best_result.json`;
- run inference on the test split with the same data loader used by training;
- choose an informative test window automatically from the first 1024 test
  samples;
- save `svg`, `pdf`, `png`, and `tiff` files under
  `prediction_comparison/figures/`.

## Common options

```bash
python prediction_comparison/plot_ettm1_comparison.py \
  --checkpoint checkpoints/YOUR_RUN/checkpoint.pth \
  --sample-index 300 \
  --plot-feature OT \
  --filename ettm1_case_300
```

Use original-scale values instead of normalized values:

```bash
python prediction_comparison/plot_ettm1_comparison.py --inverse
```

Save the generated arrays for reuse:

```bash
python prediction_comparison/plot_ettm1_comparison.py --save-arrays
```

By default, the script only infers the samples needed for the plotted case. Use
`--max-samples 0 --save-arrays` if you want arrays for the full test split.

## Use best parameters from search_results

Reuse the already trained best trial checkpoint from `search_results`:

```bash
/opt/anaconda3/envs/wyk10/bin/python prediction_comparison/plot_ettm1_comparison.py \
  --search-result search_results/ETTm1_pred96_coordinate_20260618_133336 \
  --filename ettm1_search_best
```

For a Fig. 4-style ETTm1 panel with `seq_len=96` and `pred_len=336`:

```bash
/opt/anaconda3/envs/wyk10/bin/python prediction_comparison/plot_ettm1_comparison.py \
  --search-result search_results/ETTm1_pred336_exhaustive_20260617_204146 \
  --filename ettm1_pred336_search_best_fig4 \
  --output-dir prediction_comparison/figures_ettm1_search_best
```

Retrain once from the `best_result.json` command, then plot from the new
checkpoint:

```bash
python prediction_comparison/plot_ettm1_comparison.py \
  --search-result search_results/ETTm1_pred96_coordinate_20260618_133336 \
  --retrain-search-best \
  --filename ettm1_search_best_retrain
```

The retrained checkpoint is saved under
`prediction_comparison/runs/<search_result_name>/`.

## Add baseline panels

If another method has `pred.npy`, `true.npy`, and optionally `input.npy`, add it
as another panel:

```bash
python prediction_comparison/plot_ettm1_comparison.py \
  --result-run PatchTST=/path/to/patchtst_results \
  --result-run DLinear=/path/to/dlinear_results
```

For the local ETTm1 `PaiFilter` arrays that are already present in this
workspace:

```bash
/opt/anaconda3/envs/wyk10/bin/python prediction_comparison/plot_ettm1_comparison.py \
  --search-result search_results/ETTm1_pred336_exhaustive_20260617_204146 \
  --result-run PaiFilter=/lab/2025/wyk/mycode/FilterNet/results/ETTm1_96_336_PaiFilter_ETTm1_sl96_pl336_embed128_hidden256_bs32_lr0.01_drop0_0 \
  --filename ettm1_pred336_search_best_with_paifilter \
  --output-dir prediction_comparison/figures_ettm1_search_best
```

Each array should follow the usual long-term forecasting shape:

- `input.npy`: `[num_samples, seq_len, channels]`
- `pred.npy`: `[num_samples, pred_len, channels]`
- `true.npy`: `[num_samples, pred_len, channels]`
