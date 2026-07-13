#!/usr/bin/env python3
"""Evaluate WorkGNN checkpoints and draw look-back horizon sensitivity curves."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_CONFIG = SCRIPT_DIR / "checkpoints.json"
ALLOWED_DATASETS = {"ETTm1", "ETTm2"}

METHOD_STYLE = {
    "PatchTST": ("#6D3A83", "s"),
    "DLinear": ("#B8C972", "^"),
    "SOFTS": ("#78B7A4", "o"),
    "iTransformer": ("#D8B365", "P"),
    "AutoHFormer": ("#4C78A8", "D"),
    "TimeXer": ("#8C6BB1", "v"),
    "TimeFilter": ("#9E2042", "*"),
    "PPCG": ("#9E2042", "*"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ETTm1/ETTm2 checkpoints and plot MSE versus look-back horizon."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "outputs")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=None, help="optional evaluation-only batch size")
    parser.add_argument("--formats", default="png,svg")
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def resolve_path(path: str | Path, base: Path) -> Path:
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def load_config(path: Path) -> tuple[dict, list[dict]]:
    if not path.exists():
        raise SystemExit(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    figure = config.get("figure", {})
    experiments = config.get("experiments", [])
    if not experiments:
        raise SystemExit("No experiments are configured in 'experiments'.")
    return figure, experiments


def base_run_args() -> dict:
    defaults_path = REPO_ROOT / "draw" / "forecast_visualization" / "plot_forecast.py"
    defaults = runpy.run_path(str(defaults_path))["RUN_DEFAULTS"]
    return dict(defaults)


def validate_entry(entry: dict, common_pred_len: int | None, config_dir: Path) -> tuple[dict, Path]:
    required = {"dataset", "method", "lookback", "checkpoint", "args"}
    missing = sorted(required - entry.keys())
    if missing:
        raise ValueError(f"Experiment is missing fields: {', '.join(missing)}")
    dataset = str(entry["dataset"])
    if dataset not in ALLOWED_DATASETS:
        raise ValueError(f"Only ETTm1 and ETTm2 are accepted, got {dataset!r}.")

    checkpoint = resolve_path(entry["checkpoint"], config_dir)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    args = base_run_args()
    args.update(entry["args"])
    lookback = int(entry["lookback"])
    args.update({
        "task_name": "long_term_forecast",
        "is_training": 0,
        "data": dataset,
        "data_path": f"{dataset}.csv",
        "features": "M",
        "enc_in": 7,
        "dec_in": 7,
        "c_out": 7,
        "seq_len": lookback,
        "use_gpu": torch.cuda.is_available(),
    })
    args["root_path"] = str(resolve_path(args.get("root_path", "./data"), REPO_ROOT))
    if common_pred_len is not None:
        configured_pred_len = int(args.get("pred_len", common_pred_len))
        if configured_pred_len != common_pred_len:
            raise ValueError(
                f"{dataset}/{entry['method']}/{lookback}: pred_len={configured_pred_len}, "
                f"expected the common pred_len={common_pred_len}."
            )
        args["pred_len"] = common_pred_len

    name = checkpoint.parent.name
    sl_match = re.search(r"_sl(\d+)_", name)
    pl_match = re.search(r"_pl(\d+)_", name)
    if sl_match and int(sl_match.group(1)) != lookback:
        raise ValueError(f"Checkpoint says sl={sl_match.group(1)}, but lookback={lookback}: {checkpoint}")
    if pl_match and int(pl_match.group(1)) != int(args["pred_len"]):
        raise ValueError(f"Checkpoint says pl={pl_match.group(1)}, but pred_len={args['pred_len']}: {checkpoint}")
    return args, checkpoint


def load_state_dict(model: torch.nn.Module, checkpoint: Path, device: torch.device) -> None:
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint object in {checkpoint}")
    try:
        model.load_state_dict(state)
    except RuntimeError:
        if state and all(key.startswith("module.") for key in state):
            model.load_state_dict({key[7:]: value for key, value in state.items()})
        else:
            raise


def evaluate_checkpoint(entry: dict, figure: dict, config_dir: Path, cli: argparse.Namespace) -> dict:
    common_pred_len = figure.get("pred_len")
    run_args, checkpoint = validate_entry(entry, common_pred_len, config_dir)
    run_args["gpu"] = cli.gpu
    run_args["use_gpu"] = bool(torch.cuda.is_available() and not cli.cpu)
    run_args["use_multi_gpu"] = False
    run_args["num_workers"] = cli.num_workers
    if cli.batch_size is not None:
        run_args["batch_size"] = cli.batch_size
    run_args = SimpleNamespace(**run_args)

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

    random.seed(run_args.random_seed)
    np.random.seed(run_args.random_seed)
    torch.manual_seed(run_args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(run_args.random_seed)

    previous_cwd = Path.cwd()
    os.chdir(REPO_ROOT)
    try:
        exp = Exp_Long_Term_Forecast(run_args)
        load_state_dict(exp.model, checkpoint, exp.device)
        _, loader = exp._get_data(flag="test")
        squared_error = 0.0
        absolute_error = 0.0
        count = 0
        exp.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, _ in loader:
                batch_x = batch_x.float().to(exp.device)
                batch_y = batch_y.float().to(exp.device)
                outputs, _ = exp._run_model(batch_x, batch_x_mark, is_training=False)
                f_dim = -1 if run_args.features == "MS" else 0
                outputs = outputs[:, -run_args.pred_len:, f_dim:]
                target = batch_y[:, -run_args.pred_len:, f_dim:]
                diff = outputs - target
                squared_error += diff.square().sum().item()
                absolute_error += diff.abs().sum().item()
                count += diff.numel()
    finally:
        os.chdir(previous_cwd)

    if count == 0:
        raise RuntimeError(f"Test loader produced no values for {entry['dataset']}/{entry['method']}.")
    return {
        "dataset": entry["dataset"],
        "method": entry["method"],
        "lookback": int(entry["lookback"]),
        "pred_len": int(run_args.pred_len),
        "mse": squared_error / count,
        "mae": absolute_error / count,
        "checkpoint": str(entry["checkpoint"]),
        "seed": int(run_args.random_seed),
    }


def style_for(method: str, index: int) -> tuple[str, str]:
    if method in METHOD_STYLE:
        return METHOD_STYLE[method]
    colors = mpl.colormaps["tab10"].colors
    markers = ("o", "s", "^", "D", "v", "P", "X")
    return colors[index % len(colors)], markers[index % len(markers)]


def draw(rows: list[dict], figure: dict, output_dir: Path, formats: str, dpi: int) -> list[Path]:
    datasets = [dataset for dataset in ("ETTm1", "ETTm2") if any(r["dataset"] == dataset for r in rows)]
    if not datasets:
        raise SystemExit("The source data contains neither ETTm1 nor ETTm2.")
    methods = list(dict.fromkeys(str(r["method"]) for r in rows))

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "font.size": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    })
    width = 3.5 if len(datasets) == 1 else 7.2
    fig, axes = plt.subplots(1, len(datasets), figsize=(width, 2.65), squeeze=False)
    axes = axes[0]

    for ax, dataset in zip(axes, datasets):
        dataset_rows = [r for r in rows if r["dataset"] == dataset]
        horizons = sorted({int(r["lookback"]) for r in dataset_rows})
        for method_index, method in enumerate(methods):
            points = sorted(
                (r for r in dataset_rows if r["method"] == method),
                key=lambda item: int(item["lookback"]),
            )
            if not points:
                continue
            color, marker = style_for(method, method_index)
            ax.plot(
                [p["lookback"] for p in points],
                [p["mse"] for p in points],
                color=color,
                marker=marker,
                markersize=4.6 if marker != "*" else 7.0,
                linewidth=1.35,
                label=method,
                markeredgewidth=0,
            )
        ax.set_title(dataset, fontsize=9, pad=5)
        ax.set_xlabel("Look-back horizon")
        ax.set_ylabel("MSE")
        ax.set_xticks(horizons)
        ax.grid(axis="both", linestyle="--", linewidth=0.45, alpha=0.35)
        ax.tick_params(direction="out", length=2.5, width=0.6)

    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=min(5, len(labels)))
    pred_lens = sorted({int(r["pred_len"]) for r in rows})
    subtitle = figure.get("subtitle") or f"Forecast horizon = {pred_lens[0]}" if len(pred_lens) == 1 else ""
    if subtitle:
        fig.text(0.5, 0.015, subtitle, ha="center", va="bottom", fontsize=7, color="#555555")
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.20, top=0.80, wspace=0.26)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / str(figure.get("filename", "lookback_horizon_ETTm1_ETTm2"))
    allowed = {"png", "svg"}
    saved = []
    for fmt in (part.strip().lower() for part in formats.split(",")):
        if not fmt:
            continue
        if fmt not in allowed:
            raise ValueError(f"Unsupported format {fmt!r}; choose from {sorted(allowed)}")
        path = stem.with_suffix("." + fmt)
        fig.savefig(path, dpi=dpi if fmt == "png" else None, bbox_inches="tight")
        saved.append(path)
    plt.close(fig)
    return saved


def main() -> int:
    cli = parse_args()
    config_path = cli.config.resolve()
    figure, experiments = load_config(config_path)
    rows = []
    for index, entry in enumerate(experiments, start=1):
        label = f"{entry.get('dataset')}/{entry.get('method')}/sl{entry.get('lookback')}"
        print(f"[{index}/{len(experiments)}] Evaluating {label}", flush=True)
        rows.append(evaluate_checkpoint(entry, figure, config_path.parent, cli))

    saved = draw(rows, figure, cli.output_dir.resolve(), cli.formats, cli.dpi)
    for path in saved:
        print(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
