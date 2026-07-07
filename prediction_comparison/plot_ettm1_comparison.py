#!/usr/bin/env python3
"""Draw forecast comparison panels for TimeFilter-style experiments."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "prediction_comparison" / "configs" / "ettm1_pred96_best.json"


def setup_matplotlib():
    import os

    mpl_config = PROJECT_ROOT / "prediction_comparison" / ".mplconfig"
    mpl_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config))

    try:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib.patches import Ellipse
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is required for plotting. Install it with "
            "`pip install matplotlib` in the workgnn environment."
        ) from exc

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
    })
    return plt, Ellipse


@dataclass
class ForecastRun:
    label: str
    inputs: np.ndarray | None
    preds: np.ndarray
    trues: np.ndarray


def tag_to_number(value: str):
    if value == "None":
        return None
    normalized = value.replace("m", "-").replace("p", ".")
    if re.fullmatch(r"-?\d+", normalized):
        return int(normalized)
    return float(normalized)


def checkpoint_name_config(checkpoint: Path) -> dict:
    """Parse run arguments encoded by run.py into a small config override dict."""
    name = checkpoint.parent.name
    token_map = {
        "ft": ("features", str),
        "sl": ("seq_len", int),
        "ll": ("label_len", int),
        "pl": ("pred_len", int),
        "dm": ("d_model", int),
        "nh": ("n_heads", int),
        "el": ("e_layers", int),
        "dl": ("d_layers", int),
        "df": ("d_ff", int),
        "fc": ("factor", int),
        "eb": ("embed", str),
        "dt": ("distil", lambda x: x == "True"),
        "pa": ("patch_len", int),
        "pf": ("use_patch_filters", int),
        "ff": ("use_frequency_filter", tag_to_number),
        "tf": ("use_temporal_filter", tag_to_number),
        "pcm": ("use_pcm_graph", int),
        "ps": ("pcm_strength", tag_to_number),
        "pk": ("pcm_num_prototypes", int),
        "pt": ("pcm_prototype_tau", tag_to_number),
        "pm": ("pcm_prototype_mix", tag_to_number),
    }
    parsed = {}
    patch_graph_match = re.search(r"(?:^|_)pg(.+?)_pk", name)
    if patch_graph_match:
        parsed["pcm_patch_graph"] = patch_graph_match.group(1)
    for prefix, (field, caster) in token_map.items():
        match = re.search(rf"(?:^|_){prefix}([^_]+)", name)
        if match:
            parsed[field] = caster(match.group(1))
    return parsed


def normalize_project_path(path_value: str | Path | None) -> Path | None:
    if path_value is None:
        return None
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def command_options(command: str) -> tuple[list[str], dict[str, str | bool]]:
    tokens = shlex.split(command)
    run_index = next(
        (index for index, token in enumerate(tokens) if Path(token).name == "run.py"),
        -1,
    )
    run_args = tokens[run_index + 1:] if run_index >= 0 else tokens
    options: dict[str, str | bool] = {}
    index = 0
    while index < len(run_args):
        token = run_args[index]
        if not token.startswith("--"):
            index += 1
            continue
        key = token[2:].replace("-", "_")
        if index + 1 < len(run_args) and not run_args[index + 1].startswith("--"):
            options[key] = run_args[index + 1]
            index += 2
        else:
            options[key] = True
            index += 1
    return run_args, options


def replace_or_append_option(tokens: list[str], option: str, value: str) -> list[str]:
    updated = list(tokens)
    if option in updated:
        index = updated.index(option)
        if index + 1 < len(updated) and not updated[index + 1].startswith("--"):
            updated[index + 1] = value
        else:
            updated.insert(index + 1, value)
        return updated
    updated.extend([option, value])
    return updated


def load_search_best(search_result: Path) -> tuple[Path, dict, list[str], dict[str, str | bool]]:
    path = search_result.expanduser()
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    best_path = path if path.is_file() else path / "best_result.json"
    if not best_path.exists():
        raise FileNotFoundError(f"Cannot find best_result.json at {best_path}.")
    with best_path.open("r", encoding="utf-8") as handle:
        best = json.load(handle)
    if "command" not in best:
        raise ValueError(f"{best_path} does not contain a training command.")
    run_args, options = command_options(best["command"])
    return best_path, best, run_args, options


def load_plot_config(config_path: Path) -> dict[str, Any]:
    path = normalize_project_path(config_path)
    if path is None or not path.exists():
        raise FileNotFoundError(f"Cannot find plot config: {config_path}")
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return config


def config_to_arg_defaults(config: dict[str, Any]) -> dict[str, Any]:
    defaults = dict(config)
    result_runs = defaults.pop("result_runs", None)
    if result_runs is not None:
        converted = []
        for item in result_runs:
            if isinstance(item, str):
                converted.append(item)
            elif isinstance(item, dict) and {"label", "dir"} <= set(item):
                converted.append(f"{item['label']}={item['dir']}")
            else:
                raise ValueError(
                    "Each result_runs item must be either 'LABEL=DIR' or "
                    '{"label": "LABEL", "dir": "DIR"}.'
                )
        defaults["result_run"] = converted
    for key in ("checkpoint", "search_result", "output_dir", "root_path"):
        if key in defaults and defaults[key] is not None:
            defaults[key] = Path(defaults[key])
    return defaults


def coerce_command_value(name: str, value: str | bool):
    if value is True:
        return True
    int_fields = {
        "batch_size", "c_out", "d_ff", "d_layers", "d_model", "dec_in", "e_layers",
        "enc_in", "factor", "gpu", "itr", "label_len", "n_heads", "num_freq_heads",
        "patch_len", "pcm_hard", "pcm_num_prototypes", "pos", "pred_len", "seq_len",
        "train_epochs", "use_frequency_filter", "use_patch_filters",
        "use_pcm_graph", "use_temporal_filter",
    }
    float_fields = {
        "alpha", "dropout", "filter_scale", "learning_rate", "pcm_eval_threshold",
        "pcm_prototype_init_scale", "pcm_prototype_mix", "pcm_prototype_tau",
        "pcm_strength", "pcm_tau", "sparsity_threshold",
    }
    path_fields = {"checkpoints", "root_path"}
    bool_fields = {"distil", "inverse", "use_amp", "use_gpu", "use_multi_gpu"}
    if name in int_fields:
        return int(value)
    if name in float_fields:
        return float(value)
    if name in path_fields:
        return normalize_project_path(value)
    if name in bool_fields:
        return str(value).lower() in {"1", "true", "yes"}
    return value


def apply_search_options(args: argparse.Namespace, options: dict[str, str | bool]) -> None:
    supported = {
        "batch_size", "c_out", "checkpoints", "d_ff", "d_layers", "d_model",
        "alpha", "data", "data_path", "dec_in", "des", "dropout", "e_layers", "embed",
        "enc_in", "factor", "features", "filter_scale", "freq", "gpu", "itr",
        "label_len", "learning_rate", "model", "model_id", "n_heads",
        "num_freq_heads", "patch_len", "pcm_eval_threshold", "pcm_hard",
        "pcm_num_prototypes", "pcm_patch_graph", "pcm_prototype_init_scale",
        "pcm_prototype_mix", "pcm_prototype_tau", "pcm_strength", "pcm_tau",
        "pos", "pred_len", "root_path", "seq_len", "sparsity_threshold", "target",
        "task_name", "train_epochs", "use_frequency_filter", "use_patch_filters",
        "use_pcm_graph", "use_temporal_filter",
    }
    for key, value in options.items():
        if key in supported:
            setattr(args, key, coerce_command_value(key, value))


def find_checkpoint_for_command(options: dict[str, str | bool], fallback_dir: Path) -> Path:
    checkpoint_root = normalize_project_path(options.get("checkpoints")) or fallback_dir / "checkpoints"
    model_id = str(options.get("model_id", ""))
    des = str(options.get("des", ""))
    candidates = list(checkpoint_root.glob("*/checkpoint.pth"))
    if model_id:
        filtered = [path for path in candidates if model_id in path.parent.name]
        candidates = filtered or candidates
    if des:
        filtered = [path for path in candidates if des in path.parent.name]
        candidates = filtered or candidates
    if not candidates:
        raise FileNotFoundError(f"No checkpoint.pth found under {checkpoint_root}.")
    return sorted(candidates, key=lambda path: path.stat().st_mtime, reverse=True)[0]


def run_search_best_training(
    best_path: Path,
    run_args: list[str],
    options: dict[str, str | bool],
    python_executable: str | None,
) -> Path:
    search_name = best_path.parent.name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = PROJECT_ROOT / "prediction_comparison" / "runs" / search_name / timestamp
    checkpoint_root = run_root / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    model_id = f"{options.get('model_id', search_name)}_plot_{timestamp}"
    des = f"{options.get('des', 'search_best')}_plot"
    updated_args = replace_or_append_option(run_args, "--checkpoints", str(checkpoint_root))
    updated_args = replace_or_append_option(updated_args, "--model_id", model_id)
    updated_args = replace_or_append_option(updated_args, "--des", des)

    if python_executable is None:
        python_executable = sys.executable
    command = [python_executable, "-u", "run.py", *updated_args]
    print("running:", " ".join(shlex.quote(part) for part in command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    retrain_options = dict(options)
    retrain_options["checkpoints"] = str(checkpoint_root)
    retrain_options["model_id"] = str(model_id)
    retrain_options["des"] = str(des)
    return find_checkpoint_for_command(retrain_options, run_root)


def auto_checkpoint(project_root: Path, data: str, seq_len: int, pred_len: int) -> Path:
    checkpoint_root = project_root / "checkpoints"
    candidates = [
        path for path in checkpoint_root.glob("*/checkpoint.pth")
        if data in path.parent.name
        and "TimeFilter" in path.parent.name
        and f"sl{seq_len}" in path.parent.name
        and f"pl{pred_len}" in path.parent.name
    ]
    if not candidates:
        raise FileNotFoundError(
            "No matching checkpoint found. Pass --checkpoint explicitly, or "
            f"check {checkpoint_root} for a {data} sl{seq_len} pl{pred_len} run."
        )

    def score(path: Path):
        name = path.parent.name
        has_full_tag = all(token in name for token in ("_pa", "_pf", "_pcm"))
        has_pcm = "_pcm1_" in name
        return (has_full_tag, has_pcm, path.stat().st_mtime)

    return sorted(candidates, key=score, reverse=True)[0]


def build_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=None,
                            help="JSON config file. Command line options override config values.")
    config_args, remaining_argv = pre_parser.parse_known_args(argv)
    config_defaults = {}
    if config_args.config is not None:
        config_defaults = config_to_arg_defaults(load_plot_config(config_args.config))

    parser = argparse.ArgumentParser(
        description="Create publication-style prediction comparison panels.",
        parents=[pre_parser],
    )
    parser.add_argument("--checkpoint", type=str, default="auto",
                        help="TimeFilter checkpoint path. Use 'auto' to find a matching checkpoint.")
    parser.add_argument("--search-result", type=Path, default=None,
                        help="search_results run folder or best_result.json to use for best parameters.")
    parser.add_argument("--retrain-search-best", action="store_true",
                        help="Retrain once from search best parameters, then plot from the new checkpoint.")
    parser.add_argument("--train-python", type=str, default=None,
                        help="Python executable used by --retrain-search-best. Default: current interpreter.")
    parser.add_argument("--method-label", type=str, default="Ours",
                        help="Panel label for the checkpoint-generated run.")
    parser.add_argument("--result-run", action="append", default=[],
                        help="Optional baseline as LABEL=DIR containing pred.npy/true.npy/input.npy.")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "prediction_comparison" / "figures")
    parser.add_argument("--filename", type=str, default="prediction_comparison")
    parser.add_argument("--sample-index", type=int, default=None,
                        help="Test-set sample index to draw. Default: choose an informative window.")
    parser.add_argument("--auto-search", type=int, default=1024,
                        help="Number of test samples used by automatic sample selection.")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Maximum checkpoint samples to infer. Use 0 for the full test split.")
    parser.add_argument("--plot-feature", type=str, default="OT",
                        help="Feature name or zero-based channel index to draw, e.g. OT or 6.")
    parser.add_argument("--highlight", choices=["auto", "none"], default="none",
                        help="Use 'auto' only when red/green local-error circles are needed.")
    parser.add_argument("--show-split", action="store_true",
                        help="Draw a vertical line between input context and forecast horizon.")
    parser.add_argument("--no-box", action="store_true",
                        help="Hide top/right spines instead of using boxed axes.")
    parser.add_argument("--save-arrays", action="store_true",
                        help="Save input/pred/true arrays generated from the checkpoint.")
    parser.add_argument("--dpi", type=int, default=600)

    parser.add_argument("--data", type=str, default="ETTm1")
    parser.add_argument("--root-path", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--data-path", type=str, default="ETTm1.csv")
    parser.add_argument("--features", choices=["M", "S", "MS"], default="M")
    parser.add_argument("--target", type=str, default="OT")
    parser.add_argument("--freq", type=str, default="t")
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--label-len", type=int, default=48)
    parser.add_argument("--pred-len", type=int, default=96)
    parser.add_argument("--inverse", action="store_true",
                        help="Plot values in the original ETTm1 scale instead of normalized scale.")

    parser.add_argument("--enc-in", type=int, default=7)
    parser.add_argument("--dec-in", type=int, default=7)
    parser.add_argument("--c-out", type=int, default=7)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--e-layers", type=int, default=2)
    parser.add_argument("--d-layers", type=int, default=1)
    parser.add_argument("--d-ff", type=int, default=256)
    parser.add_argument("--factor", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--embed", type=str, default="timeF")
    parser.add_argument("--distil", type=bool, default=True)
    parser.add_argument("--pos", type=int, choices=[0, 1], default=1)
    parser.add_argument("--patch-len", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--use-patch-filters", type=int, default=1)
    parser.add_argument("--use-frequency-filter", type=int, choices=[0, 1], default=1)
    parser.add_argument("--use-temporal-filter", type=int, choices=[0, 1], default=1)
    parser.add_argument("--num-freq-heads", type=int, default=2)
    parser.add_argument("--filter-scale", type=float, default=0.02)
    parser.add_argument("--sparsity-threshold", type=float, default=0.01)
    parser.add_argument("--use-pcm-graph", type=int, choices=[0, 1], default=0)
    parser.add_argument("--pcm-strength", type=float, default=1.0)
    parser.add_argument("--pcm-tau", type=float, default=1.0)
    parser.add_argument("--pcm-hard", type=int, choices=[0, 1], default=1)
    parser.add_argument("--pcm-patch-graph", choices=["same_patch", "all_patches"], default="all_patches")
    parser.add_argument("--pcm-eval-threshold", type=float, default=0.0)
    parser.add_argument("--pcm-num-prototypes", type=int, default=0)
    parser.add_argument("--pcm-prototype-tau", type=float, default=1.0)
    parser.add_argument("--pcm-prototype-mix", type=float, default=1.0)
    parser.add_argument("--pcm-prototype-init-scale", type=float, default=0.02)

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto",
                        help="auto, cpu, cuda, or cuda:0.")

    if config_defaults:
        parser.set_defaults(**config_defaults)

    args = parser.parse_args(remaining_argv if config_args.config is not None else argv)
    args.config = config_args.config
    if args.search_result is not None:
        best_path, _best, run_args, options = load_search_best(args.search_result)
        apply_search_options(args, options)
        if args.retrain_search_best:
            args.checkpoint = run_search_best_training(
                best_path=best_path,
                run_args=run_args,
                options=options,
                python_executable=args.train_python,
            )
        elif args.checkpoint == "auto":
            args.checkpoint = find_checkpoint_for_command(options, best_path.parent)

    if args.checkpoint == "auto":
        args.checkpoint = auto_checkpoint(PROJECT_ROOT, args.data, args.seq_len, args.pred_len)
    else:
        args.checkpoint = Path(args.checkpoint).expanduser().resolve()

    if args.checkpoint:
        for key, value in checkpoint_name_config(Path(args.checkpoint)).items():
            setattr(args, key, value)

    if args.features in {"M", "MS"}:
        args.enc_in = args.dec_in = args.c_out = 7
    else:
        args.enc_in = args.dec_in = args.c_out = 1
    args.task_name = "long_term_forecast"
    args.seasonal_patterns = "Monthly"
    args.augmentation_ratio = 0
    args.num_workers = 0
    args.use_gpu = False
    args.use_multi_gpu = False
    args.output_dir = args.output_dir.resolve()
    if args.max_samples is None:
        args.max_samples = args.sample_index + 1 if args.sample_index is not None else args.auto_search
    elif args.max_samples <= 0:
        args.max_samples = None
    return args


def feature_columns(args: argparse.Namespace) -> list[str]:
    import pandas as pd

    df = pd.read_csv(args.root_path / args.data_path, nrows=1)
    if args.features in {"M", "MS"}:
        return [column for column in df.columns if column != "date"]
    return [args.target]


def feature_index(args: argparse.Namespace, columns: list[str]) -> int:
    value = str(args.plot_feature)
    if value.lstrip("-").isdigit():
        idx = int(value)
        if idx < 0:
            idx += len(columns)
        if 0 <= idx < len(columns):
            return idx
        raise ValueError(f"--plot-feature index {args.plot_feature} is outside 0..{len(columns)-1}.")
    if value not in columns:
        raise ValueError(f"--plot-feature {value!r} is not in available columns: {columns}.")
    return columns.index(value)


def inverse_transform_3d(dataset, array: np.ndarray) -> np.ndarray:
    original_shape = array.shape
    restored = dataset.inverse_transform(array.reshape(-1, original_shape[-1]))
    return restored.reshape(original_shape)


def clean_state_dict(state_dict):
    if all(key.startswith("module.") for key in state_dict.keys()):
        return {key[7:]: value for key, value in state_dict.items()}
    return state_dict


def generate_timefilter_run(args: argparse.Namespace) -> tuple[ForecastRun, list[str]]:
    import torch

    sys.path.insert(0, str(PROJECT_ROOT))
    from data_provider.data_factory import data_provider
    from models import TimeFilter

    columns = feature_columns(args)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    test_data, test_loader = data_provider(args, "test")
    model = TimeFilter.Model(args).float().to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(clean_state_dict(state))
    model.eval()

    inputs, preds, trues = [], [], []
    f_dim = -1 if args.features == "MS" else 0
    seen = 0
    with torch.no_grad():
        for batch_x, batch_y, _batch_x_mark, _batch_y_mark in test_loader:
            if args.max_samples is not None:
                remaining = args.max_samples - seen
                if remaining <= 0:
                    break
                if batch_x.shape[0] > remaining:
                    batch_x = batch_x[:remaining]
                    batch_y = batch_y[:remaining]
            seen += batch_x.shape[0]

            batch_x = batch_x.float().to(device)
            outputs, _ = model(batch_x, is_training=False)
            outputs = outputs[:, -args.pred_len:, :].detach().cpu().numpy()
            batch_y_np = batch_y[:, -args.pred_len:, :].detach().cpu().numpy()
            batch_x_np = batch_x.detach().cpu().numpy()

            if args.inverse:
                outputs = inverse_transform_3d(test_data, outputs)
                batch_y_np = inverse_transform_3d(test_data, batch_y_np)
                batch_x_np = inverse_transform_3d(test_data, batch_x_np)

            inputs.append(batch_x_np[:, :, f_dim:])
            preds.append(outputs[:, :, f_dim:])
            trues.append(batch_y_np[:, :, f_dim:])

    run = ForecastRun(
        label=args.method_label,
        inputs=np.concatenate(inputs, axis=0),
        preds=np.concatenate(preds, axis=0),
        trues=np.concatenate(trues, axis=0),
    )
    if args.features == "MS":
        columns = columns[-1:]
    return run, columns


def parse_labeled_path(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError("--result-run must be formatted as LABEL=DIR.")
    label, raw_path = spec.split("=", 1)
    label = label.strip()
    path = Path(raw_path).expanduser().resolve()
    if not label:
        raise ValueError("--result-run label cannot be empty.")
    return label, path


def load_result_run(spec: str) -> ForecastRun:
    label, folder = parse_labeled_path(spec)
    if not folder.exists():
        raise FileNotFoundError(folder)
    pred = np.load(folder / "pred.npy")
    true = np.load(folder / "true.npy")
    input_path = folder / "input.npy"
    inputs = np.load(input_path) if input_path.exists() else None
    return ForecastRun(label=label, inputs=inputs, preds=pred, trues=true)


def choose_sample(runs: list[ForecastRun], channel: int, requested: int | None, auto_search: int) -> int:
    n_samples = min(run.preds.shape[0] for run in runs)
    if requested is not None:
        if 0 <= requested < n_samples:
            return requested
        raise ValueError(f"--sample-index must be in 0..{n_samples - 1}.")

    n = min(n_samples, auto_search)
    ref = runs[0]
    true = ref.trues[:n, :, channel]
    pred = ref.preds[:n, :, channel]
    true_var = true.std(axis=1)
    err = np.abs(pred - true).mean(axis=1)
    score = true_var / (true_var.max() + 1e-8) + 0.35 * err / (err.max() + 1e-8)
    return int(np.argmax(score))


def local_error_positions(true: np.ndarray, pred: np.ndarray, seq_len: int) -> list[int]:
    error = np.abs(pred - true)
    if error.size == 0:
        return []
    first = int(np.argmax(error))
    positions = [first]
    min_gap = max(8, int(0.18 * error.size))
    masked = error.copy()
    start = max(0, first - min_gap)
    stop = min(error.size, first + min_gap + 1)
    masked[start:stop] = -np.inf
    if np.isfinite(masked).any():
        second = int(np.argmax(masked))
        if np.isfinite(masked[second]):
            positions.append(second)
    return [seq_len + pos for pos in positions]


def panel_letter(index: int) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    if index < len(alphabet):
        return alphabet[index]
    return f"{index + 1}"


def plot_comparison(
    runs: list[ForecastRun],
    sample_index: int,
    channel: int,
    output_base: Path,
    highlight: str,
    show_split: bool,
    boxed: bool,
    dpi: int,
) -> None:
    plt, Ellipse = setup_matplotlib()
    n_panels = len(runs)
    fig_width = max(3.2, 3.15 * n_panels)
    fig, axes = plt.subplots(
        1, n_panels, figsize=(fig_width, 2.35), squeeze=False, sharey=True
    )
    axes = axes[0]

    color_true = "#2F74B5"
    color_pred = "#F28E2B"
    colors_highlight = ["#D62728", "#7AA84F"]

    all_values = []
    for run in runs:
        history_source = run.inputs if run.inputs is not None else runs[0].inputs
        if history_source is None:
            history = np.full((runs[0].trues.shape[1],), np.nan)
        else:
            history = history_source[sample_index, :, channel]
        true = run.trues[sample_index, :, channel]
        pred = run.preds[sample_index, :, channel]
        all_values.extend([history, true, pred])
    finite_values = np.concatenate([v[np.isfinite(v)] for v in all_values if np.isfinite(v).any()])
    y_min, y_max = float(finite_values.min()), float(finite_values.max())
    y_pad = max((y_max - y_min) * 0.08, 1e-3)

    for index, (ax, run) in enumerate(zip(axes, runs)):
        history_source = run.inputs if run.inputs is not None else runs[0].inputs
        history = history_source[sample_index, :, channel] if history_source is not None else np.array([])
        true = run.trues[sample_index, :, channel]
        pred = run.preds[sample_index, :, channel]
        observed = np.concatenate([history, true])
        forecast = np.concatenate([history, pred])
        x = np.arange(observed.size)

        ax.plot(x, observed, color=color_true, lw=1.05, label="GroundTruth", zorder=2)
        ax.plot(x, forecast, color=color_pred, lw=1.05, label="Prediction", zorder=3)
        if show_split and history.size:
            ax.axvline(history.size - 0.5, color="#555555", lw=0.6, ls="--", alpha=0.8)

        if highlight == "auto" and history.size:
            x_positions = local_error_positions(true, pred, history.size)
            for h_idx, x_pos in enumerate(x_positions[:2]):
                pred_pos = x_pos - history.size
                y_mid = 0.5 * (true[pred_pos] + pred[pred_pos])
                ellipse = Ellipse(
                    (x_pos, y_mid),
                    width=max(10.0, 0.10 * true.size),
                    height=max((y_max - y_min) * 0.18, 1e-3),
                    edgecolor=colors_highlight[h_idx],
                    facecolor="none",
                    lw=1.0,
                    alpha=0.95,
                    zorder=5,
                )
                ax.add_patch(ellipse)

        ax.set_xlim(0, max(1, observed.size - 1))
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
        ax.tick_params(labelsize=6, length=2.5, pad=1.5)
        ax.legend(loc="upper right", fontsize=5.8, handlelength=1.8)
        ax.text(
            0.5,
            -0.24,
            f"({panel_letter(index)}) {run.label}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.5,
            fontweight="bold",
        )
        for side in ("left", "bottom", "right", "top"):
            ax.spines[side].set_visible(boxed or side in {"left", "bottom"})
            ax.spines[side].set_color("#777777")

    fig.tight_layout(w_pad=1.25, pad=0.55)
    fig.subplots_adjust(bottom=0.26)
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{output_base}.svg", bbox_inches="tight")
    fig.savefig(f"{output_base}.pdf", bbox_inches="tight")
    fig.savefig(f"{output_base}.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(f"{output_base}.tiff", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_arrays(run: ForecastRun, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if run.inputs is not None:
        np.save(folder / "input.npy", run.inputs)
    np.save(folder / "pred.npy", run.preds)
    np.save(folder / "true.npy", run.trues)


def main(argv: Iterable[str] | None = None) -> None:
    args = build_args(argv)
    generated_run, columns = generate_timefilter_run(args)
    runs = [generated_run]
    runs.extend(load_result_run(spec) for spec in args.result_run)
    channel = feature_index(args, columns)
    sample_index = choose_sample(runs, channel, args.sample_index, args.auto_search)
    output_base = args.output_dir / args.filename

    if args.save_arrays:
        save_arrays(generated_run, args.output_dir / "arrays" / args.method_label)

    plot_comparison(
        runs=runs,
        sample_index=sample_index,
        channel=channel,
        output_base=output_base,
        highlight=args.highlight,
        show_split=args.show_split,
        boxed=not args.no_box,
        dpi=args.dpi,
    )
    print(f"checkpoint: {args.checkpoint}")
    print(f"sample_index: {sample_index}")
    print(f"feature: {columns[channel]} (channel {channel})")
    print(f"saved: {output_base}.svg/.pdf/.png/.tiff")


if __name__ == "__main__":
    main()
