#!/usr/bin/env python3
"""Draw compact WorkGNN forecast traces from saved arrays or checkpoints."""

from __future__ import annotations

import argparse
import csv
import os
import re
import shlex
import sys
from argparse import Namespace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH_TO_SCRIPT = {
    "electricity.csv": "ECL.sh",
    "traffic.csv": "Traffic.sh",
    "ETTh1.csv": "ETTh1.sh",
    "ETTh2.csv": "ETTh2.sh",
    "ETTm1.csv": "ETTm1.sh",
    "ETTm2.csv": "ETTm2.sh",
    "weather.csv": "Weather.sh",
    "exchange_rate.csv": "Exchange.sh",
    "solar_AL.txt": "Solar.sh",
    "PEMS03.npz": "PEMS03.sh",
    "PEMS04.npz": "PEMS04.sh",
    "PEMS07.npz": "PEMS07.sh",
    "PEMS08.npz": "PEMS08.sh",
}

DATA_PATH_TO_DATASET = {
    "ETTh1.csv": "ETTh1",
    "ETTh2.csv": "ETTh2",
    "ETTm1.csv": "ETTm1",
    "ETTm2.csv": "ETTm2",
    "solar_AL.txt": "Solar",
    "PEMS03.npz": "PEMS",
    "PEMS04.npz": "PEMS",
    "PEMS07.npz": "PEMS",
    "PEMS08.npz": "PEMS",
}

DATA_PATH_TO_LABEL = {
    "electricity.csv": "ECL",
    "traffic.csv": "Traffic",
    "weather.csv": "Weather",
    "exchange_rate.csv": "Exchange",
    "solar_AL.txt": "Solar",
    "PEMS03.npz": "PEMS03",
    "PEMS04.npz": "PEMS04",
    "PEMS07.npz": "PEMS07",
    "PEMS08.npz": "PEMS08",
}

ARRAY_CANDIDATES = {
    "input": ("input.npy", "inputs.npy", "x.npy"),
    "pred": ("pred.npy", "preds.npy", "prediction.npy", "predictions.npy"),
    "true": ("true.npy", "trues.npy", "gt.npy", "ground_truth.npy"),
}

RUN_DEFAULTS = {
    "task_name": "long_term_forecast",
    "is_training": 0,
    "model_id": "test",
    "model": "PPCG",
    "random_seed": 2021,
    "data": "custom",
    "root_path": "./data",
    "data_path": "electricity.csv",
    "features": "M",
    "target": "OT",
    "freq": "h",
    "checkpoints": "./checkpoints/",
    "seq_len": 96,
    "label_len": 48,
    "pred_len": 96,
    "seasonal_patterns": "Monthly",
    "inverse": False,
    "mask_rate": 0.25,
    "anomaly_ratio": 0.25,
    "top_k": 5,
    "num_kernels": 6,
    "enc_in": 7,
    "dec_in": 7,
    "c_out": 7,
    "d_model": 512,
    "n_heads": 4,
    "e_layers": 2,
    "d_layers": 1,
    "d_ff": 2048,
    "moving_avg": 25,
    "factor": 1,
    "pos": 1,
    "distil": True,
    "dropout": 0.1,
    "embed": "timeF",
    "activation": "gelu",
    "output_attention": False,
    "channel_independence": 1,
    "decomp_method": "moving_avg",
    "use_norm": 1,
    "class_strategy": "projection",
    "down_sampling_layers": 0,
    "down_sampling_window": 1,
    "down_sampling_method": "avg",
    "window_size": 32,
    "gamma": 0.5,
    "d_k": None,
    "d_v": None,
    "hidden_dim": 64,
    "beta": 0.1,
    "attn_decay_type": "powerLaw",
    "attn_decay_scale": 0.5,
    "stride": 8,
    "fc_dropout": 0.2,
    "hidden_size": 256,
    "num_experts": 4,
    "noisy_gating": 1,
    "k": 1,
    "CI": 1,
    "norm": 1,
    "normalization": 1,
    "patch_len": 16,
    "alpha": 0.1,
    "use_patch_filters": 1,
    "use_frequency_filter": None,
    "use_temporal_filter": None,
    "num_freq_heads": 2,
    "filter_scale": 0.02,
    "sparsity_threshold": 0.01,
    "use_pcm_graph": 0,
    "pcm_strength": 1.0,
    "pcm_tau": 1.0,
    "pcm_hard": 1,
    "pcm_patch_graph": "all_patches",
    "pcm_eval_threshold": 0.0,
    "pcm_num_prototypes": 0,
    "pcm_prototype_tau": 1.0,
    "pcm_prototype_mix": 1.0,
    "pcm_prototype_init_scale": 0.02,
    "num_workers": 1,
    "itr": 1,
    "train_epochs": 10,
    "batch_size": 32,
    "patience": 3,
    "learning_rate": 0.0001,
    "des": "test",
    "loss": "MSE",
    "lradj": "cosine",
    "use_amp": False,
    "use_gpu": True,
    "gpu": 0,
    "use_multi_gpu": False,
    "devices": "0,1,2,3",
    "p_hidden_dims": [128, 128],
    "p_hidden_layers": 2,
    "use_dtw": False,
    "augmentation_ratio": 0,
    "seed": 2,
    "jitter": False,
    "scaling": False,
    "permutation": False,
    "randompermutation": False,
    "magwarp": False,
    "timewarp": False,
    "windowslice": False,
    "windowwarp": False,
    "rotation": False,
    "spawner": False,
    "dtwwarp": False,
    "shapedtwwarp": False,
    "wdba": False,
    "discdtw": False,
    "discsdtw": False,
    "extra_tag": "",
}

# Explicit plotting presets. Checkpoint paths are deliberately not parsed:
# --mode selects the dataset setup, while --model_name selects its architecture.
MODE_PRESETS = {
    "ECL": {
        "PPCG": {
            "model_id_template": "ECL_96_{pred_len}",
            "data": "custom", "data_path": "electricity.csv",
            "features": "M", "seq_len": 96, "label_len": 48,
            "enc_in": 321, "dec_in": 321, "c_out": 321,
            "d_model": 512, "n_heads": 4, "e_layers": 2, "d_layers": 1,
            "d_ff": 512, "factor": 3, "dropout": 0.3,
            "patch_len": 32, "use_patch_filters": 1,
            "use_frequency_filter": 0, "use_temporal_filter": 0,
            "num_freq_heads": 2, "filter_scale": 0.02,
            "sparsity_threshold": 0.01, "use_pcm_graph": 1,
            "pcm_strength": 0.9, "pcm_hard": 0,
            "pcm_patch_graph": "same_patch", "pcm_num_prototypes": 8,
            "pcm_prototype_tau": 0.5, "pcm_prototype_mix": 1.0,
            "batch_size": 16, "random_seed": 2021, "des": "Exp",
        },
        "iTransformer": {
            "model_id_template": "ECL_96_{pred_len}",
            "data": "custom", "data_path": "electricity.csv",
            "features": "M", "seq_len": 96, "label_len": 48,
            "enc_in": 321, "dec_in": 321, "c_out": 321,
            "d_model": 512, "n_heads": 6, "e_layers": 2, "d_layers": 1,
            "d_ff": 512, "factor": 1, "batch_size": 16,
            "random_seed": 2023, "num_workers": 10, "lradj": "type1",
            "des": "Exp",
        },
        "TimeXer": {
            "model_id_template": "ECL_96_{pred_len}",
            "data": "custom", "data_path": "electricity.csv",
            "features": "M", "seq_len": 96, "label_len": 48,
            "enc_in": 321, "dec_in": 321, "c_out": 321,
            "d_model": 512, "n_heads": 8, "e_layers": 4, "d_layers": 1,
            "d_ff": 512, "factor": 3, "dropout": 0.1,
            "patch_len": 16, "use_norm": 1, "batch_size": 4,
            "random_seed": 2021, "num_workers": 10, "lradj": "type1",
            "des": "Exp",
        },
        "AutoHFormer": {
            "model_id": "Electricity_autoregressive",
            "data": "custom", "data_path": "electricity.csv",
            "features": "M", "seq_len": 96, "label_len": 48,
            "enc_in": 321, "dec_in": 321, "c_out": 321,
            "d_model": 128, "n_heads": 16, "e_layers": 3, "d_layers": 1,
            "d_ff": 256, "dropout": 0.1, "hidden_dim": 64,
            "window_size": 32, "gamma": 0.5, "d_k": 128, "d_v": 128,
            "alpha": 0.1, "beta": 0.1, "attn_decay_type": "powerLaw",
            "attn_decay_scale": 0.5, "patch_len": 4, "stride": 8,
            "channel_independence": 0, "batch_size": 128,
            "random_seed": 2021, "des": "test",
        },
        "DUET": {
            "model_id_template": "ECL_96_{pred_len}",
            "data": "custom", "data_path": "electricity.csv",
            "features": "M", "seq_len": 96, "label_len": 48,
            "enc_in": 321, "dec_in": 321, "c_out": 321,
            "d_model": 512, "n_heads": 1, "e_layers": 2, "d_layers": 1,
            "d_ff": 1024, "factor": 3, "dropout": 0.5,
            "fc_dropout": 0.0, "hidden_size": 256, "patch_len": 48,
            "num_experts": 4, "k": 2, "CI": 1, "norm": 1,
            "noisy_gating": 1, "batch_size": 32, "random_seed": 2021,
            "num_workers": 1, "lradj": "type3", "des": "Exp",
        },
    },
}

INT_KEYS = {
    "is_training", "random_seed", "seq_len", "label_len", "pred_len",
    "top_k", "num_kernels", "enc_in", "dec_in", "c_out", "d_model",
    "n_heads", "e_layers", "d_layers", "d_ff", "moving_avg", "factor",
    "pos", "channel_independence", "use_norm", "down_sampling_layers",
    "down_sampling_window", "window_size", "d_k", "d_v", "hidden_dim",
    "stride", "hidden_size", "num_experts", "noisy_gating", "k", "CI",
    "norm", "normalization", "patch_len", "use_patch_filters",
    "use_frequency_filter", "use_temporal_filter", "num_freq_heads",
    "use_pcm_graph", "pcm_hard", "pcm_num_prototypes", "num_workers",
    "itr", "train_epochs", "batch_size", "patience", "gpu",
    "p_hidden_layers", "augmentation_ratio", "seed",
}

FLOAT_KEYS = {
    "mask_rate", "anomaly_ratio", "dropout", "gamma", "beta",
    "attn_decay_scale", "fc_dropout", "alpha", "filter_scale",
    "sparsity_threshold", "pcm_strength", "pcm_tau", "pcm_eval_threshold",
    "pcm_prototype_tau", "pcm_prototype_mix", "pcm_prototype_init_scale",
    "learning_rate",
}

BOOL_KEYS = {
    "inverse", "distil", "output_attention", "use_amp", "use_gpu",
    "use_multi_gpu", "use_dtw", "jitter", "scaling", "permutation",
    "randompermutation", "magwarp", "timewarp", "windowslice",
    "windowwarp", "rotation", "spawner", "dtwwarp", "shapedtwwarp",
    "wdba", "discdtw", "discsdtw",
}


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def convert_run_value(key: str, value):
    if value is None:
        return None
    if key == "p_hidden_dims":
        if isinstance(value, list):
            return [int(v) for v in value]
        return [int(v) for v in str(value).replace(",", " ").split()]
    if key in BOOL_KEYS:
        return parse_bool(value)
    if key in INT_KEYS:
        if str(value).lower() == "none":
            return None
        return int(value)
    if key in FLOAT_KEYS:
        return float(value)
    return value


def tag_value(value) -> str:
    return str(value).replace("-", "m").replace(".", "p")


def mode_setting_args(mode: Optional[str], model_name: str, pred_len: int) -> Dict[str, object]:
    if not mode:
        return {}

    mode_configs = MODE_PRESETS[mode]
    if model_name not in mode_configs:
        supported = ", ".join(sorted(mode_configs))
        raise ValueError(f"--mode {mode} does not define {model_name}. Supported models: {supported}")

    args = dict(mode_configs[model_name])
    model_id_template = args.pop("model_id_template", None)
    if model_id_template:
        args["model_id"] = model_id_template.format(pred_len=pred_len)
    return args


def dataset_label(data_path: str) -> str:
    name = Path(data_path).name
    return DATA_PATH_TO_LABEL.get(name, Path(name).stem)


def dataset_type(data_path: str) -> str:
    return DATA_PATH_TO_DATASET.get(Path(data_path).name, "custom")


def script_for(model_name: str, data_path: str, explicit_script: Optional[str]) -> Optional[Path]:
    if explicit_script:
        path = Path(explicit_script)
        return path if path.is_absolute() else REPO_ROOT / path
    script_name = DATA_PATH_TO_SCRIPT.get(Path(data_path).name)
    if not script_name:
        return None
    path = REPO_ROOT / "scripts_new" / model_name / script_name
    return path if path.exists() else None


def substitute_shell_vars(text: str, variables: Dict[str, str]) -> str:
    def repl(match):
        return variables.get(match.group(1), match.group(0))

    text = re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", repl, text)
    return re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)", repl, text)


def parse_run_args_from_tokens(tokens: Sequence[str]) -> Dict[str, object]:
    args: Dict[str, object] = {}
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if not token.startswith("--"):
            idx += 1
            continue
        key_value = token[2:]
        if "=" in key_value:
            key, value = key_value.split("=", 1)
            idx += 1
        else:
            key = key_value
            values: List[str] = []
            idx += 1
            while idx < len(tokens) and not tokens[idx].startswith("--"):
                values.append(tokens[idx])
                idx += 1
                if key != "p_hidden_dims":
                    break
            value = True if not values else (values if key == "p_hidden_dims" else values[0])
        key = key.replace("-", "_")
        args[key] = convert_run_value(key, value) if key in RUN_DEFAULTS else value
    return args


def clean_command_lines(lines: Sequence[str]) -> List[str]:
    cleaned = []
    for line in lines:
        text = line.strip()
        if text.endswith("\\"):
            text = text[:-1].strip()
        if text in {'"$@"', "'$@'", "$@"}:
            continue
        if ">>" in text:
            text = text.split(">>", 1)[0].strip()
        if text:
            cleaned.append(text)
    return cleaned


def expand_command_blocks(
    command_lines: Sequence[str],
    base_vars: Dict[str, str],
    loops: Sequence[Tuple[str, List[str]]],
) -> List[Dict[str, object]]:
    contexts = [dict(base_vars)]
    for loop_var, loop_values in loops:
        contexts = [
            {**context, loop_var: loop_value}
            for context in contexts
            for loop_value in loop_values
        ]

    blocks = []
    command = " ".join(clean_command_lines(command_lines))
    for context in contexts:
        expanded = substitute_shell_vars(command, context)
        tokens = shlex.split(expanded)
        blocks.append({
            "vars": dict(context),
            "tokens": tokens,
            "args": parse_run_args_from_tokens(tokens),
            "command": expanded,
        })
    return blocks


def parse_script_blocks(script_path: Path) -> List[Dict[str, object]]:
    if not script_path.exists():
        return []

    variables: Dict[str, str] = {}
    blocks: List[Dict[str, object]] = []
    collecting = False
    command_lines: List[str] = []
    command_vars: Dict[str, str] = {}
    command_loops: List[Tuple[str, List[str]]] = []
    loop_stack: List[Tuple[str, List[str]]] = []
    pending_loop: Optional[Tuple[str, List[str]]] = None
    assignment_re = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
    loop_re = re.compile(r"^for\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+(.+)$")

    for raw_line in script_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if collecting:
            command_lines.append(raw_line)
            if not raw_line.rstrip().endswith("\\"):
                blocks.extend(expand_command_blocks(command_lines, command_vars, command_loops))
                collecting = False
                command_lines = []
                command_vars = {}
                command_loops = []
            continue

        loop_match = loop_re.match(line)
        if loop_match:
            loop_var, loop_values = loop_match.groups()
            pending_loop = (loop_var, shlex.split(loop_values))
            continue
        if line == "do" and pending_loop:
            loop_stack.append(pending_loop)
            pending_loop = None
            continue
        if line == "done":
            if loop_stack:
                loop_stack.pop()
            continue

        match = assignment_re.match(line)
        if match:
            key, value = match.groups()
            try:
                pieces = shlex.split(value)
                variables[key] = pieces[0] if pieces else ""
            except ValueError:
                variables[key] = value.strip("'\"")
            continue

        if line.startswith("python ") or line.startswith("python3 "):
            collecting = True
            command_lines = [raw_line]
            command_vars = dict(variables)
            command_loops = list(loop_stack)
            if not raw_line.rstrip().endswith("\\"):
                blocks.extend(expand_command_blocks(command_lines, command_vars, command_loops))
                collecting = False
                command_lines = []
                command_vars = {}
                command_loops = []

    return blocks


def select_script_args(script_path: Optional[Path], pred_len: int) -> Dict[str, object]:
    if not script_path:
        return {}
    blocks = parse_script_blocks(script_path)
    if not blocks:
        return {}
    matches = [block for block in blocks if int(block["args"].get("pred_len", -1)) == pred_len]
    if not matches:
        available = ", ".join(str(block["args"].get("pred_len")) for block in blocks)
        raise SystemExit(f"No pred_len={pred_len} block found in {script_path}. Available: {available}")
    return dict(matches[0]["args"])


def count_channels(root_path: str, data_path: str) -> Optional[int]:
    path = Path(root_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path / data_path
    if not path.exists():
        return None
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            header = next(csv.reader(handle))
        return len(header) - 1 if header and header[0].lower() == "date" else len(header)
    if path.suffix.lower() == ".txt":
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            first = handle.readline().strip()
        return len(first.split(",")) if first else None
    if path.suffix.lower() == ".npz":
        data = np.load(path, allow_pickle=True)
        array = data["data"] if "data" in data else data[data.files[0]]
        return int(array.shape[1])
    return None


def apply_model_defaults(args: Dict[str, object], cli: argparse.Namespace) -> None:
    if args["model"] in {"AutoHFormer", "DUET"} and not cli.lradj:
        args["lradj"] = "type3"
    if args["model"] == "iTransformer":
        if not cli.lradj:
            args["lradj"] = "type1"
        if cli.random_seed is None and args.get("random_seed") == RUN_DEFAULTS["random_seed"]:
            args["random_seed"] = 2023
        if cli.n_heads is None and args.get("n_heads") == RUN_DEFAULTS["n_heads"]:
            args["n_heads"] = 8
        if cli.num_workers is None and args.get("num_workers") == RUN_DEFAULTS["num_workers"]:
            args["num_workers"] = 10


def build_run_args(cli: argparse.Namespace) -> Namespace:
    model_name = cli.model_name or RUN_DEFAULTS["model"]
    pred_len = cli.pred_len or RUN_DEFAULTS["pred_len"]
    mode_args = mode_setting_args(cli.mode, model_name, int(pred_len))
    data_path = cli.data_path or mode_args.get("data_path") or RUN_DEFAULTS["data_path"]

    script_path = script_for(model_name, data_path, cli.script) if cli.script else None
    script_args = select_script_args(script_path, int(pred_len))
    args: Dict[str, object] = dict(RUN_DEFAULTS)
    args.update(script_args)
    args.update(mode_args)

    args["model"] = model_name
    args["pred_len"] = pred_len
    args["data_path"] = data_path
    args["root_path"] = cli.root_path
    args["is_training"] = 0
    args["use_gpu"] = not cli.cpu
    args["gpu"] = cli.gpu
    if cli.data:
        args["data"] = cli.data
    elif "data" not in mode_args and "data" not in script_args:
        args["data"] = dataset_type(data_path)

    for key in [
        "features", "target", "seq_len", "label_len", "model_id", "des",
        "batch_size", "num_workers", "n_heads", "d_model", "e_layers",
        "d_layers", "d_ff", "factor", "dropout", "channel_independence",
        "hidden_dim", "window_size", "gamma", "d_k", "d_v", "alpha",
        "beta", "attn_decay_type", "attn_decay_scale", "patch_len",
        "stride", "lradj", "random_seed",
        "enc_in", "dec_in", "c_out",
    ]:
        value = getattr(cli, key)
        if value is not None:
            args[key] = value

    channel_count = count_channels(args["root_path"], args["data_path"])
    if channel_count and cli.auto_channels:
        args["enc_in"] = channel_count
        args["dec_in"] = channel_count
        args["c_out"] = 1 if args["features"] == "MS" else channel_count

    if not cli.model_id and "model_id" not in mode_args and args.get("data_path") != script_args.get("data_path"):
        args["model_id"] = f"{dataset_label(data_path)}_{args['seq_len']}_{args['pred_len']}"

    apply_model_defaults(args, cli)
    return Namespace(**args)


def setting_name(args: Namespace) -> str:
    if args.model == "AutoHFormer":
        method_tag = "ahf_hd{}_ws{}_gm{}_dk{}_dv{}_bt{}_ad{}_as{}_pa{}_st{}".format(
            args.hidden_dim, args.window_size, tag_value(args.gamma), args.d_k,
            args.d_v, tag_value(args.beta), args.attn_decay_type,
            tag_value(args.attn_decay_scale), args.patch_len, args.stride,
        )
    elif args.model == "iTransformer":
        method_tag = "itr_cs{}_un{}".format(args.class_strategy, args.use_norm)
    elif args.model == "TimeXer":
        method_tag = "tx_pa{}_un{}".format(args.patch_len, args.use_norm)
    elif args.model == "DUET":
        method_tag = "duet_ci{}_ne{}_k{}_pa{}_fd{}_hs{}_ng{}_nm{}".format(
            args.CI, args.num_experts, args.k, args.patch_len,
            tag_value(args.fc_dropout), args.hidden_size, args.noisy_gating,
            args.norm,
        )
    else:
        method_tag = "pa{}_pf{}_ff{}_tf{}_pcm{}_ps{}_pg{}_pk{}_pt{}_pm{}".format(
            args.patch_len, args.use_patch_filters, args.use_frequency_filter,
            args.use_temporal_filter, args.use_pcm_graph, tag_value(args.pcm_strength),
            args.pcm_patch_graph, args.pcm_num_prototypes,
            tag_value(args.pcm_prototype_tau), tag_value(args.pcm_prototype_mix),
        )

    return "{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}_{}".format(
        args.task_name, args.model_id, args.model, args.data, args.features,
        args.seq_len, args.label_len, args.pred_len, args.d_model, args.n_heads,
        args.e_layers, args.d_layers, args.d_ff, args.factor, args.embed,
        args.distil, method_tag, args.des, 0,
    )


def safe_name(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
    return text.strip("._") or "forecast"


def find_array_file(directory: Path, role: str) -> Optional[Path]:
    for name in ARRAY_CANDIDATES[role]:
        path = directory / name
        if path.exists():
            return path
    return None


def resolve_array_dir(cli: argparse.Namespace) -> Optional[Path]:
    if cli.result_dir:
        path = Path(cli.result_dir)
        return path if path.is_absolute() else REPO_ROOT / path
    root = Path(cli.results_root)
    root = root if root.is_absolute() else REPO_ROOT / root
    if not root.exists():
        return None
    data_label = dataset_label(cli.data_path)
    pred_tag = f"pl{cli.pred_len}"
    candidates = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        name = child.name
        if cli.model_name not in name:
            continue
        if pred_tag not in name and f"_{cli.pred_len}_" not in name:
            continue
        if data_label not in name and Path(cli.data_path).stem not in name:
            continue
        if find_array_file(child, "pred") and find_array_file(child, "true"):
            candidates.append(child)
    return sorted(candidates)[-1] if candidates else None


def load_arrays(cli: argparse.Namespace) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray, Path]:
    if cli.pred_npy and cli.true_npy:
        pred_path = Path(cli.pred_npy)
        true_path = Path(cli.true_npy)
        input_path = Path(cli.input_npy) if cli.input_npy else None
        base = pred_path.parent
    else:
        base = resolve_array_dir(cli)
        if base is None:
            raise SystemExit(
                "No forecast arrays found. Pass --result_dir containing pred.npy/true.npy "
                "or add --dump_from_checkpoint to generate arrays from a checkpoint."
            )
        pred_path = find_array_file(base, "pred")
        true_path = find_array_file(base, "true")
        input_path = find_array_file(base, "input")

    if pred_path is None or true_path is None:
        raise SystemExit(f"Missing pred/true array files in {base}")

    inputs = np.load(input_path) if input_path and input_path.exists() else None
    preds = np.load(pred_path)
    trues = np.load(true_path)
    return inputs, preds, trues, base


def normalize_3d(array: np.ndarray, role: str) -> np.ndarray:
    if array.ndim == 1:
        return array.reshape(1, -1, 1)
    if array.ndim == 2:
        return array.reshape(1, array.shape[0], array.shape[1])
    if array.ndim == 3:
        return array
    raise ValueError(f"{role} must be 1D, 2D, or 3D, got shape={array.shape}")


def variable_to_index(variable_index: int, channels: int) -> int:
    index = channels - 1 if variable_index < 0 else variable_index
    if index < 0 or index >= channels:
        raise SystemExit(f"variable_index={variable_index} is out of range for {channels} channels")
    return index


def plot_forecast(
    cli: argparse.Namespace,
    inputs: Optional[np.ndarray],
    preds: np.ndarray,
    trues: np.ndarray,
) -> List[Path]:
    try:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "matplotlib is required for plotting. Install the project requirements first: "
            "pip install -r requirements.txt"
        ) from exc

    mpl.rcParams.update({
        "font.family": cli.font_family,
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "svg.fonttype": "none",
        "font.size": cli.font_size,
        "figure.facecolor": "white",
        "axes.facecolor": "#EAEAF2",
        "axes.edgecolor": "#EAEAF2",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "white",
        "grid.linewidth": 0.9,
        "legend.frameon": False,
    })

    preds = normalize_3d(preds, "pred")
    trues = normalize_3d(trues, "true")
    inputs = normalize_3d(inputs, "input") if inputs is not None else None

    sample = cli.sample_index
    if sample < 0 or sample >= preds.shape[0] or sample >= trues.shape[0]:
        raise SystemExit(f"sample_index={sample} is out of range for {min(preds.shape[0], trues.shape[0])} samples")

    channels = min(preds.shape[-1], trues.shape[-1])
    if inputs is not None:
        channels = min(channels, inputs.shape[-1])
    var_idx = variable_to_index(cli.variable_index, channels)

    pred = preds[sample, :, var_idx].astype(float)
    true = trues[sample, :, var_idx].astype(float)
    context = inputs[sample, :, var_idx].astype(float) if inputs is not None else np.array([], dtype=float)
    if cli.context_len is not None and context.size:
        context = context[:0] if cli.context_len <= 0 else context[-cli.context_len :]

    x_context = np.arange(context.size)
    x_future = np.arange(context.size, context.size + pred.size)
    x_all = np.concatenate([x_context, x_future])
    true_all = np.concatenate([context, true]) if context.size else true
    pred_all = np.concatenate([context, pred]) if context.size else pred

    fig, ax = plt.subplots(figsize=(cli.figure_width, cli.figure_height))
    # CLI widths are scaled for visible strokes in high-DPI raster exports.
    line_width = cli.linewidth * 2.0
    ax.plot(x_all, true_all, color=cli.true_color, linewidth=line_width,
            label=cli.true_label, zorder=2)
    ax.plot(x_all, pred_all, color=cli.pred_color, linewidth=line_width,
            label=cli.pred_label, zorder=3)
    if cli.show_split and context.size:
        ax.axvline(context.size - 0.5, color="0.7", linewidth=0.6, linestyle="--", zorder=0)
    ax.set_xlim(0, max(1, len(x_all) - 1))
    ax.tick_params(axis="both", labelsize=cli.tick_size, length=0, width=0, pad=2,
                   colors="#666666")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.margins(x=0.015, y=0.06)
    if cli.show_legend:
        ax.legend(loc="upper right", fontsize=max(cli.font_size - 2, 6),
                  handlelength=1.8, handletextpad=0.4, labelspacing=0.2,
                  borderaxespad=0.35)
    if cli.title:
        ax.set_title(cli.title, fontsize=cli.font_size, pad=2)
    fig.tight_layout(pad=0.45)

    out_dir = Path(cli.out_dir)
    out_dir = out_dir if out_dir.is_absolute() else REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = cli.save_prefix or f"{cli.model_name}_{dataset_label(cli.data_path)}_pl{cli.pred_len}_s{sample}_v{var_idx}"
    stem = out_dir / safe_name(prefix)

    saved: List[Path] = []
    allowed_formats = {"png", "svg"}
    for fmt in cli.formats.split(","):
        fmt = fmt.strip().lower()
        if not fmt:
            continue
        if fmt not in allowed_formats:
            allowed = ", ".join(sorted(allowed_formats))
            raise SystemExit(f"Unsupported format '{fmt}'. This tool only writes: {allowed}")
        path = stem.with_suffix("." + fmt)
        dpi = cli.dpi if fmt in {"png", "tif", "tiff", "jpg", "jpeg"} else None
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
        saved.append(path)
    plt.close(fig)
    return saved


def resolve_checkpoint(cli: argparse.Namespace, run_args: Namespace) -> Path:
    if cli.checkpoint:
        path = Path(cli.checkpoint)
        return path if path.is_absolute() else REPO_ROOT / path
    if cli.checkpoint_dir:
        path = Path(cli.checkpoint_dir)
        path = path if path.is_absolute() else REPO_ROOT / path
        return path / "checkpoint.pth" if path.is_dir() else path
    return REPO_ROOT / "checkpoints" / setting_name(run_args) / "checkpoint.pth"


def load_state_dict_flex(model, state_dict) -> None:
    original_error = None
    try:
        model.load_state_dict(state_dict)
        return
    except RuntimeError as err:
        original_error = err

    keys = list(state_dict.keys())
    if keys and all(key.startswith("module.") for key in keys):
        model.load_state_dict({key[len("module."):]: value for key, value in state_dict.items()})
        return

    target_keys = list(model.state_dict().keys())
    if target_keys and all(key.startswith("module.") for key in target_keys):
        model.load_state_dict({"module." + key: value for key, value in state_dict.items()})
        return

    raise original_error


def dump_from_checkpoint(cli: argparse.Namespace, run_args: Namespace) -> Path:
    import random
    import torch

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    os.chdir(REPO_ROOT)

    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

    random.seed(run_args.random_seed)
    np.random.seed(run_args.random_seed)
    torch.manual_seed(run_args.random_seed)
    run_args.use_gpu = torch.cuda.is_available() and bool(run_args.use_gpu)

    checkpoint_path = resolve_checkpoint(cli, run_args)
    if not checkpoint_path.exists():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")
    print(f"Using checkpoint: {checkpoint_path}")

    exp = Exp_Long_Term_Forecast(run_args)
    state = torch.load(checkpoint_path, map_location=exp.device)
    load_state_dict_flex(exp.model, state)
    test_data, test_loader = exp._get_data(flag="test")

    inputs: List[np.ndarray] = []
    preds: List[np.ndarray] = []
    trues: List[np.ndarray] = []
    needed = max(cli.max_samples, cli.sample_index + 1)

    exp.model.eval()
    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark in test_loader:
            batch_x = batch_x.float().to(exp.device)
            batch_y = batch_y.float().to(exp.device)
            outputs, _ = exp._run_model(batch_x, batch_x_mark, is_training=False)

            f_dim = -1 if run_args.features == "MS" else 0
            outputs = outputs[:, -run_args.pred_len:, :]
            batch_y = batch_y[:, -run_args.pred_len:, :].to(exp.device)
            outputs = outputs.detach().cpu().numpy()
            batch_y_np = batch_y.detach().cpu().numpy()
            batch_x_np = batch_x.detach().cpu().numpy()

            if getattr(test_data, "scale", False) and run_args.inverse:
                shape = outputs.shape
                outputs = test_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                batch_y_np = test_data.inverse_transform(batch_y_np.squeeze(0)).reshape(shape)

            inputs.append(batch_x_np[:, :, f_dim:])
            preds.append(outputs[:, :, f_dim:])
            trues.append(batch_y_np[:, :, f_dim:])

            if sum(item.shape[0] for item in preds) >= needed:
                break

    array_dir = Path(cli.array_out_dir)
    array_dir = array_dir if array_dir.is_absolute() else REPO_ROOT / array_dir
    array_dir = array_dir / safe_name(f"{run_args.model}_{dataset_label(run_args.data_path)}_pl{run_args.pred_len}")
    array_dir.mkdir(parents=True, exist_ok=True)

    np.save(array_dir / "input.npy", np.concatenate(inputs, axis=0))
    np.save(array_dir / "pred.npy", np.concatenate(preds, axis=0))
    np.save(array_dir / "true.npy", np.concatenate(trues, axis=0))
    return array_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw WorkGNN forecast traces with switchable model/data/pred_len.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--mode", type=str.upper, choices=sorted(MODE_PRESETS), default=None,
                        help="Explicit dataset/model preset. Checkpoint names are never parsed.")
    parser.add_argument("--pred_len", type=int, default=None)
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--root_path", default="./data")
    parser.add_argument("--script", default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--features", default="M", choices=["M", "S", "MS"])
    parser.add_argument("--target", default="OT")
    parser.add_argument("--seq_len", type=int, default=None)
    parser.add_argument("--label_len", type=int, default=None)
    parser.add_argument("--model_id", default=None)
    parser.add_argument("--des", default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--n_heads", type=int, default=None)
    parser.add_argument("--d_model", type=int, default=None)
    parser.add_argument("--e_layers", type=int, default=None)
    parser.add_argument("--d_layers", type=int, default=None)
    parser.add_argument("--d_ff", type=int, default=None)
    parser.add_argument("--factor", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--channel_independence", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--window_size", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--d_k", type=int, default=None)
    parser.add_argument("--d_v", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--attn_decay_type", default=None)
    parser.add_argument("--attn_decay_scale", type=float, default=None)
    parser.add_argument("--patch_len", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--lradj", default=None)
    parser.add_argument("--random_seed", type=int, default=None)
    parser.add_argument("--enc_in", type=int, default=None)
    parser.add_argument("--dec_in", type=int, default=None)
    parser.add_argument("--c_out", type=int, default=None)
    parser.add_argument("--no_auto_channels", dest="auto_channels", action="store_false")
    parser.set_defaults(auto_channels=True)

    parser.add_argument("--result_dir", default=None)
    parser.add_argument("--results_root", default="./results")
    parser.add_argument("--input_npy", default=None)
    parser.add_argument("--pred_npy", default=None)
    parser.add_argument("--true_npy", default=None)
    parser.add_argument("--dump_from_checkpoint", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--array_out_dir", default="./draw/forecast_visualization/arrays")
    parser.add_argument("--max_samples", type=int, default=64)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)

    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--variable_index", type=int, default=-1)
    parser.add_argument("--context_len", type=int, default=None)
    parser.add_argument("--out_dir", default="./draw/forecast_visualization/outputs")
    parser.add_argument("--save_prefix", default=None)
    parser.add_argument("--formats", default="png,svg", help="Comma-separated formats; only png and svg are supported.")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--figure_width", type=float, default=4.0)
    parser.add_argument("--figure_height", type=float, default=3.0)
    parser.add_argument("--font_family", default="sans-serif", choices=["serif", "sans-serif"])
    parser.add_argument("--font_size", type=float, default=8.0)
    parser.add_argument("--tick_size", type=float, default=7.0)
    parser.add_argument("--linewidth", type=float, default=0.55)
    parser.add_argument("--true_color", default="#e74c3c")
    parser.add_argument("--pred_color", default="#1f77b4")
    parser.add_argument("--true_label", default="GroundTruth")
    parser.add_argument("--pred_label", default="Prediction")
    parser.add_argument("--show_legend", dest="show_legend", action="store_true")
    parser.add_argument("--hide_legend", dest="show_legend", action="store_false")
    parser.set_defaults(show_legend=True)
    parser.add_argument("--show_split", action="store_true")
    parser.add_argument("--title", default=None)
    parser.add_argument("--print_setting", action="store_true")
    parser.add_argument("--print_checkpoint", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = build_parser().parse_args(argv)
    run_args = build_run_args(cli)
    cli.model_name = run_args.model
    cli.pred_len = run_args.pred_len
    cli.data_path = run_args.data_path

    if cli.print_setting:
        print(setting_name(run_args))
        return 0
    if cli.print_checkpoint:
        print(resolve_checkpoint(cli, run_args))
        return 0

    if cli.dump_from_checkpoint:
        cli.result_dir = str(dump_from_checkpoint(cli, run_args))

    inputs, preds, trues, array_source = load_arrays(cli)
    saved = plot_forecast(cli, inputs, preds, trues)
    print(f"Array source: {array_source}")
    for path in saved:
        print(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
