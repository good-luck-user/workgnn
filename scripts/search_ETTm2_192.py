#!/usr/bin/env python3
"""Search ETTm hyperparameters from GRIDS and keep the best result.
建议使用下面这种搜索方法
python scripts/search_ETTm2_192.py \
  --mode coordinate --rounds 3
======================================================================
快速配置区（只需改这里就能切换数据集 / pred_len）
======================================================================
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, MutableMapping, Optional, Tuple


ROOT = Path(__file__).resolve().parents[1]

# ======================================================================
# ★ 用户配置区 ★  ← 只需改这里
# ======================================================================

# 目标数据集：可选 "ETTm1" 或 "ETTm2"
DATASET = "ETTm2"

# 目标预测长度：可选 96 / 192 / 336 / 720
PRED_LEN = 192

# GPU 配置
# CUDA_VISIBLE_DEVICES：填写物理卡号，例如 "0"、"1"、"2,3"
# GPU_ID：run.py 里的 --gpu 参数，CUDA_VISIBLE_DEVICES 设置后进程内的逻辑编号
#   → 大多数情况下固定写 0 即可，只需改 CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES = "3"
GPU_ID = 0

# --- 各数据集各 pred_len 的推荐 BASE_PARAMS ---
# 格式：DATASET_CONFIGS[数据集名][pred_len] = {参数字典}
# 如某 pred_len 没有配置，则 fallback 到该数据集的 "default"
DATASET_CONFIGS: Dict[str, Dict] = {
    "ETTm1": {
        "default": dict(
           d_model=256, d_ff=256,
            patch_len=8, dropout=0.3,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=1,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        # 如果你有针对 96/192/336 单独调好的参数，可以在这里补充
        # 192: dict(...),
        # 336: dict(...),
        720: dict(
            d_model=256, d_ff=256,
            patch_len=16, dropout=0.3,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=1,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
    },
    "ETTm2": {
        "default": dict(
            d_model=128, d_ff=256,
            patch_len=4, dropout=0.8,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        192: dict(
            d_model=128, d_ff=256,
            patch_len=16, dropout=0.8,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        # 336: dict(...),
        720: dict(
            d_model=128, d_ff=128,
            patch_len=16, dropout=0.8,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
    },
}

# --- 搜索空间（所有数据集共用；如需按数据集细分可自行扩展） ---
# 注意：tune 时围绕上面 BASE_PARAMS 扩展周边值即可
GRIDS: Dict[str, list] = {
    "patch_len":            [4, 8, 16, 24],
    "dropout":              [0.3, 0.5, 0.7, 0.8],
    "use_patch_filters":    [1],
    "use_frequency_filter": [0, 1],
    "use_temporal_filter":  [0, 1],
    "num_freq_heads":       [1, 2],
    "filter_scale":         [0.005, 0.01, 0.02],
    "sparsity_threshold":   [0.01, 0.02],
    "use_pcm_graph":        [1],
    "pcm_strength":         [0.3, 0.5, 0.7, 0.9],
    "pcm_hard":             [0],
    "pcm_patch_graph":      ["same_patch", "all_patches"],
    "pcm_num_prototypes":   [4, 8],
    "pcm_prototype_tau":    [0.5, 0.7, 1.0],
    "pcm_prototype_mix":    [0.75, 1.0, 1.25],
}

# ======================================================================
# 以下代码无需修改
# ======================================================================

PARAM_ORDER = [
    "patch_len", "dropout", "use_patch_filters",
    "use_frequency_filter", "use_temporal_filter",
    "num_freq_heads", "filter_scale", "sparsity_threshold",
    "use_pcm_graph", "pcm_strength", "pcm_hard",
    "pcm_patch_graph", "pcm_num_prototypes",
    "pcm_prototype_tau", "pcm_prototype_mix",
]

INT_PARAMS = {
    "patch_len", "use_patch_filters", "use_frequency_filter",
    "use_temporal_filter", "num_freq_heads", "use_pcm_graph",
    "pcm_hard", "pcm_num_prototypes",
}
FLOAT_PARAMS = {
    "dropout", "filter_scale", "sparsity_threshold",
    "pcm_strength", "pcm_prototype_tau", "pcm_prototype_mix",
}


def _resolve_dataset_config(dataset: str, pred_len: int) -> dict:
    """从 DATASET_CONFIGS 中取出对应配置，缺失时 fallback 到 default。"""
    ds = DATASET_CONFIGS.get(dataset)
    if ds is None:
        raise SystemExit(
            f"未知数据集: {dataset}，请在 DATASET_CONFIGS 中添加配置。"
        )
    return ds.get(pred_len, ds["default"])


def _make_base_params(cfg: dict) -> dict:
    """只提取 PARAM_ORDER 里的超参部分（排除 d_model/d_ff 等训练参数）。"""
    return {k: cfg[k] for k in PARAM_ORDER if k in cfg}


# 运行时根据 DATASET / PRED_LEN 填充
_CFG = _resolve_dataset_config(DATASET, PRED_LEN)
BASE_PARAMS: Dict[str, object] = _make_base_params(_CFG)

FIXED_PARAMS: Dict[str, object] = {}

METRIC_RE = re.compile(r"mse:([0-9eE+\-.]+),\s*mae:([0-9eE+\-.]+)")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grid/coordinate search for ETTm1/ETTm2 parameters."
    )
    # ★ 数据集 & 预测长度（优先级高于文件顶部常量）
    parser.add_argument(
        "--dataset",
        default=DATASET,
        choices=list(DATASET_CONFIGS.keys()),
        help=f"数据集名，默认: {DATASET}",
    )
    parser.add_argument(
        "--pred-len",
        type=int,
        default=PRED_LEN,
        choices=[96, 192, 336, 720],
        help=f"预测长度，默认: {PRED_LEN}",
    )
    parser.add_argument(
        "--mode",
        choices=["coordinate", "exhaustive"],
        default="exhaustive",
        help="exhaustive 穷举 GRIDS；coordinate 做坐标搜索。",
    )
    parser.add_argument("--rounds", type=int, default=2,
                        help="coordinate 模式的轮数。")
    parser.add_argument("--max-trials", type=int, default=0,
                        help="最大新 trial 数；0 表示不限制。")
    parser.add_argument("--metric", choices=["mse", "mae"], default="mse",
                        help="选择最佳结果的指标。")
    parser.add_argument("--fix", action="append", default=[],
                        metavar="NAME=VALUE",
                        help="固定某个参数，例如 --fix patch_len=8。")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="结果目录（summary.csv / best_result.txt / logs）。")
    parser.add_argument(
        "--cuda-visible-devices",
        default=os.environ.get("CUDA_VISIBLE_DEVICES", CUDA_VISIBLE_DEVICES),
        help=f"物理 GPU id，默认: {CUDA_VISIBLE_DEVICES}",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=GPU_ID,
        help=f"run.py 的逻辑 GPU id，默认: {GPU_ID}",
    )
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--label-len", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--des-prefix", default=None,
                        help="试验描述前缀，默认自动生成：<dataset>_<pred_len>_search。")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印命令，不实际运行。")
    parser.add_argument("--show-train-log", action="store_true",
                        help="实时回显训练输出（日志始终保存到文件）。")
    return parser.parse_args()


# ------------------------------------------------------------------
# 参数处理
# ------------------------------------------------------------------

def parse_fixed_params(items: Iterable[str]) -> Dict[str, object]:
    fixed: Dict[str, object] = {}
    valid_names = set(GRIDS) | {"use_patch_filters"}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--fix 需要 NAME=VALUE，收到: {item}")
        name, value = item.split("=", 1)
        name, value = name.strip(), value.strip()
        if name not in valid_names:
            raise SystemExit(
                f"未知参数: {name}。合法名称: {', '.join(sorted(valid_names))}"
            )
        fixed[name] = cast_param(name, value)
    return fixed


def apply_fixed_params(fixed: Dict[str, object]) -> None:
    global BASE_PARAMS, GRIDS, FIXED_PARAMS
    if not fixed:
        return
    FIXED_PARAMS = dict(fixed)
    BASE_PARAMS = normalize_params({**BASE_PARAMS, **fixed})
    GRIDS = {
        key: [fixed[key]] if key in fixed else list(values)
        for key, values in GRIDS.items()
    }


def normalize_params(params: MutableMapping[str, object]) -> Dict[str, object]:
    explicit_use_patch_filters = (
        "use_patch_filters" in params or "use_patch_filters" in FIXED_PARAMS
    )
    normalized = dict(BASE_PARAMS)
    normalized.update(params)

    ff = int(normalized["use_frequency_filter"])
    tf = int(normalized["use_temporal_filter"])
    if explicit_use_patch_filters:
        normalized["use_patch_filters"] = int(
            FIXED_PARAMS.get(
                "use_patch_filters",
                params.get("use_patch_filters", normalized["use_patch_filters"]),
            )
        )
    else:
        normalized["use_patch_filters"] = 1 if (ff or tf) else 0

    if not ff and not tf:
        normalized["num_freq_heads"]     = BASE_PARAMS["num_freq_heads"]
        normalized["filter_scale"]       = BASE_PARAMS["filter_scale"]
        normalized["sparsity_threshold"] = BASE_PARAMS["sparsity_threshold"]
    elif not ff:
        normalized["num_freq_heads"]     = BASE_PARAMS["num_freq_heads"]
        normalized["sparsity_threshold"] = BASE_PARAMS["sparsity_threshold"]

    if int(normalized["use_pcm_graph"]) == 0:
        for k in ("pcm_strength", "pcm_hard", "pcm_patch_graph",
                  "pcm_num_prototypes", "pcm_prototype_tau", "pcm_prototype_mix"):
            normalized[k] = BASE_PARAMS[k]
    elif float(normalized["pcm_strength"]) <= 0.0:
        for k in ("pcm_hard", "pcm_patch_graph",
                  "pcm_num_prototypes", "pcm_prototype_tau", "pcm_prototype_mix"):
            normalized[k] = BASE_PARAMS[k]
    elif int(normalized["pcm_num_prototypes"]) == 0:
        normalized["pcm_prototype_tau"] = BASE_PARAMS["pcm_prototype_tau"]
        normalized["pcm_prototype_mix"] = BASE_PARAMS["pcm_prototype_mix"]

    for key in INT_PARAMS:
        normalized[key] = int(normalized[key])
    for key in FLOAT_PARAMS:
        normalized[key] = float(normalized[key])
    return {key: normalized[key] for key in PARAM_ORDER}


def params_key(params: MutableMapping[str, object]) -> str:
    return json.dumps(normalize_params(params), sort_keys=True, separators=(",", ":"))


def cast_param(name: str, value: str) -> object:
    if name in INT_PARAMS:
        return int(float(value))
    if name in FLOAT_PARAMS:
        return float(value)
    return value


# ------------------------------------------------------------------
# IO helpers
# ------------------------------------------------------------------

def load_existing(
    summary_csv: Path, metric: str
) -> Tuple[set, Optional[Dict[str, object]], int]:
    done: set = set()
    best: Optional[Dict[str, object]] = None
    max_trial = 0
    if not summary_csv.exists():
        return done, best, max_trial
    with summary_csv.open("r", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("trial"):
                max_trial = max(max_trial, int(float(row["trial"])))
            key = row.get("param_key")
            if row.get("status") == "ok" and key:
                done.add(key)
                if row.get(metric):
                    if best is None or float(row[metric]) < float(best[metric]):
                        best = dict(row)
    return done, best, max_trial


def append_summary(summary_csv: Path, row: Dict[str, object]) -> None:
    fields = [
        "trial", "stage", "status", "returncode",
        "mse", "mae", "duration_sec",
        "param_key", "log_file", "command",
    ] + PARAM_ORDER
    need_header = not summary_csv.exists() or summary_csv.stat().st_size == 0
    with summary_csv.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if need_header:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in fields})


def write_best(out_dir: Path, best_row: Dict[str, object], metric: str) -> None:
    params = {key: best_row[key] for key in PARAM_ORDER}
    lines = [
        f"Best {best_row.get('dataset', DATASET)} pred_len={best_row.get('pred_len', PRED_LEN)} search result",
        f"selected_metric: {metric}",
        f"trial: {best_row['trial']}",
        f"stage: {best_row['stage']}",
        f"mse: {best_row['mse']}",
        f"mae: {best_row['mae']}",
        f"log_file: {best_row['log_file']}",
        "",
        "params:",
    ]
    lines.extend(f"  --{k} {params[k]}" for k in PARAM_ORDER)
    lines.extend(["", "command:", str(best_row["command"]), ""])
    (out_dir / "best_result.txt").write_text("\n".join(lines))
    (out_dir / "best_result.json").write_text(
        json.dumps(
            {
                "selected_metric": metric,
                "trial": best_row["trial"],
                "stage": best_row["stage"],
                "mse": best_row["mse"],
                "mae": best_row["mae"],
                "params": params,
                "log_file": best_row["log_file"],
                "command": best_row["command"],
            },
            indent=2, sort_keys=True,
        ) + "\n"
    )


def best_params_from_row(row: Optional[Dict[str, object]]) -> Dict[str, object]:
    if not row:
        return normalize_params(BASE_PARAMS)
    return normalize_params({key: cast_param(key, str(row[key])) for key in PARAM_ORDER})


# ------------------------------------------------------------------
# Command builder
# ------------------------------------------------------------------

def build_command(
    args: argparse.Namespace,
    params: MutableMapping[str, object],
    trial: int,
    checkpoints_dir: Path,
    cfg: dict,
) -> List[str]:
    run_id    = f"t{trial:04d}"
    dataset   = args.dataset
    data_path = f"{dataset}.csv"
    cmd: List[str] = [
        sys.executable, "-u", "run.py",
        "--task_name",     "long_term_forecast",
        "--is_training",   "1",
        "--root_path",     "./data",
        "--data_path",     data_path,
        "--model_id",      f"{dataset}_search_{args.seq_len}_{args.pred_len}_{run_id}",
        "--model",         "TimeFilter",
        "--data",          dataset,
        "--features",      "M",
        "--seq_len",       str(args.seq_len),
        "--label_len",     str(args.label_len),
        "--pred_len",      str(args.pred_len),
        "--e_layers",      "2",
        "--d_layers",      "1",
        "--factor",        "3",
        "--enc_in",        "7",
        "--dec_in",        "7",
        "--c_out",         "7",
        "--des",           f"{args.des_prefix}_{run_id}",
        "--learning_rate", str(args.learning_rate),
        "--batch_size",    str(args.batch_size),
        "--train_epochs",  str(args.epochs),
        "--d_model",       str(cfg.get("d_model", 256)),
        "--d_ff",          str(cfg.get("d_ff",    256)),
        "--itr",           "1",
        "--gpu",           str(args.gpu),
        "--checkpoints",   str(checkpoints_dir),
    ]
    for key in PARAM_ORDER:
        cmd.extend([f"--{key}", str(params[key])])
    return cmd


# ------------------------------------------------------------------
# Trial runner
# ------------------------------------------------------------------

def run_trial(
    args: argparse.Namespace,
    out_dir: Path,
    logs_dir: Path,
    checkpoints_dir: Path,
    trial: int,
    stage: str,
    params: MutableMapping[str, object],
    cfg: dict,
) -> Dict[str, object]:
    params       = normalize_params(params)
    log_path     = logs_dir / f"trial_{trial:04d}_{stage}.log"
    cmd          = build_command(args, params, trial, checkpoints_dir, cfg)
    command_text = shlex.join(cmd)

    row: Dict[str, object] = {
        "trial": trial, "stage": stage,
        "status": "dry_run" if args.dry_run else "failed",
        "returncode": "", "mse": "", "mae": "",
        "duration_sec": "",
        "param_key": params_key(params),
        "log_file": str(log_path),
        "command": command_text,
        "dataset": args.dataset,
        "pred_len": args.pred_len,
    }
    row.update(params)

    print(f"[trial {trial:04d}] {stage} {params_key(params)}")
    if args.dry_run:
        print(command_text)
        return row

    env = os.environ.copy()
    if args.cuda_visible_devices:
        env["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)

    start = time.time()
    last_metrics: Optional[Tuple[float, float]] = None
    with log_path.open("w") as log_f:
        log_f.write(command_text + "\n\n")
        process = subprocess.Popen(
            cmd, cwd=ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log_f.write(line)
            if args.show_train_log:
                print(line, end="")
            match = METRIC_RE.search(line)
            if match:
                last_metrics = (float(match.group(1)), float(match.group(2)))
        returncode = process.wait()

    duration = time.time() - start
    row["returncode"]   = returncode
    row["duration_sec"] = f"{duration:.1f}"
    if returncode == 0 and last_metrics is not None:
        row["status"] = "ok"
        row["mse"]    = last_metrics[0]
        row["mae"]    = last_metrics[1]
        print(
            f"[trial {trial:04d}] ok  mse={last_metrics[0]:.6f} "
            f"mae={last_metrics[1]:.6f}  time={duration:.1f}s"
        )
    else:
        row["status"] = "failed"
        print(f"[trial {trial:04d}] failed rc={returncode} log={log_path}")
    return row


# ------------------------------------------------------------------
# Search strategies
# ------------------------------------------------------------------

def coordinate_stages(
    current: Dict[str, object]
) -> Iterator[Tuple[str, List[Dict[str, object]]]]:
    yield "patch_len", [{"patch_len": v} for v in GRIDS["patch_len"]]
    yield "dropout",   [{"dropout": v}   for v in GRIDS["dropout"]]

    filter_switches = [
        {"use_frequency_filter": ff, "use_temporal_filter": tf}
        for ff in GRIDS["use_frequency_filter"]
        for tf in GRIDS["use_temporal_filter"]
    ]
    yield "patch_filter_switches", filter_switches

    if int(current["use_frequency_filter"]):
        yield "num_freq_heads", [{"num_freq_heads": v} for v in GRIDS["num_freq_heads"]]
        yield "sparsity_threshold", [
            {"sparsity_threshold": v} for v in GRIDS["sparsity_threshold"]
        ]
    if int(current["use_frequency_filter"]) or int(current["use_temporal_filter"]):
        yield "filter_scale", [{"filter_scale": v} for v in GRIDS["filter_scale"]]

    yield "use_pcm_graph", [{"use_pcm_graph": v} for v in GRIDS["use_pcm_graph"]]

    if int(current["use_pcm_graph"]):
        yield "pcm_strength",       [{"pcm_strength": v}       for v in GRIDS["pcm_strength"]]
        yield "pcm_hard",           [{"pcm_hard": v}            for v in GRIDS["pcm_hard"]]
        yield "pcm_patch_graph",    [{"pcm_patch_graph": v}    for v in GRIDS["pcm_patch_graph"]]
        yield "pcm_num_prototypes", [{"pcm_num_prototypes": v} for v in GRIDS["pcm_num_prototypes"]]
        if int(current["pcm_num_prototypes"]):
            yield "pcm_prototype_tau", [
                {"pcm_prototype_tau": v} for v in GRIDS["pcm_prototype_tau"]
            ]
            yield "pcm_prototype_mix", [
                {"pcm_prototype_mix": v} for v in GRIDS["pcm_prototype_mix"]
            ]


def exhaustive_candidates() -> Iterator[Tuple[str, Dict[str, object]]]:
    patch_filter_variants: List[Dict[str, object]] = []
    for ff, tf in itertools.product(
        GRIDS["use_frequency_filter"], GRIDS["use_temporal_filter"]
    ):
        if not ff and not tf:
            patch_filter_variants.append({"use_frequency_filter": ff, "use_temporal_filter": tf})
        elif not ff:
            for scale in GRIDS["filter_scale"]:
                patch_filter_variants.append(
                    {"use_frequency_filter": ff, "use_temporal_filter": tf, "filter_scale": scale}
                )
        else:
            for heads, scale, sparse in itertools.product(
                GRIDS["num_freq_heads"], GRIDS["filter_scale"], GRIDS["sparsity_threshold"]
            ):
                patch_filter_variants.append(
                    {
                        "use_frequency_filter": ff, "use_temporal_filter": tf,
                        "num_freq_heads": heads, "filter_scale": scale,
                        "sparsity_threshold": sparse,
                    }
                )

    pcm_variants: List[Dict[str, object]] = []
    use_pcm_values = {int(v) for v in GRIDS["use_pcm_graph"]}
    if 0 in use_pcm_values:
        pcm_variants.append({"use_pcm_graph": 0})

    proto_variants: List[Dict[str, object]] = []
    for n_proto in GRIDS["pcm_num_prototypes"]:
        if int(n_proto) == 0:
            proto_variants.append({"pcm_num_prototypes": 0})
            continue
        for tau, mix in itertools.product(GRIDS["pcm_prototype_tau"], GRIDS["pcm_prototype_mix"]):
            proto_variants.append({
                "pcm_num_prototypes": n_proto,
                "pcm_prototype_tau": tau,
                "pcm_prototype_mix": mix,
            })

    if 1 in use_pcm_values:
        for strength, hard, patch_graph, proto in itertools.product(
            GRIDS["pcm_strength"], GRIDS["pcm_hard"],
            GRIDS["pcm_patch_graph"], proto_variants,
        ):
            variant: Dict[str, object] = {
                "use_pcm_graph": 1,
                "pcm_strength": strength,
                "pcm_hard": hard,
                "pcm_patch_graph": patch_graph,
            }
            variant.update(proto)
            pcm_variants.append(variant)

    seen: set = set()
    upf_values = GRIDS.get("use_patch_filters", [BASE_PARAMS["use_patch_filters"]])
    for patch_len, dropout, upf, filter_p, pcm_p in itertools.product(
        GRIDS["patch_len"], GRIDS["dropout"], upf_values,
        patch_filter_variants, pcm_variants,
    ):
        params = normalize_params(
            {**filter_p, **pcm_p,
             "patch_len": patch_len, "dropout": dropout,
             "use_patch_filters": upf}
        )
        key = params_key(params)
        if key in seen:
            continue
        seen.add(key)
        yield "exhaustive", params


# ------------------------------------------------------------------
# Core loop
# ------------------------------------------------------------------

def run_and_record(
    args: argparse.Namespace,
    out_dir: Path,
    logs_dir: Path,
    checkpoints_dir: Path,
    summary_csv: Path,
    done_keys: set,
    best_row: Optional[Dict[str, object]],
    trial: int,
    stage: str,
    params: MutableMapping[str, object],
    cfg: dict,
) -> Tuple[int, Optional[Dict[str, object]], bool]:
    params = normalize_params(params)
    key = params_key(params)
    if key in done_keys:
        return trial, best_row, False

    row = run_trial(args, out_dir, logs_dir, checkpoints_dir, trial, stage, params, cfg)
    append_summary(summary_csv, row)
    if row["status"] == "ok":
        done_keys.add(key)
        if best_row is None or float(row[args.metric]) < float(best_row[args.metric]):
            best_row = row
            write_best(out_dir, best_row, args.metric)
            print(
                f"[best] trial {row['trial']}  {args.metric}={float(row[args.metric]):.6f}"
                f"  -> {out_dir / 'best_result.txt'}"
            )
    return trial + 1, best_row, True


# ------------------------------------------------------------------
# main
# ------------------------------------------------------------------

def main() -> int:
    args = parse_args()

    cfg = _resolve_dataset_config(args.dataset, args.pred_len)
    global BASE_PARAMS
    BASE_PARAMS = _make_base_params(cfg)

    if not hasattr(args, "d_model") or args.d_model is None:
        args.d_model = cfg.get("d_model", 256)
    if not hasattr(args, "d_ff") or args.d_ff is None:
        args.d_ff = cfg.get("d_ff", 256)

    fixed_params = parse_fixed_params(args.fix)
    apply_fixed_params(fixed_params)

    if args.des_prefix is None:
        args.des_prefix = f"{args.dataset}_{args.pred_len}_search"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        args.output_dir
        if args.output_dir is not None
        else ROOT / "search_results"
            / f"{args.dataset}_pred{args.pred_len}_{args.mode}_{timestamp}"
    )
    out_dir = out_dir.resolve()
    logs_dir        = out_dir / "logs"
    checkpoints_dir = out_dir / "checkpoints"
    logs_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = out_dir / "summary.csv"

    done_keys, best_row, max_trial = load_existing(summary_csv, args.metric)
    current_best = best_params_from_row(best_row)
    trial      = max_trial + 1
    new_trials = 0

    print(f"project   : {ROOT}")
    print(f"dataset   : {args.dataset}  pred_len={args.pred_len}")
    print(f"d_model   : {cfg.get('d_model')}  d_ff={cfg.get('d_ff')}")
    print(f"output    : {out_dir}")
    print(f"mode      : {args.mode}  metric={args.metric}")
    print(f"CUDA      : CUDA_VISIBLE_DEVICES={args.cuda_visible_devices}  --gpu={args.gpu}")
    if fixed_params:
        print(f"fixed     : {json.dumps(fixed_params, sort_keys=True)}")
    print(f"done cfgs : {len(done_keys)}")

    if args.mode == "coordinate":
        trial, best_row, ran = run_and_record(
            args, out_dir, logs_dir, checkpoints_dir,
            summary_csv, done_keys, best_row,
            trial, "baseline", current_best, cfg,
        )
        new_trials += int(ran)
        current_best = best_params_from_row(best_row)

        for round_id in range(1, args.rounds + 1):
            print(f"[round {round_id}] current best: {params_key(current_best)}")
            for stage, updates in coordinate_stages(current_best):
                stage_best_before = best_row
                for update in updates:
                    if args.max_trials and new_trials >= args.max_trials:
                        print("max trials reached")
                        return 0
                    candidate = dict(current_best)
                    candidate.update(update)
                    trial, best_row, ran = run_and_record(
                        args, out_dir, logs_dir, checkpoints_dir,
                        summary_csv, done_keys, best_row,
                        trial, f"r{round_id}_{stage}", candidate, cfg,
                    )
                    new_trials += int(ran)
                if best_row is not stage_best_before:
                    current_best = best_params_from_row(best_row)
                    print(f"[stage done] updated best: {params_key(current_best)}")
    else:
        for stage, params in exhaustive_candidates():
            if args.max_trials and new_trials >= args.max_trials:
                print("max trials reached")
                break
            trial, best_row, ran = run_and_record(
                args, out_dir, logs_dir, checkpoints_dir,
                summary_csv, done_keys, best_row,
                trial, stage, params, cfg,
            )
            new_trials += int(ran)

    if best_row is not None:
        write_best(out_dir, best_row, args.metric)
        print(f"best result: {out_dir / 'best_result.txt'}")
    else:
        print("no successful trial yet")
    print(f"summary   : {summary_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())