#!/usr/bin/env python3
"""PPCG hyperparameter search for the Weather dataset.

Examples:
    python scripts/search_Weather.py --pred-len 192 --mode coordinate --rounds 3
    python scripts/search_Weather.py --pred-len 96 --mode coordinate --dry-run --max-trials 3
     python scripts/search_Weather.py --pred-len 720 --cuda-visible-devices 0 --rounds 4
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

# 目标数据集：可选 "ETTh1" / "ETTh2" / "ETTm1" / "ETTm2" / "ECL" / "Traffic"
DATASET = "Weather"

# 目标预测长度：可选 96 / 192 / 336 / 720
PRED_LEN = 192

# GPU 配置
# CUDA_VISIBLE_DEVICES：物理卡号，例如 "0"、"1"、"2,3"
# GPU_ID：run.py 里的 --gpu，CUDA_VISIBLE_DEVICES 设好后进程内逻辑编号，通常保持 0
CUDA_VISIBLE_DEVICES = "2"
GPU_ID = 0

# ======================================================================
# 数据集静态配置
# 每个数据集的固定结构参数（不参与超参搜索）+ 各 pred_len 的 BASE_PARAMS
#
# 字段说明：
#   _meta  : 数据集固定结构参数（enc_in / data / data_path / e_layers 等）
#   default: 没有命中具体 pred_len 时的 BASE_PARAMS fallback
#   96/192/336/720: 针对该 pred_len 调好的 BASE_PARAMS 起点
# ======================================================================

DATASET_CONFIGS: Dict[str, Dict] = {

    # ------------------------------------------------------------------
    "ETTh1": {
        "_meta": dict(
            data="ETTh1", data_path="ETTh1.csv",
            enc_in=7, dec_in=7, c_out=7,
            e_layers=2, d_layers=1, factor=3,
            pos=0,                          # ETTh1 专有
        ),
        "default": dict(
            d_model=128, d_ff=256,
            epochs=10, learning_rate=0.0001, batch_size=32,
            patch_len=2, dropout=0.8,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        96: dict(
            d_model=128, d_ff=256,
            epochs=10, learning_rate=0.0001, batch_size=32,
            patch_len=2, dropout=0.8,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        # 192: dict(...),
        # 336: dict(...),
        # 720: dict(...),
    },

    # ------------------------------------------------------------------
    "ETTh2": {
        "_meta": dict(
            data="ETTh2", data_path="ETTh2.csv",
            enc_in=7, dec_in=7, c_out=7,
            e_layers=1, d_layers=1, factor=3,
            pos=None,                       # ETTh2 不传 --pos
        ),
        "default": dict(
            d_model=128, d_ff=256,
            epochs=15, learning_rate=0.0001, batch_size=32,
            patch_len=4, dropout=0.8,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        96: dict(
            d_model=128, d_ff=256,
            epochs=15, learning_rate=0.0001, batch_size=32,
            patch_len=4, dropout=0.8,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        # 192: dict(...),
        # 336: dict(...),
        # 720: dict(...),
    },

    # ------------------------------------------------------------------
    "ETTm1": {
        "_meta": dict(
            data="ETTm1", data_path="ETTm1.csv",
            enc_in=7, dec_in=7, c_out=7,
            e_layers=2, d_layers=1, factor=3,
            pos=None,
        ),
        "default": dict(
            d_model=256, d_ff=256,
            epochs=20, learning_rate=0.0001, batch_size=32,
            patch_len=16, dropout=0.3,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=1,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        720: dict(
            d_model=256, d_ff=256,
            epochs=20, learning_rate=0.0001, batch_size=32,
            patch_len=16, dropout=0.3,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=1,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
    },

    # ------------------------------------------------------------------
    "ETTm2": {
        "_meta": dict(
            data="ETTm2", data_path="ETTm2.csv",
            enc_in=7, dec_in=7, c_out=7,
            e_layers=2, d_layers=1, factor=3,
            pos=None,
        ),
        "default": dict(
            d_model=128, d_ff=256,
            epochs=20, learning_rate=0.0001, batch_size=32,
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
            epochs=20, learning_rate=0.0001, batch_size=32,
            patch_len=16, dropout=0.8,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        720: dict(
            d_model=128, d_ff=128,
            epochs=20, learning_rate=0.0001, batch_size=32,
            patch_len=16, dropout=0.8,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
    },

    # ------------------------------------------------------------------
    "ECL": {
        "_meta": dict(
            data="custom", data_path="electricity.csv",
            enc_in=321, dec_in=321, c_out=321,
            e_layers=2, d_layers=1, factor=3,
            pos=None,
        ),
        # 192/336/720 共用（dropout=0.4）
        "default": dict(
            d_model=512, d_ff=512,
            epochs=15, learning_rate=0.001, batch_size=16,
            patch_len=32, dropout=0.4,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        # pred_len=96 单独配置（dropout=0.5，与192+不同）
        96: dict(
            d_model=512, d_ff=512,
            epochs=15, learning_rate=0.001, batch_size=16,
            patch_len=32, dropout=0.5,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        192: dict(
            d_model=512, d_ff=512,
            epochs=15, learning_rate=0.001, batch_size=16,
            patch_len=32, dropout=0.4,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        336: dict(
            d_model=512, d_ff=512,
            epochs=15, learning_rate=0.001, batch_size=16,
            patch_len=32, dropout=0.4,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        720: dict(
            d_model=512, d_ff=512,
            epochs=15, learning_rate=0.001, batch_size=16,
            patch_len=32, dropout=0.4,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
    },

    # ------------------------------------------------------------------
    "Weather": {
        "_meta": dict(
            data="custom", data_path="weather.csv",
            enc_in=21, dec_in=21, c_out=21,
            e_layers=2, d_layers=1, factor=3,
            pos=None,
        ),
        "default": dict(
            d_model=128, d_ff=256,
            epochs=10, learning_rate=0.0005, batch_size=32,
            patch_len=48, dropout=0.3,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        96: dict(
            d_model=128, d_ff=256,
            epochs=10, learning_rate=0.0005, batch_size=32,
            patch_len=48, dropout=0.3,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        192: dict(
            d_model=128, d_ff=256,
            epochs=10, learning_rate=0.0005, batch_size=32,
            patch_len=48, dropout=0.3,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        336: dict(
            d_model=128, d_ff=256,
            epochs=10, learning_rate=0.0005, batch_size=32,
            patch_len=48, dropout=0.3,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        720: dict(
            d_model=128, d_ff=256,
            epochs=10, learning_rate=0.0005, batch_size=32,
            patch_len=48, dropout=0.3,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
    },

    # ------------------------------------------------------------------
    "Traffic": {
        "_meta": dict(
            data="custom", data_path="traffic.csv",
            enc_in=862, dec_in=862, c_out=862,
            e_layers=3, d_layers=1, factor=3,
            pos=0,
        ),
        "default": dict(
            d_model=512, d_ff=2048,
            epochs=40, learning_rate=0.001, batch_size=16,
            patch_len=96, dropout=0.3,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        96: dict(
            d_model=512, d_ff=2048,
            epochs=40, learning_rate=0.001, batch_size=16,
            patch_len=96, dropout=0.3,
            use_patch_filters=1,
            use_frequency_filter=0, use_temporal_filter=0,
            num_freq_heads=2, filter_scale=0.02, sparsity_threshold=0.01,
            use_pcm_graph=1, pcm_strength=0.5, pcm_hard=0,
            pcm_patch_graph="same_patch", pcm_num_prototypes=8,
            pcm_prototype_tau=0.7, pcm_prototype_mix=1.0,
        ),
        # 192: dict(...),
        # 336: dict(...),
        # 720: dict(...),
    },
}

# --- 搜索空间 ---
GRIDS: Dict[str, list] = {
    "patch_len":            [2, 4, 8, 16, 24],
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
    "pcm_prototype_mix":    [0.5, 0.75, 1.0],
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

# 训练相关字段（在 cfg 里存储但不参与超参搜索）
_TRAIN_KEYS = {"d_model", "d_ff", "epochs", "learning_rate", "batch_size"}


def _resolve_cfg(dataset: str, pred_len: int) -> dict:
    ds = DATASET_CONFIGS.get(dataset)
    if ds is None:
        raise SystemExit(f"未知数据集: {dataset}，请在 DATASET_CONFIGS 中添加配置。")
    cfg = dict(ds.get(pred_len, ds["default"]))   # 超参 + 训练参数
    cfg["_meta"] = ds["_meta"]                     # 附上结构参数
    return cfg


def _make_base_params(cfg: dict) -> dict:
    return {k: cfg[k] for k in PARAM_ORDER if k in cfg}


_CFG        = _resolve_cfg(DATASET, PRED_LEN)
BASE_PARAMS: Dict[str, object] = _make_base_params(_CFG)
FIXED_PARAMS: Dict[str, object] = {}

METRIC_RE = re.compile(r"mse:([0-9eE+\-.]+),\s*mae:([0-9eE+\-.]+)")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Universal grid/coordinate search for time-series datasets."
    )
    parser.add_argument(
        "--dataset", default=DATASET,
        choices=list(DATASET_CONFIGS.keys()),
        help=f"数据集，默认: {DATASET}",
    )
    parser.add_argument(
        "--pred-len", type=int, default=PRED_LEN,
        choices=[96, 192, 336, 720],
        help=f"预测长度，默认: {PRED_LEN}",
    )
    parser.add_argument(
        "--mode", choices=["coordinate", "exhaustive"], default="coordinate",
        help="coordinate 坐标搜索（推荐）；exhaustive 全量穷举。",
    )
    parser.add_argument("--rounds",     type=int,   default=3,   help="coordinate 轮数。")
    parser.add_argument("--max-trials", type=int,   default=0,   help="最大 trial 数；0 不限。")
    parser.add_argument("--metric",     choices=["mse", "mae"], default="mse")
    parser.add_argument("--fix",        action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--output-dir", type=Path,  default=None)
    parser.add_argument(
        "--cuda-visible-devices",
        default=os.environ.get("CUDA_VISIBLE_DEVICES", CUDA_VISIBLE_DEVICES),
        help=f"物理 GPU id，默认: {CUDA_VISIBLE_DEVICES}",
    )
    parser.add_argument(
        "--gpu", type=int, default=GPU_ID,
        help=f"run.py --gpu 逻辑 id，默认: {GPU_ID}",
    )
    parser.add_argument("--seq-len",   type=int, default=96)
    parser.add_argument("--label-len", type=int, default=48)
    parser.add_argument("--des-prefix", default=None)
    parser.add_argument("--dry-run",        action="store_true")
    parser.add_argument("--show-train-log", action="store_true")
    return parser.parse_args()


# ------------------------------------------------------------------
# 参数工具
# ------------------------------------------------------------------

def parse_fixed_params(items: Iterable[str]) -> Dict[str, object]:
    fixed: Dict[str, object] = {}
    valid = set(GRIDS) | {"use_patch_filters"}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--fix 需要 NAME=VALUE，收到: {item}")
        name, value = item.split("=", 1)
        name, value = name.strip(), value.strip()
        if name not in valid:
            raise SystemExit(f"未知参数: {name}。合法: {', '.join(sorted(valid))}")
        fixed[name] = cast_param(name, value)
    return fixed


def apply_fixed_params(fixed: Dict[str, object]) -> None:
    global BASE_PARAMS, GRIDS, FIXED_PARAMS
    if not fixed:
        return
    FIXED_PARAMS = dict(fixed)
    BASE_PARAMS  = normalize_params({**BASE_PARAMS, **fixed})
    GRIDS = {
        k: [fixed[k]] if k in fixed else list(v)
        for k, v in GRIDS.items()
    }


def normalize_params(params: MutableMapping[str, object]) -> Dict[str, object]:
    explicit_upf = "use_patch_filters" in params or "use_patch_filters" in FIXED_PARAMS
    n = dict(BASE_PARAMS)
    n.update(params)

    ff = int(n["use_frequency_filter"])
    tf = int(n["use_temporal_filter"])

    if explicit_upf:
        n["use_patch_filters"] = int(
            FIXED_PARAMS.get("use_patch_filters",
                params.get("use_patch_filters", n["use_patch_filters"]))
        )
    else:
        n["use_patch_filters"] = 1 if (ff or tf) else 0

    if not ff and not tf:
        n["num_freq_heads"]    = BASE_PARAMS["num_freq_heads"]
        n["filter_scale"]      = BASE_PARAMS["filter_scale"]
        n["sparsity_threshold"]= BASE_PARAMS["sparsity_threshold"]
    elif not ff:
        n["num_freq_heads"]    = BASE_PARAMS["num_freq_heads"]
        n["sparsity_threshold"]= BASE_PARAMS["sparsity_threshold"]

    if int(n["use_pcm_graph"]) == 0:
        for k in ("pcm_strength","pcm_hard","pcm_patch_graph",
                  "pcm_num_prototypes","pcm_prototype_tau","pcm_prototype_mix"):
            n[k] = BASE_PARAMS[k]
    elif float(n["pcm_strength"]) <= 0.0:
        for k in ("pcm_hard","pcm_patch_graph",
                  "pcm_num_prototypes","pcm_prototype_tau","pcm_prototype_mix"):
            n[k] = BASE_PARAMS[k]
    elif int(n["pcm_num_prototypes"]) == 0:
        n["pcm_prototype_tau"] = BASE_PARAMS["pcm_prototype_tau"]
        n["pcm_prototype_mix"] = BASE_PARAMS["pcm_prototype_mix"]

    for k in INT_PARAMS:   n[k] = int(n[k])
    for k in FLOAT_PARAMS: n[k] = float(n[k])
    return {k: n[k] for k in PARAM_ORDER}


def params_key(params: MutableMapping[str, object]) -> str:
    return json.dumps(normalize_params(params), sort_keys=True, separators=(",", ":"))


def cast_param(name: str, value: str) -> object:
    if name in INT_PARAMS:   return int(float(value))
    if name in FLOAT_PARAMS: return float(value)
    return value


# ------------------------------------------------------------------
# IO helpers
# ------------------------------------------------------------------

def load_existing(csv_path: Path, metric: str) -> Tuple[set, Optional[Dict], int]:
    done: set = set()
    best: Optional[Dict] = None
    max_trial = 0
    if not csv_path.exists():
        return done, best, max_trial
    with csv_path.open("r", newline="") as f:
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


def append_summary(csv_path: Path, row: Dict) -> None:
    fields = ["trial","stage","status","returncode","mse","mae",
              "duration_sec","param_key","log_file","command"] + PARAM_ORDER
    need_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if need_header:
            w.writeheader()
        w.writerow({field: row.get(field, "") for field in fields})


def write_best(out_dir: Path, best_row: Dict, metric: str, dataset: str, pred_len: int) -> None:
    params = {k: best_row[k] for k in PARAM_ORDER}
    lines = [
        f"Best {dataset} pred_len={pred_len} search result",
        f"selected_metric: {metric}",
        f"trial: {best_row['trial']}",
        f"stage: {best_row['stage']}",
        f"mse:   {best_row['mse']}",
        f"mae:   {best_row['mae']}",
        f"log_file: {best_row['log_file']}",
        "", "params:",
    ]
    lines += [f"  --{k} {params[k]}" for k in PARAM_ORDER]
    lines += ["", "command:", str(best_row["command"]), ""]
    (out_dir / "best_result.txt").write_text("\n".join(lines))
    (out_dir / "best_result.json").write_text(
        json.dumps({
            "selected_metric": metric,
            "trial": best_row["trial"], "stage": best_row["stage"],
            "mse": best_row["mse"],    "mae":   best_row["mae"],
            "params": params,
            "log_file": best_row["log_file"],
            "command":  best_row["command"],
        }, indent=2, sort_keys=True) + "\n"
    )


def best_params_from_row(row: Optional[Dict]) -> Dict:
    if not row:
        return normalize_params(BASE_PARAMS)
    return normalize_params({k: cast_param(k, str(row[k])) for k in PARAM_ORDER})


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
    run_id = f"t{trial:04d}"
    meta   = cfg["_meta"]

    cmd: List[str] = [
        sys.executable, "-u", "run.py",
        "--task_name",     "long_term_forecast",
        "--is_training",   "1",
        "--root_path",     "./data",
        "--data_path",     meta["data_path"],
        "--model_id",      f"{args.dataset}_search_{args.seq_len}_{args.pred_len}_{run_id}",
        "--model",         "PPCG",
        "--data",          meta["data"],
        "--features",      "M",
        "--seq_len",       str(args.seq_len),
        "--label_len",     str(args.label_len),
        "--pred_len",      str(args.pred_len),
        "--e_layers",      str(meta["e_layers"]),
        "--d_layers",      str(meta["d_layers"]),
        "--factor",        str(meta["factor"]),
        "--enc_in",        str(meta["enc_in"]),
        "--dec_in",        str(meta["dec_in"]),
        "--c_out",         str(meta["c_out"]),
        "--des",           f"{args.des_prefix}_{run_id}",
        "--learning_rate", str(cfg["learning_rate"]),
        "--batch_size",    str(cfg["batch_size"]),
        "--train_epochs",  str(cfg["epochs"]),
        "--d_model",       str(cfg["d_model"]),
        "--d_ff",          str(cfg["d_ff"]),
        "--itr",           "1",
        "--gpu",           str(args.gpu),
        "--checkpoints",   str(checkpoints_dir),
    ]
    # --pos 仅在数据集配置了且不为 None 时才传
    if meta.get("pos") is not None:
        cmd += ["--pos", str(meta["pos"])]

    for k in PARAM_ORDER:
        cmd += [f"--{k}", str(params[k])]
    return cmd


# ------------------------------------------------------------------
# Trial runner
# ------------------------------------------------------------------

def run_trial(
    args: argparse.Namespace,
    out_dir: Path, logs_dir: Path, checkpoints_dir: Path,
    trial: int, stage: str,
    params: MutableMapping[str, object],
    cfg: dict,
) -> Dict:
    params       = normalize_params(params)
    log_path     = logs_dir / f"trial_{trial:04d}_{stage}.log"
    cmd          = build_command(args, params, trial, checkpoints_dir, cfg)
    command_text = shlex.join(cmd)

    row: Dict = {
        "trial": trial, "stage": stage,
        "status": "dry_run" if args.dry_run else "failed",
        "returncode": "", "mse": "", "mae": "", "duration_sec": "",
        "param_key": params_key(params),
        "log_file":  str(log_path),
        "command":   command_text,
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
    with log_path.open("w") as lf:
        lf.write(command_text + "\n\n")
        proc = subprocess.Popen(
            cmd, cwd=ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            if args.show_train_log:
                print(line, end="")
            m = METRIC_RE.search(line)
            if m:
                last_metrics = (float(m.group(1)), float(m.group(2)))
        rc = proc.wait()

    dur = time.time() - start
    row["returncode"]   = rc
    row["duration_sec"] = f"{dur:.1f}"
    if rc == 0 and last_metrics is not None:
        row["status"] = "ok"
        row["mse"]    = last_metrics[0]
        row["mae"]    = last_metrics[1]
        print(f"[trial {trial:04d}] ok  mse={last_metrics[0]:.6f} mae={last_metrics[1]:.6f}  time={dur:.1f}s")
    else:
        row["status"] = "failed"
        print(f"[trial {trial:04d}] failed rc={rc} log={log_path}")
    return row


# ------------------------------------------------------------------
# Search strategies
# ------------------------------------------------------------------

def coordinate_stages(current: Dict) -> Iterator[Tuple[str, List[Dict]]]:
    yield "patch_len", [{"patch_len": v} for v in GRIDS["patch_len"]]
    yield "dropout",   [{"dropout":   v} for v in GRIDS["dropout"]]

    yield "patch_filter_switches", [
        {"use_frequency_filter": ff, "use_temporal_filter": tf}
        for ff in GRIDS["use_frequency_filter"]
        for tf in GRIDS["use_temporal_filter"]
    ]
    if int(current["use_frequency_filter"]):
        yield "num_freq_heads",    [{"num_freq_heads":    v} for v in GRIDS["num_freq_heads"]]
        yield "sparsity_threshold",[{"sparsity_threshold":v} for v in GRIDS["sparsity_threshold"]]
    if int(current["use_frequency_filter"]) or int(current["use_temporal_filter"]):
        yield "filter_scale",      [{"filter_scale":      v} for v in GRIDS["filter_scale"]]

    yield "use_pcm_graph", [{"use_pcm_graph": v} for v in GRIDS["use_pcm_graph"]]
    if int(current["use_pcm_graph"]):
        yield "pcm_strength",       [{"pcm_strength":      v} for v in GRIDS["pcm_strength"]]
        yield "pcm_hard",           [{"pcm_hard":           v} for v in GRIDS["pcm_hard"]]
        yield "pcm_patch_graph",    [{"pcm_patch_graph":   v} for v in GRIDS["pcm_patch_graph"]]
        yield "pcm_num_prototypes", [{"pcm_num_prototypes":v} for v in GRIDS["pcm_num_prototypes"]]
        if int(current["pcm_num_prototypes"]):
            yield "pcm_prototype_tau",[{"pcm_prototype_tau":v} for v in GRIDS["pcm_prototype_tau"]]
            yield "pcm_prototype_mix",[{"pcm_prototype_mix":v} for v in GRIDS["pcm_prototype_mix"]]


def exhaustive_candidates() -> Iterator[Tuple[str, Dict]]:
    pf_variants: List[Dict] = []
    for ff, tf in itertools.product(GRIDS["use_frequency_filter"], GRIDS["use_temporal_filter"]):
        if not ff and not tf:
            pf_variants.append({"use_frequency_filter": ff, "use_temporal_filter": tf})
        elif not ff:
            for s in GRIDS["filter_scale"]:
                pf_variants.append({"use_frequency_filter": ff, "use_temporal_filter": tf, "filter_scale": s})
        else:
            for h, s, sp in itertools.product(
                GRIDS["num_freq_heads"], GRIDS["filter_scale"], GRIDS["sparsity_threshold"]
            ):
                pf_variants.append({
                    "use_frequency_filter": ff, "use_temporal_filter": tf,
                    "num_freq_heads": h, "filter_scale": s, "sparsity_threshold": sp,
                })

    proto_variants: List[Dict] = []
    for n in GRIDS["pcm_num_prototypes"]:
        if int(n) == 0:
            proto_variants.append({"pcm_num_prototypes": 0})
        else:
            for tau, mix in itertools.product(GRIDS["pcm_prototype_tau"], GRIDS["pcm_prototype_mix"]):
                proto_variants.append({"pcm_num_prototypes": n, "pcm_prototype_tau": tau, "pcm_prototype_mix": mix})

    pcm_variants: List[Dict] = []
    use_pcm_vals = {int(v) for v in GRIDS["use_pcm_graph"]}
    if 0 in use_pcm_vals:
        pcm_variants.append({"use_pcm_graph": 0})
    if 1 in use_pcm_vals:
        for s, h, pg, proto in itertools.product(
            GRIDS["pcm_strength"], GRIDS["pcm_hard"], GRIDS["pcm_patch_graph"], proto_variants
        ):
            v: Dict = {"use_pcm_graph": 1, "pcm_strength": s, "pcm_hard": h, "pcm_patch_graph": pg}
            v.update(proto)
            pcm_variants.append(v)

    seen: set = set()
    upf_vals = GRIDS.get("use_patch_filters", [BASE_PARAMS["use_patch_filters"]])
    for pl, dp, upf, fp, pp in itertools.product(
        GRIDS["patch_len"], GRIDS["dropout"], upf_vals, pf_variants, pcm_variants
    ):
        params = normalize_params({**fp, **pp, "patch_len": pl, "dropout": dp, "use_patch_filters": upf})
        key = params_key(params)
        if key in seen:
            continue
        seen.add(key)
        yield "exhaustive", params


# ------------------------------------------------------------------
# Core loop
# ------------------------------------------------------------------

def run_and_record(
    args, out_dir, logs_dir, checkpoints_dir,
    summary_csv, done_keys, best_row,
    trial, stage, params, cfg,
) -> Tuple[int, Optional[Dict], bool]:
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
            write_best(out_dir, best_row, args.metric, args.dataset, args.pred_len)
            print(f"[best] trial {row['trial']}  {args.metric}={float(row[args.metric]):.6f}"
                  f"  -> {out_dir / 'best_result.txt'}")
    return trial + 1, best_row, True


# ------------------------------------------------------------------
# main
# ------------------------------------------------------------------

def main() -> int:
    args = parse_args()

    cfg = _resolve_cfg(args.dataset, args.pred_len)
    global BASE_PARAMS
    BASE_PARAMS = _make_base_params(cfg)

    fixed_params = parse_fixed_params(args.fix)
    apply_fixed_params(fixed_params)

    if args.des_prefix is None:
        args.des_prefix = f"{args.dataset}_{args.pred_len}_search"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        args.output_dir if args.output_dir is not None
        else ROOT / "search_results" / f"{args.dataset}_pred{args.pred_len}_{args.mode}_{timestamp}"
    ).resolve()
    logs_dir        = out_dir / "logs"
    checkpoints_dir = out_dir / "checkpoints"
    logs_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = out_dir / "summary.csv"

    done_keys, best_row, max_trial = load_existing(summary_csv, args.metric)
    current_best = best_params_from_row(best_row)
    trial      = max_trial + 1
    new_trials = 0

    meta = cfg["_meta"]
    print(f"project   : {ROOT}")
    print(f"dataset   : {args.dataset}  (data={meta['data']}  enc_in={meta['enc_in']})")
    print(f"pred_len  : {args.pred_len}    e_layers={meta['e_layers']}  pos={meta.get('pos')}")
    print(f"d_model   : {cfg['d_model']}  d_ff={cfg['d_ff']}  "
          f"epochs={cfg['epochs']}  lr={cfg['learning_rate']}  bs={cfg['batch_size']}")
    print(f"output    : {out_dir}")
    print(f"mode      : {args.mode}  metric={args.metric}  rounds={args.rounds}")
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
                    candidate = {**current_best, **update}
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
        write_best(out_dir, best_row, args.metric, args.dataset, args.pred_len)
        print(f"best result: {out_dir / 'best_result.txt'}")
    else:
        print("no successful trial yet")
    print(f"summary   : {summary_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
