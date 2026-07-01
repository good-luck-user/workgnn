#!/usr/bin/env python3
"""Search weather TimeFilter parameters from GRIDS and keep the best result.

Edit GRIDS below to control the search space. The default grid is focused
around scripts/weather_test.sh for seq_len=96, pred_len=96, and only runs the
coordinate (round-based) search — there is no exhaustive mode.

Adapted from the ETTh2 TimeFilter search script:
  - data_path/data/enc_in/dec_in/c_out -> weather.csv / custom / 21 / 21 / 21
  - BASE_PARAMS e_layers/learning_rate/patch_len/dropout re-centered to the
    weather baseline (2 / 0.0005 / 48 / 0.3); GRIDS for these three were
    widened so each still contains its own baseline value.
  - default CUDA_VISIBLE_DEVICES -> 3
  - exhaustive mode removed; only the coordinate/round-based search remains
  - --is_training defaults to 1 (needed to get mse/mae); weather_test.sh
    used 2 — pass --is-training 2 if that mode in run.py also trains and
    reports the same metrics.
"""

from __future__ import annotations

import argparse
import csv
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

PARAM_ORDER = [
    "e_layers",
    "d_model",
    "d_ff",
    "learning_rate",
    "alpha",
    "patch_len",
    "dropout",
    "use_patch_filters",
    "use_frequency_filter",
    "use_temporal_filter",
    "num_freq_heads",
    "filter_scale",
    "sparsity_threshold",
    "use_pcm_graph",
    "pcm_strength",
    "pcm_hard",
    "pcm_patch_graph",
    "pcm_num_prototypes",
    "pcm_prototype_tau",
    "pcm_prototype_mix",
]

INT_PARAMS = {
    "e_layers",
    "d_model",
    "d_ff",
    "patch_len",
    "use_patch_filters",
    "use_frequency_filter",
    "use_temporal_filter",
    "num_freq_heads",
    "use_pcm_graph",
    "pcm_hard",
    "pcm_num_prototypes",
}
FLOAT_PARAMS = {
    "learning_rate",
    "alpha",
    "dropout",
    "filter_scale",
    "sparsity_threshold",
    "pcm_strength",
    "pcm_prototype_tau",
    "pcm_prototype_mix",
}

# Baseline taken from scripts/weather_test.sh (seq_len=96, pred_len=96).
BASE_PARAMS = {
    "e_layers": 2,
    "d_model": 128,
    "d_ff": 256,
    "learning_rate": 0.0005,
    "alpha": 0.1,
    "patch_len": 48,
    "dropout": 0.3,
    "use_patch_filters": 1,
    "use_frequency_filter": 0,
    "use_temporal_filter": 0,
    "num_freq_heads": 2,
    "filter_scale": 0.02,
    "sparsity_threshold": 0.01,
    "use_pcm_graph": 1,
    "pcm_strength": 0.6,
    "pcm_hard": 0,
    "pcm_patch_graph": "same_patch",
    "pcm_num_prototypes": 4,
    "pcm_prototype_tau": 0.3,
    "pcm_prototype_mix": 0.8,
}

# Focused weather grid. Every entry MUST contain its BASE_PARAMS value so each
# coordinate stage always re-tests the current best alongside the candidates.
# e_layers / patch_len / dropout were re-centered around the new weather
# baseline (2 / 48 / 0.3, with patch_len choices kept as divisors of seq_len
# 96). The remaining TimeFilter-specific knobs keep the same neighborhoods
# used for ETTh2 — tighten/widen as you see fit.
GRIDS = {
    "e_layers": [1, 2, 3],
    "d_model": [128],
    "d_ff": [256],
    "learning_rate": [0.0005],
    "alpha": [0.1, 0.3, 0.5],
    "patch_len": [16, 24, 48],
    "dropout": [0.2, 0.3, 0.4],
    "use_patch_filters": [1],
    "use_frequency_filter": [0, 1],
    "use_temporal_filter": [0, 1],
    "num_freq_heads": [1, 2],
    "filter_scale": [0.01, 0.02],
    "sparsity_threshold": [0.01],
    "use_pcm_graph": [1],
    "pcm_strength": [0.5, 0.6, 0.7, 0.8],
    "pcm_hard": [0],
    "pcm_patch_graph": ["same_patch"],
    "pcm_num_prototypes": [4, 8],
    "pcm_prototype_tau": [0.1, 0.3, 0.5, 0.7],
    "pcm_prototype_mix": [0.6, 0.8, 1.0],
}

FIXED_PARAMS: Dict[str, object] = {}
METRIC_RE = re.compile(r"mse:([0-9eE+\-.]+),\s*mae:([0-9eE+\-.]+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Coordinate (round-based) search for scripts/weather_test.sh TimeFilter parameters."
    )
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--max-trials",
        type=int,
        default=0,
        help="stop after this many new trials; 0 means no cap.",
    )
    parser.add_argument(
        "--metric",
        choices=["mse", "mae"],
        default="mse",
        help="metric used to select best_result.txt.",
    )
    parser.add_argument(
        "--fix",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="fix a search parameter, e.g. --fix dropout=0.3 --fix e_layers=2.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--cuda-visible-devices",
        default=os.environ.get("CUDA_VISIBLE_DEVICES", "3"),
        help="physical GPU ids visible to each training process.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="shortcut for --cuda-visible-devices, e.g. --device 0.",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="logical GPU id passed to run.py after CUDA_VISIBLE_DEVICES is set.",
    )
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--pred-len", type=int, default=96)
    parser.add_argument("--label-len", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pos", type=int, choices=[0, 1], default=0)
    parser.add_argument(
        "--is-training",
        type=int,
        default=1,
        help=(
            "value passed to --is_training. weather_test.sh uses 2, but the "
            "search relies on a normal training run that prints mse/mae, so "
            "the default here is 1 -- override with --is-training 2 only if "
            "that mode in run.py also trains and reports the same metrics."
        ),
    )
    parser.add_argument("--des-prefix", default="weather_param_search")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--show-train-log",
        action="store_true",
        help="also echo each run.py line to stdout. Logs are always saved.",
    )
    return parser.parse_args()


def cast_param(name: str, value: str) -> object:
    if name in INT_PARAMS:
        return int(float(value))
    if name in FLOAT_PARAMS:
        return float(value)
    return value


def parse_fixed_params(items: Iterable[str]) -> Dict[str, object]:
    fixed: Dict[str, object] = {}
    valid_names = set(GRIDS)
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--fix expects NAME=VALUE, got: {item}")
        name, value = item.split("=", 1)
        name = name.strip()
        value = value.strip()
        if name not in valid_names:
            raise SystemExit(
                f"unknown fixed parameter: {name}. Valid names: {', '.join(sorted(valid_names))}"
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
    normalized = dict(BASE_PARAMS)
    normalized.update(params)

    ff = int(normalized["use_frequency_filter"])
    tf = int(normalized["use_temporal_filter"])
    if not ff and not tf:
        normalized["num_freq_heads"] = BASE_PARAMS["num_freq_heads"]
        normalized["filter_scale"] = BASE_PARAMS["filter_scale"]
        normalized["sparsity_threshold"] = BASE_PARAMS["sparsity_threshold"]
    elif not ff:
        normalized["num_freq_heads"] = BASE_PARAMS["num_freq_heads"]
        normalized["sparsity_threshold"] = BASE_PARAMS["sparsity_threshold"]

    if int(normalized["use_pcm_graph"]) == 0:
        normalized["pcm_strength"] = BASE_PARAMS["pcm_strength"]
        normalized["pcm_hard"] = BASE_PARAMS["pcm_hard"]
        normalized["pcm_patch_graph"] = BASE_PARAMS["pcm_patch_graph"]
        normalized["pcm_num_prototypes"] = BASE_PARAMS["pcm_num_prototypes"]
        normalized["pcm_prototype_tau"] = BASE_PARAMS["pcm_prototype_tau"]
        normalized["pcm_prototype_mix"] = BASE_PARAMS["pcm_prototype_mix"]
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


def load_existing(
    summary_csv: Path, metric: str
) -> Tuple[set, Optional[Dict[str, object]], int]:
    done = set()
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
        "trial",
        "stage",
        "status",
        "returncode",
        "mse",
        "mae",
        "duration_sec",
        "param_key",
        "log_file",
        "command",
    ] + PARAM_ORDER
    need_header = not summary_csv.exists() or summary_csv.stat().st_size == 0
    with summary_csv.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if need_header:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in fields})


def write_best(out_dir: Path, best_row: Dict[str, object], metric: str) -> None:
    params = {key: best_row[key] for key in PARAM_ORDER}
    best_txt = out_dir / "best_result.txt"
    best_json = out_dir / "best_result.json"

    lines = [
        "Best weather search result",
        f"selected_metric: {metric}",
        f"trial: {best_row['trial']}",
        f"stage: {best_row['stage']}",
        f"mse: {best_row['mse']}",
        f"mae: {best_row['mae']}",
        f"log_file: {best_row['log_file']}",
        "",
        "params:",
    ]
    lines.extend(f"  --{key} {params[key]}" for key in PARAM_ORDER)
    lines.extend(["", "command:", str(best_row["command"]), ""])
    best_txt.write_text("\n".join(lines))
    best_json.write_text(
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
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def best_params_from_row(row: Optional[Dict[str, object]]) -> Dict[str, object]:
    if not row:
        return normalize_params(BASE_PARAMS)
    return normalize_params({key: cast_param(key, str(row[key])) for key in PARAM_ORDER})


def build_command(
    args: argparse.Namespace,
    params: MutableMapping[str, object],
    trial: int,
    checkpoints_dir: Path,
) -> List[str]:
    params = normalize_params(params)
    run_id = f"t{trial:04d}"
    cmd: List[str] = [
        sys.executable,
        "-u",
        "run.py",
        "--task_name",
        "long_term_forecast",
        "--is_training",
        str(args.is_training),
        "--root_path",
        "./data",
        "--data_path",
        "weather.csv",
        "--model_id",
        f"weather_search_{args.seq_len}_{args.pred_len}_{run_id}",
        "--model",
        "TimeFilter",
        "--data",
        "custom",
        "--features",
        "M",
        "--seq_len",
        str(args.seq_len),
        "--label_len",
        str(args.label_len),
        "--pred_len",
        str(args.pred_len),
        "--e_layers",
        str(params["e_layers"]),
        "--d_layers",
        "1",
        "--factor",
        "3",
        "--enc_in",
        "21",
        "--dec_in",
        "21",
        "--c_out",
        "21",
        "--des",
        f"{args.des_prefix}_{run_id}",
        "--learning_rate",
        str(params["learning_rate"]),
        "--batch_size",
        str(args.batch_size),
        "--train_epochs",
        str(args.epochs),
        "--d_model",
        str(params["d_model"]),
        "--d_ff",
        str(params["d_ff"]),
        "--alpha",
        str(params["alpha"]),
        "--pos",
        str(args.pos),
        "--itr",
        "1",
        "--gpu",
        str(args.gpu),
        "--checkpoints",
        str(checkpoints_dir),
    ]

    search_only = {"e_layers", "d_model", "d_ff", "learning_rate", "alpha"}
    for key in PARAM_ORDER:
        if key not in search_only:
            cmd.extend([f"--{key}", str(params[key])])
    return cmd


def run_trial(
    args: argparse.Namespace,
    logs_dir: Path,
    checkpoints_dir: Path,
    trial: int,
    stage: str,
    params: MutableMapping[str, object],
) -> Dict[str, object]:
    params = normalize_params(params)
    log_path = logs_dir / f"trial_{trial:04d}_{stage}.log"
    cmd = build_command(args, params, trial, checkpoints_dir)
    command_text = shlex.join(cmd)
    row: Dict[str, object] = {
        "trial": trial,
        "stage": stage,
        "status": "dry_run" if args.dry_run else "failed",
        "returncode": "",
        "mse": "",
        "mae": "",
        "duration_sec": "",
        "param_key": params_key(params),
        "log_file": str(log_path),
        "command": command_text,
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
            cmd,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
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
    row["returncode"] = returncode
    row["duration_sec"] = f"{duration:.1f}"
    if returncode == 0 and last_metrics is not None:
        row["status"] = "ok"
        row["mse"] = last_metrics[0]
        row["mae"] = last_metrics[1]
        print(
            f"[trial {trial:04d}] ok mse={last_metrics[0]:.6f} "
            f"mae={last_metrics[1]:.6f} time={duration:.1f}s"
        )
    else:
        row["status"] = "failed"
        print(f"[trial {trial:04d}] failed rc={returncode} log={log_path}")
    return row


def coordinate_stages() -> Iterator[Tuple[str, List[Dict[str, object]]]]:
    coupled = [
        {"use_frequency_filter": ff, "use_temporal_filter": tf}
        for ff in GRIDS["use_frequency_filter"]
        for tf in GRIDS["use_temporal_filter"]
    ]
    for key in [
        "e_layers",
        "alpha",
        "patch_len",
        "dropout",
        "pcm_strength",
        "pcm_num_prototypes",
        "pcm_prototype_tau",
        "pcm_prototype_mix",
    ]:
        yield key, [{key: value} for value in GRIDS[key]]
    yield "patch_filter_switches", coupled
    yield "num_freq_heads", [{"num_freq_heads": value} for value in GRIDS["num_freq_heads"]]
    yield "filter_scale", [{"filter_scale": value} for value in GRIDS["filter_scale"]]


def run_candidates(
    args: argparse.Namespace,
    candidates: Iterable[Tuple[str, Dict[str, object]]],
    out_dir: Path,
    logs_dir: Path,
    checkpoints_dir: Path,
    done: set,
    best: Optional[Dict[str, object]],
    start_trial: int,
    trial_budget: Optional[int] = None,
) -> Tuple[Optional[Dict[str, object]], int, int]:
    summary_csv = out_dir / "summary.csv"
    trial = start_trial
    new_trials = 0
    limit = trial_budget if trial_budget is not None else args.max_trials

    for stage, params in candidates:
        key = params_key(params)
        if key in done:
            continue
        if limit and new_trials >= limit:
            break
        trial += 1
        row = run_trial(args, logs_dir, checkpoints_dir, trial, stage, params)
        append_summary(summary_csv, row)
        new_trials += 1
        if row["status"] == "ok":
            done.add(key)
            if best is None or float(row[args.metric]) < float(best[args.metric]):
                best = row
                write_best(out_dir, best, args.metric)
                print(f"[trial {trial:04d}] new best {args.metric}={row[args.metric]}")

    return best, trial, new_trials


def main() -> None:
    args = parse_args()
    if args.device is not None:
        args.cuda_visible_devices = args.device
    apply_fixed_params(parse_fixed_params(args.fix))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or (
        ROOT / "search_results" / f"weather_test_coordinate_{timestamp}"
    )
    logs_dir = out_dir / "logs"
    checkpoints_dir = out_dir / "checkpoints"
    logs_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = out_dir / "summary.csv"
    done, best, max_trial = load_existing(summary_csv, args.metric)
    print(f"output_dir: {out_dir}")
    print(f"existing ok trials: {len(done)}")
    print("GRIDS:")
    for key in PARAM_ORDER:
        print(f"  {key}: {GRIDS[key]}")

    current = best_params_from_row(best)
    total_new = 0
    for round_idx in range(args.rounds):
        print(f"[coordinate round {round_idx + 1}/{args.rounds}]")
        for stage, variants in coordinate_stages():
            remaining = args.max_trials - total_new if args.max_trials else None
            if remaining is not None and remaining <= 0:
                break
            candidates = (
                (stage, normalize_params({**current, **variant}))
                for variant in variants
            )
            best, max_trial, new_trials = run_candidates(
                args,
                candidates,
                out_dir,
                logs_dir,
                checkpoints_dir,
                done,
                best,
                max_trial,
                remaining,
            )
            total_new += new_trials
            current = best_params_from_row(best)
            if args.max_trials and total_new >= args.max_trials:
                break
        if args.max_trials and total_new >= args.max_trials:
            break

    if best is not None:
        write_best(out_dir, best, args.metric)
        print(f"best {args.metric}: {best[args.metric]}")
        print(f"best_result: {out_dir / 'best_result.txt'}")
    else:
        print("No successful trial yet.")


if __name__ == "__main__":
    main()