import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib as mpl
import numpy as np
import pandas as pd
import torch


mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DATASETS = {
    "electricity": {"path": "data/electricity.csv", "target": "OT"},
    "ECL": {"path": "data/electricity.csv", "target": "OT"},
    "traffic": {"path": "data/traffic.csv", "target": "OT"},
    "weather": {"path": "data/weather.csv", "target": "OT"},
    "ETTh1": {"path": "data/ETTh1.csv", "target": "OT"},
    "ETTh2": {"path": "data/ETTh2.csv", "target": "OT"},
    "ETTm1": {"path": "data/ETTm1.csv", "target": "OT"},
    "ETTm2": {"path": "data/ETTm2.csv", "target": "OT"},
    "PEMS03": {"path": "data/PEMS03.npz"},
    "PEMS04": {"path": "data/PEMS04.npz"},
    "PEMS07": {"path": "data/PEMS07.npz"},
    "PEMS08": {"path": "data/PEMS08.npz"},
}

GRID_COLOR = "#33283F"


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from layers.PPCG_layers import PCMGraphMask  # noqa: E402


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.linewidth": 0.8,
})


def normalize_argv(argv):
    return [("--" + arg if "=" in arg and not arg.startswith("-") else arg) for arg in argv]


def load_window(name, seq_len, start, max_channels):
    if name not in DATASETS:
        raise ValueError(f"Unknown data={name}. Available: {', '.join(DATASETS)}")
    spec = DATASETS[name]
    path = ROOT / spec["path"]
    if path.suffix == ".npz":
        raw = np.load(path, allow_pickle=True)["data"]
        values = raw[:, :, 0] if raw.ndim == 3 else raw
        columns = [str(i) for i in range(values.shape[1])]
    else:
        df = pd.read_csv(path)
        df = df.drop(columns=[c for c in ("date",) if c in df.columns])
        values = df.astype("float32").values
        columns = [str(c) for c in df.columns]

    if max_channels > 0:
        values = values[:, :max_channels]
        columns = columns[:max_channels]
    if start + seq_len > len(values):
        raise ValueError(f"start + seq_len exceeds data length: {start} + {seq_len} > {len(values)}")

    x = torch.tensor(values[start:start + seq_len], dtype=torch.float32).unsqueeze(0)
    mean = x.mean(dim=1, keepdim=True)
    std = x.var(dim=1, keepdim=True, unbiased=False).add(1e-5).sqrt()
    x = (x - mean) / std
    return x.permute(0, 2, 1).contiguous(), columns


def load_pcm_weights(masker, checkpoint):
    if checkpoint is None:
        return
    state = torch.load(checkpoint, map_location="cpu")
    state = state.get("model", state.get("model_state_dict", state))
    prefix = "backbone.pcm_graph_mask."
    own = masker.state_dict()
    picked = {}
    for name in own:
        key = prefix + name
        if key in state and tuple(state[key].shape) == tuple(own[name].shape):
            picked[name] = state[key]
    if not picked:
        raise ValueError("No compatible PPCG pcm_graph_mask weights found in checkpoint.")
    masker.load_state_dict({**own, **picked})


def controlled_edges(length, num_patches, patch_graph):
    token_ids = torch.arange(length)
    patch_ids = token_ids % num_patches
    eye = torch.eye(length, dtype=torch.bool)
    if patch_graph == "same_patch":
        return (patch_ids[:, None] == patch_ids[None, :]) & (~eye)
    if patch_graph == "all_patches":
        return ~eye
    raise ValueError(f"Unsupported pcm_patch_graph={patch_graph}")


def matrix_to_heatmap(mask, num_patches, patch_graph, show_uncontrolled, vmin, vmax):
    n = mask.shape[0]
    controlled = controlled_edges(n, num_patches, patch_graph).numpy()
    values = mask.numpy()
    heatmap = values.copy()

    controlled_values = values[controlled]
    visible_values = controlled_values if controlled_values.size else values.reshape(-1)
    low = np.quantile(visible_values, 0.02) if vmin is None else vmin
    high = values.diagonal().max() if vmax is None else vmax
    if high <= low:
        high = low + 1e-6

    if not show_uncontrolled:
        eye = np.eye(n, dtype=bool)
        heatmap[(~controlled) & (~eye)] = low
    np.fill_diagonal(heatmap, high)
    return heatmap, low, high


def plot_mask(mask, columns, args, out_base):
    n_vars = len(columns)
    num_patches = args.seq_len // args.patch_len
    heatmap, vmin, vmax = matrix_to_heatmap(
        mask,
        num_patches,
        args.pcm_patch_graph,
        args.show_uncontrolled,
        args.vmin,
        args.vmax,
    )

    width = 4.2 if mask.shape[0] <= 120 else 5.4
    fig, ax = plt.subplots(figsize=(width + 0.25, width), dpi=220)
    im = ax.imshow(
        heatmap,
        cmap=args.cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    ax.set_title(
        f"PPCM compatibility mask C_patch\n"
        f"{args.data}: {n_vars} channels x {num_patches} patches",
        pad=6,
    )
    ax.set_xlabel("N = channels x patches")
    ax.set_ylabel("N = channels x patches")
    ax.set_xticks([])
    ax.set_yticks([])

    for pos in range(0, mask.shape[0] + 1, num_patches):
        ax.axhline(pos - 0.5, color=GRID_COLOR, lw=0.35, alpha=0.65)
        ax.axvline(pos - 0.5, color=GRID_COLOR, lw=0.35, alpha=0.65)

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("Mask strength", rotation=90, labelpad=6)
    cbar.ax.tick_params(length=2, width=0.5, labelsize=6)
    fig.tight_layout(pad=0.4)

    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight", dpi=600)
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def build_args():
    parser = argparse.ArgumentParser(description="Plot PPCG PPCM final compatibility mask.")
    parser.add_argument("--data", default="electricity", choices=sorted(DATASETS))
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--patch_len", type=int, default=32)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max_channels", type=int, default=32, help="0 means all channels")
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--pcm_strength", type=float, default=0.5)
    parser.add_argument("--pcm_tau", type=float, default=1.0)
    parser.add_argument("--pcm_hard", type=int, default=0)
    parser.add_argument("--pcm_patch_graph", choices=["same_patch", "all_patches"], default="same_patch")
    parser.add_argument("--pcm_eval_threshold", type=float, default=0.0)
    parser.add_argument("--pcm_num_prototypes", type=int, default=8)
    parser.add_argument("--pcm_prototype_tau", type=float, default=0.7)
    parser.add_argument("--pcm_prototype_mix", type=float, default=1.0)
    parser.add_argument("--cmap", type=str, default="magma",
                        help="matplotlib colormap, e.g. magma, inferno, plasma")
    parser.add_argument("--show_uncontrolled", action="store_true",
                        help="draw raw values for edges outside pcm_patch_graph")
    parser.add_argument("--vmin", type=float, default=None)
    parser.add_argument("--vmax", type=float, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="draw/ppcm_mask_fig/outputs")
    return parser.parse_args(normalize_argv(sys.argv[1:]))


def main():
    args = build_args()
    if args.seq_len % args.patch_len != 0:
        raise ValueError("seq_len must be divisible by patch_len for PPCG patch tokens.")

    patch_series, columns = load_window(args.data, args.seq_len, args.start, args.max_channels)
    n_vars = patch_series.shape[1]
    num_patches = args.seq_len // args.patch_len
    length = n_vars * num_patches

    masker = PCMGraphMask(
        seq_len=args.seq_len,
        n_vars=n_vars,
        n_heads=args.n_heads,
        num_patches=num_patches,
        patch_len=args.patch_len,
        tau=args.pcm_tau,
        hard=bool(args.pcm_hard),
        strength=args.pcm_strength,
        patch_graph=args.pcm_patch_graph,
        eval_threshold=args.pcm_eval_threshold,
        num_prototypes=args.pcm_num_prototypes,
        prototype_tau=args.pcm_prototype_tau,
        prototype_mix=args.pcm_prototype_mix,
    )
    load_pcm_weights(masker, args.checkpoint)
    masker.eval()

    with torch.no_grad():
        pcm_mask = masker(patch_series, length, is_training=False)[0, 0].cpu()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_base = out_dir / f"{args.data}_C_patch_c{n_vars}_p{num_patches}"
    plot_mask(pcm_mask, columns, args, out_base)
    print(f"saved: {out_base.with_suffix('.png')}")
    print(f"saved: {out_base.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
