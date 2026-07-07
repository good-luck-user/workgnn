#!/usr/bin/env python3
"""Small entry point for drawing a prediction figure from one config file."""

from __future__ import annotations

from pathlib import Path

from plot_ettm1_comparison import main as plot_main


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# =========================
# User config area
# =========================
# Change only this path for the common workflow.
# The default config uses the ETTm1 pred96 best_result parameters.
CONFIG_PATH = PROJECT_ROOT / "prediction_comparison" / "configs" / "ettm1_pred96_best.json"

# Optional command-line overrides. Most users can leave this empty.
# Example:
# EXTRA_ARGS = ["--sample-index", "300", "--filename", "case_300"]
EXTRA_ARGS: list[str] = []


def main() -> None:
    plot_main(["--config", str(CONFIG_PATH), *EXTRA_ARGS])


if __name__ == "__main__":
    main()
