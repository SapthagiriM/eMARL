#!/usr/bin/env python3
"""
Regenerate all publication figures from previously-saved result JSONs.

No experiment is re-run; this script only loads results/*.json and calls
the plotting functions in visualization.py.

Usage:
    python regenerate_figures.py
    python regenerate_figures.py --emarl results/results_<TS>.json \
                                 --baselines results/baseline_comparison_<TS>.json \
                                 --output_dir figures
"""

import argparse
import glob
import json
import os
import sys
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # headless safety

from visualization import (  # noqa: E402
    generate_all_publication_figures,
    plot_statistical_analysis,
    plot_baseline_comparison_suite,
    plot_training_convergence_comparison,
    plot_noise_analysis_detailed,
)


def _latest(pattern: str) -> Optional[str]:
    """Return the lexicographically last (i.e. newest) file matching pattern."""
    matches = sorted(glob.glob(pattern))
    return matches[-1] if matches else None


def main():
    parser = argparse.ArgumentParser(
        description="Regenerate eMARL figures from saved JSON results "
                    "(no experiments are re-run)."
    )
    parser.add_argument(
        "--emarl", type=str, default=None,
        help="Path to eMARL phases results JSON. "
             "Default: newest results/results_*.json"
    )
    parser.add_argument(
        "--baselines", type=str, default=None,
        help="Path to baseline comparison JSON. "
             "Default: newest results/baseline_comparison_*.json"
    )
    parser.add_argument(
        "--output_dir", type=str, default="figures",
        help="Directory where regenerated figures are written."
    )
    args = parser.parse_args()

    emarl_path = args.emarl or _latest("results/results_*.json")
    baseline_path = args.baselines or _latest(
        "results/baseline_comparison_*.json"
    )

    if not emarl_path:
        sys.exit("No eMARL results JSON found. Pass --emarl explicitly.")
    if not baseline_path:
        sys.exit("No baseline comparison JSON found. Pass --baselines explicitly.")

    print(f"eMARL results : {emarl_path}")
    print(f"Baselines     : {baseline_path}")
    print(f"Output dir    : {args.output_dir}")

    with open(emarl_path) as f:
        emarl = json.load(f)
    with open(baseline_path) as f:
        baselines = json.load(f)

    os.makedirs(args.output_dir, exist_ok=True)

    # Phase figures + 3-panel noise figure (with phase 2b)
    phase_paths = generate_all_publication_figures(
        emarl, output_dir=args.output_dir, show=False
    )
    print(f"  generated {len(phase_paths)} phase figures")

    # Baseline-comparison figures (driven by REAL baseline_results data)
    bar_path = os.path.join(args.output_dir, "baseline_comparison_bar.png")
    plot_baseline_comparison_suite(baselines, save_path=bar_path, show=False)
    print(f"  + {bar_path}")

    conv_path = os.path.join(args.output_dir, "baseline_convergence.png")
    plot_training_convergence_comparison(baselines, save_path=conv_path,
                                         show=False)
    print(f"  + {conv_path}")

    # Canonical Figure 6 of the manuscript
    stats_path = os.path.join(args.output_dir, "statistical_analysis.png")
    plot_statistical_analysis(baselines, save_path=stats_path, show=False)
    print(f"  + {stats_path}")

    print("\nDone. All figures regenerated from saved JSON; no experiments rerun.")


if __name__ == "__main__":
    main()
