#!/usr/bin/env python
"""
eMARL: Entanglement-Assisted Multi-Agent Reinforcement Learning
for 6G Edge Coordination

Main Entry Point
=================

Usage:
    python run_experiments.py                     # Run all experiments
    python run_experiments.py --phase 1           # Run Phase 1 only
    python run_experiments.py --phase 2b          # Photon-loss robustness (R1-#4)
    python run_experiments.py --quick_test        # Quick validation
    python run_experiments.py --generate_figures  # Generate figures only
    python run_experiments.py --baselines         # Run baseline comparison

Author: eMARL Research Team
"""

import argparse
import builtins as _builtins
import os
import re as _re
from datetime import datetime


# -----------------------------------------------------------------------------
# Timestamp every major print (epoch/run/phase headers etc.) for nohup logs.
# Pure separator lines ("===", "---", "***", whitespace) are passed through
# unchanged so the visual structure of the log is preserved. Leading newlines
# are kept before the timestamp so blank-line spacing still works.
# -----------------------------------------------------------------------------
_orig_print = _builtins.print
_SEP_ONLY = _re.compile(r"^[\s=\-*_]+$")


def _ts_print(*args, **kwargs):
    sep = kwargs.get("sep", " ")
    end = kwargs.get("end", "\n")
    file = kwargs.get("file", None)
    flush = kwargs.get("flush", True)  # always flush -> good behavior under nohup
    msg = sep.join(str(a) for a in args)
    if not msg or _SEP_ONLY.match(msg):
        _orig_print(*args, sep=sep, end=end, file=file, flush=flush)
        return
    leading = ""
    body = msg
    while body.startswith("\n"):
        leading += "\n"
        body = body[1:]
    ts = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
    _orig_print(f"{leading}{ts} {body}", end=end, file=file, flush=flush)


_builtins.print = _ts_print

from experiments import (
    ExperimentConfig,
    run_phase1_experiment,
    run_phase2_experiment,
    run_phase2b_loss_experiment,
    run_phase3_experiment,
    run_all_experiments,
    run_quick_test
)
from baseline_comparison import (
    BaselineComparisonConfig,
    run_chsh_comparison,
    run_quick_comparison,
    save_comparison_results
)
from visualization import (
    generate_all_publication_figures as generate_all_figures,
    plot_baseline_comparison_suite as plot_baseline_comparison_bar,
    plot_training_convergence_comparison as plot_baseline_convergence,
    plot_statistical_analysis as plot_statistical_significance
)


def run_with_baselines(config: ExperimentConfig, verbose: bool = True):
    """
    Run all experiments including baseline comparisons.
    
    Args:
        config: Experiment configuration
        verbose: Print progress
        
    Returns:
        all_results: Combined results dictionary
    """
    # Run main eMARL experiments
    print("\n" + "="*70)
    print("PART 1: eMARL FRAMEWORK EXPERIMENTS")
    print("="*70)
    
    emarl_results = run_all_experiments(
        config,
        save_results=True,
        verbose=verbose
    )
    
    # Run baseline comparisons
    print("\n" + "="*70)
    print("PART 2: MARL BASELINE COMPARISON")
    print("="*70)
    
    baseline_config = BaselineComparisonConfig(
        n_runs=config.n_runs,
        n_epochs=config.chsh_epochs,
        batch_size=64,
        hidden_dim=64,
        learning_rate=0.01
    )
    
    baseline_results = run_chsh_comparison(baseline_config, verbose=verbose)
    
    # Combined results
    all_results = {
        "timestamp": datetime.now().isoformat(),
        "emarl": emarl_results,
        "baselines": baseline_results
    }
    
    return all_results


def run_quick_with_baselines(verbose: bool = True):
    """
    Run quick test including baseline comparisons.
    
    Args:
        verbose: Print progress
        
    Returns:
        all_results: Combined results dictionary
    """
    # Run quick eMARL test
    print("\n" + "="*70)
    print("QUICK TEST: eMARL FRAMEWORK")
    print("="*70)
    
    emarl_results = run_quick_test(verbose=verbose)
    
    # Run quick baseline comparison
    print("\n" + "="*70)
    print("QUICK TEST: MARL BASELINES")
    print("="*70)
    
    baseline_results = run_quick_comparison(verbose=verbose)
    
    return {
        "timestamp": datetime.now().isoformat(),
        "emarl": emarl_results,
        "baselines": baseline_results
    }


def generate_baseline_figures(baseline_results: dict, output_dir: str = "figures"):
    """
    Generate all baseline comparison figures.
    
    Args:
        baseline_results: Baseline comparison results
        output_dir: Directory to save figures
    """
    os.makedirs(output_dir, exist_ok=True)
    
    paths = []
    
    # Bar chart comparison
    path = os.path.join(output_dir, "baseline_comparison_bar.png")
    plot_baseline_comparison_bar(baseline_results, save_path=path, show=False)
    paths.append(path)
    
    # Convergence comparison
    path = os.path.join(output_dir, "baseline_convergence.png")
    plot_baseline_convergence(baseline_results, save_path=path, show=False)
    paths.append(path)
    
    # Statistical significance / Figure 6 of the manuscript.
    # Filename matches manuscript reference (\ref{fig:statistical_analysis}).
    path = os.path.join(output_dir, "statistical_analysis.png")
    plot_statistical_significance(baseline_results, save_path=path, show=False)
    paths.append(path)
    
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="eMARL: Entanglement-Assisted Multi-Agent Reinforcement Learning"
    )
    
    parser.add_argument(
        "--phase", type=str, default="0",
        choices=["0", "1", "2", "2b", "3"],
        help="Which phase to run (0=all, 1/2/3=specific phase, 2b=photon-loss [R1-#4])"
    )
    parser.add_argument(
        "--quick_test", action="store_true",
        help="Run quick test with minimal configuration"
    )
    parser.add_argument(
        "--baselines", action="store_true",
        help="Include MARL baseline comparisons"
    )
    parser.add_argument(
        "--baselines_only", action="store_true",
        help="Run only baseline comparison (skip eMARL phases)"
    )
    parser.add_argument(
        "--generate_figures", action="store_true",
        help="Generate figures only (requires previous results)"
    )
    parser.add_argument(
        "--n_runs", type=int, default=50,
        help="Number of independent runs for statistics (reviewer R1-#2: increased from 20 to 50)"
    )
    parser.add_argument(
        "--epochs", type=int, default=1000,
        help="Training epochs per run"
    )
    parser.add_argument(
        "--save_dir", type=str, default="results",
        help="Directory to save results"
    )
    parser.add_argument(
        "--no_save", action="store_true",
        help="Don't save results to disk"
    )
    parser.add_argument(
        "--verbose", action="store_true", default=True,
        help="Print detailed progress"
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print("eMARL: Entanglement-Assisted Multi-Agent Reinforcement Learning")
    print("for Latency-Critical 6G Edge Networks")
    print("="*70)
    print(f"\nStarted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    baseline_results = None
    emarl_results = None
    
    if args.quick_test:
        if args.baselines or args.baselines_only:
            print("\nRunning quick test with baselines...")
            results = run_quick_with_baselines(verbose=args.verbose)
            emarl_results = results.get("emarl", {})
            baseline_results = results.get("baselines", {})
        else:
            print("\nRunning quick test...")
            emarl_results = run_quick_test(verbose=args.verbose)
        
    elif args.baselines_only:
        print("\nRunning baseline comparison only...")
        baseline_config = BaselineComparisonConfig(
            n_runs=args.n_runs,
            n_epochs=args.epochs
        )
        baseline_results = run_chsh_comparison(baseline_config, verbose=args.verbose)
        
    elif args.generate_figures:
        print("\nGenerating figures from synthetic data...")
        emarl_results = {"phases": {}, "summary": {}}
        baseline_results = {"methods": {}, "statistical_tests": {}}
        
    else:
        config = ExperimentConfig(
            n_runs=args.n_runs,
            chsh_epochs=args.epochs,
            save_dir=args.save_dir
        )
        
        if args.baselines:
            print("\nRunning all experiments with baselines...")
            results = run_with_baselines(config, verbose=args.verbose)
            emarl_results = results.get("emarl", {})
            baseline_results = results.get("baselines", {})
        elif args.phase == "0":
            print("\nRunning all experiments...")
            emarl_results = run_all_experiments(
                config,
                save_results=not args.no_save,
                verbose=args.verbose
            )
        elif args.phase == "1":
            print("\nRunning Phase 1: CHSH Game...")
            emarl_results = run_phase1_experiment(config, verbose=args.verbose)
        elif args.phase == "2":
            print("\nRunning Phase 2: Depolarizing Noise Robustness...")
            emarl_results = run_phase2_experiment(config, verbose=args.verbose)
        elif args.phase == "2b":
            print("\nRunning Phase 2b: Photon-Loss Robustness (R1-#4)...")
            emarl_results = run_phase2b_loss_experiment(config, verbose=args.verbose)
        elif args.phase == "3":
            print("\nRunning Phase 3: Beamforming Coordination...")
            emarl_results = run_phase3_experiment(config, verbose=args.verbose)
    
    # Generate figures
    print("\n" + "-"*50)
    print("Generating publication figures...")
    os.makedirs("figures", exist_ok=True)
    
    paths = []
    
    # eMARL phase figures
    if emarl_results and isinstance(emarl_results, dict) and "phases" in emarl_results:
        phase_paths = generate_all_figures(emarl_results, output_dir="figures", show=False)
        paths.extend(phase_paths)
        print(f"Generated {len(phase_paths)} eMARL figures")
    
    # Baseline comparison figures
    if baseline_results:
        baseline_paths = generate_baseline_figures(baseline_results, output_dir="figures")
        paths.extend(baseline_paths)
        print(f"Generated {len(baseline_paths)} baseline comparison figures")
        
        # Save baseline results
        if not args.no_save:
            os.makedirs(args.save_dir, exist_ok=True)
            filepath = os.path.join(
                args.save_dir, 
                f"baseline_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            )
            save_comparison_results(baseline_results, filepath)
            print(f"Saved baseline results to {filepath}")
    
    print(f"\nTotal figures generated: {len(paths)}")
    for p in paths:
        print(f"  - {p}")
    
    print("\n" + "="*70)
    print("EXPERIMENT COMPLETE")
    print("="*70)
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Print summary
    print("\n📊 Results Summary:")
    
    if emarl_results and isinstance(emarl_results, dict) and "summary" in emarl_results:
        summary = emarl_results["summary"]
        print(f"\n  eMARL Framework:")
        print(f"    Phase 1 - Quantum Advantage: {'✓' if summary.get('phase1_quantum_advantage') else '✗'}")
        print(f"    Phase 1 - Win Rate: {summary.get('phase1_win_rate', 0):.1%}")
        print(f"    Phase 3 - eMARL Efficiency: {summary.get('phase3_emarl_efficiency', 0):.1%}")
    
    if baseline_results and "methods" in baseline_results:
        print(f"\n  Baseline Comparison:")
        for method, data in baseline_results["methods"].items():
            win_rate = data.get("mean", 0)
            vs_classical = "✓" if win_rate > 0.75 else "✗"
            print(f"    {method}: {win_rate:.1%} {vs_classical}")


if __name__ == "__main__":
    main()
