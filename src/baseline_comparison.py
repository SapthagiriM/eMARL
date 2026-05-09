"""
Baseline Comparison Experiments
================================
Comprehensive comparison between eMARL and classical MARL baselines.

Experiments:
1. CHSH game performance comparison
2. Communication cost analysis
3. Scalability with noise
4. Statistical significance testing

Author: eMARL Research Team
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import torch
from scipy import stats
from dataclasses import dataclass
import json
import os
from datetime import datetime

from agents import JointCHSHPolicy, train_chsh_agents
from baselines import (
    IndependentLearnersPolicy,
    CommNetPolicy,
    TarMACPolicy,
    SharedRandomnessPolicy,
    train_baseline_chsh,
    compare_all_baselines
)


@dataclass
class BaselineComparisonConfig:
    """Configuration for baseline comparison experiments."""
    seed: int = 42
    n_runs: int = 50  # R1-#2: increased from 10/20 to reduce SEM on high-variance baselines (Independent, TarMAC)
    n_epochs: int = 1000
    batch_size: int = 64
    hidden_dim: int = 64
    learning_rate: float = 0.01
    noise_levels: Tuple = (0.0, 0.1, 0.2, 0.3, 0.4)
    save_dir: str = "results"


def set_seeds(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_chsh_comparison(
    config: BaselineComparisonConfig,
    verbose: bool = True
) -> Dict:
    """
    Run comprehensive CHSH game comparison.
    
    Compares:
    - eMARL (Quantum)
    - CommNet (Learned Communication)
    - TarMAC (Targeted Communication)
    - SharedRandomness (Classical Correlation)
    - IndependentLearners (No Coordination)
    
    Returns:
        results: Comprehensive comparison results
    """
    if verbose:
        print("="*70)
        print("COMPREHENSIVE MARL BASELINE COMPARISON")
        print("="*70)
    
    methods = {
        "eMARL": {"type": "quantum", "color": "#2E86AB"},
        "CommNet": {"type": "baseline", "color": "#E94F37"},
        "TarMAC": {"type": "baseline", "color": "#FB8500"},
        "SharedRandom": {"type": "baseline", "color": "#7209B7"},
        "Independent": {"type": "baseline", "color": "#999999"}
    }
    
    results = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "n_runs": config.n_runs,
            "n_epochs": config.n_epochs,
            "batch_size": config.batch_size
        },
        "classical_limit": 0.75,
        "quantum_limit": 0.854,
        "methods": {}
    }
    
    # 1. Train eMARL (Quantum)
    if verbose:
        print(f"\n{'='*50}")
        print("Training eMARL (Quantum Entanglement)")
        print(f"{'='*50}")
    
    emarl_results = []
    emarl_histories = []
    
    for run in range(config.n_runs):
        set_seeds(config.seed + run)
        
        policy, history = train_chsh_agents(
            n_epochs=config.n_epochs,
            batch_size=config.batch_size,
            hidden_dim=config.hidden_dim,
            learning_rate=config.learning_rate,
            verbose=verbose and run == 0
        )
        
        eval_result = policy.evaluate(n_samples=5000)
        emarl_results.append(eval_result["win_rate"])
        emarl_histories.append(history)
        
        if verbose:
            print(f"Run {run+1}: {eval_result['win_rate']:.2%}")
    
    results["methods"]["eMARL"] = {
        "win_rates": emarl_results,
        "mean": float(np.mean(emarl_results)),
        "std": float(np.std(emarl_results)),
        "comm_cost": 0.0,  # Zero classical communication
        "representative_history": emarl_histories[0]["win_rate"]
    }
    
    # 2. Train CommNet
    if verbose:
        print(f"\n{'='*50}")
        print("Training CommNet (Learned Communication)")
        print(f"{'='*50}")
    
    commnet_results = []
    commnet_histories = []
    commnet_comm_costs = []
    
    for run in range(config.n_runs):
        set_seeds(config.seed + run)
        
        policy = CommNetPolicy(
            n_agents=2, obs_dim=1, action_dim=2,
            hidden_dim=config.hidden_dim,
            learning_rate=config.learning_rate
        )
        
        history = {"win_rate": [], "comm_cost": []}
        
        for epoch in range(config.n_epochs):
            x = torch.randint(0, 2, (config.batch_size,))
            y = torch.randint(0, 2, (config.batch_size,))
            observations = [x.float(), y.float()]
            
            actions, log_probs, comm_info = policy.commnet.get_actions(observations)
            
            a, b = actions[0], actions[1]
            target = (x & y)
            output = (a ^ b)
            wins = (output == target)
            rewards = wins.float()
            
            metrics = policy.train_step(observations, rewards)
            
            history["win_rate"].append(wins.float().mean().item())
            history["comm_cost"].append(comm_info["total_comm_cost"])
        
        final_win_rate = np.mean(history["win_rate"][-50:])
        final_comm_cost = np.mean(history["comm_cost"][-50:])
        
        commnet_results.append(final_win_rate)
        commnet_histories.append(history)
        commnet_comm_costs.append(final_comm_cost)
        
        if verbose:
            print(f"Run {run+1}: {final_win_rate:.2%} (comm: {final_comm_cost:.2f})")
    
    results["methods"]["CommNet"] = {
        "win_rates": commnet_results,
        "mean": float(np.mean(commnet_results)),
        "std": float(np.std(commnet_results)),
        "comm_cost": float(np.mean(commnet_comm_costs)),
        "representative_history": commnet_histories[0]["win_rate"]
    }
    
    # 3. Train TarMAC
    if verbose:
        print(f"\n{'='*50}")
        print("Training TarMAC (Targeted Communication)")
        print(f"{'='*50}")
    
    tarmac_results = []
    tarmac_histories = []
    
    for run in range(config.n_runs):
        set_seeds(config.seed + run)
        
        policy = TarMACPolicy(
            n_agents=2, obs_dim=1, action_dim=2,
            hidden_dim=config.hidden_dim,
            learning_rate=config.learning_rate
        )
        
        history = {"win_rate": []}
        
        for epoch in range(config.n_epochs):
            x = torch.randint(0, 2, (config.batch_size,))
            y = torch.randint(0, 2, (config.batch_size,))
            observations = [x.float(), y.float()]
            
            actions, log_probs, _ = policy.tarmac.get_actions(observations)
            
            a, b = actions[0], actions[1]
            target = (x & y)
            output = (a ^ b)
            wins = (output == target)
            rewards = wins.float()
            
            policy.train_step(observations, rewards)
            history["win_rate"].append(wins.float().mean().item())
        
        final_win_rate = np.mean(history["win_rate"][-50:])
        tarmac_results.append(final_win_rate)
        tarmac_histories.append(history)
        
        if verbose:
            print(f"Run {run+1}: {final_win_rate:.2%}")
    
    results["methods"]["TarMAC"] = {
        "win_rates": tarmac_results,
        "mean": float(np.mean(tarmac_results)),
        "std": float(np.std(tarmac_results)),
        "comm_cost": 1.0,  # Full communication
        "representative_history": tarmac_histories[0]["win_rate"]
    }
    
    # 4. SharedRandomness - DETERMINISTIC OPTIMAL CLASSICAL STRATEGY
    # This is NOT trained - it uses the known optimal strategy (always output 0,0)
    # which achieves exactly 75% win rate (the classical limit)
    if verbose:
        print(f"\n{'='*50}")
        print("Evaluating SharedRandomness (Optimal Classical)")
        print(f"{'='*50}")
    
    shared_results = []
    shared_histories = []
    
    for run in range(config.n_runs):
        set_seeds(config.seed + run)
        
        # Deterministic evaluation with optimal classical strategy
        # Optimal strategy: both agents always output 0
        # This wins when x AND y = 0 (3/4 of cases)
        n_eval_games = config.n_epochs * config.batch_size
        
        wins = 0
        for _ in range(n_eval_games):
            x, y = np.random.randint(0, 2, 2)
            a, b = 0, 0  # Optimal classical strategy
            target = x & y
            if (a ^ b) == target:
                wins += 1
        
        win_rate = wins / n_eval_games
        shared_results.append(win_rate)
        # Flat history since no training
        shared_histories.append({"win_rate": [0.75] * config.n_epochs})
        
        if verbose:
            print(f"Run {run+1}: {win_rate:.2%}")
    
    results["methods"]["SharedRandom"] = {
        "win_rates": shared_results,
        "mean": float(np.mean(shared_results)),
        "std": float(np.std(shared_results)),
        "comm_cost": 0.0,  # Pre-shared randomness is offline resource, NOT online signaling
        "representative_history": shared_histories[0]["win_rate"]
    }
    
    # 5. Train Independent Learners
    if verbose:
        print(f"\n{'='*50}")
        print("Training Independent Learners (No Coordination)")
        print(f"{'='*50}")
    
    independent_results = []
    independent_histories = []
    
    for run in range(config.n_runs):
        set_seeds(config.seed + run)
        
        policy = IndependentLearnersPolicy(
            n_agents=2, obs_dim=1, action_dim=2,
            hidden_dim=config.hidden_dim,
            learning_rate=config.learning_rate
        )
        
        history = {"win_rate": []}
        
        for epoch in range(config.n_epochs):
            x = torch.randint(0, 2, (config.batch_size,))
            y = torch.randint(0, 2, (config.batch_size,))
            observations = [x.float(), y.float()]
            
            actions, log_probs = policy(observations)
            
            a, b = actions[0], actions[1]
            target = (x & y)
            output = (a ^ b)
            wins = (output == target)
            rewards = wins.float()
            
            policy.train_step(observations, rewards)
            history["win_rate"].append(wins.float().mean().item())
        
        final_win_rate = np.mean(history["win_rate"][-50:])
        independent_results.append(final_win_rate)
        independent_histories.append(history)
        
        if verbose:
            print(f"Run {run+1}: {final_win_rate:.2%}")
    
    results["methods"]["Independent"] = {
        "win_rates": independent_results,
        "mean": float(np.mean(independent_results)),
        "std": float(np.std(independent_results)),
        "comm_cost": 0.0,
        "representative_history": independent_histories[0]["win_rate"]
    }
    
    # Statistical comparisons
    results["statistical_tests"] = {}
    
    # Compare eMARL vs each baseline
    for baseline in ["CommNet", "TarMAC", "SharedRandom", "Independent"]:
        t_stat, p_value = stats.ttest_ind(
            results["methods"]["eMARL"]["win_rates"],
            results["methods"][baseline]["win_rates"]
        )
        
        # Cohen's d effect size
        pooled_std = np.sqrt(
            (np.var(results["methods"]["eMARL"]["win_rates"]) + 
             np.var(results["methods"][baseline]["win_rates"])) / 2
        )
        cohens_d = (
            np.mean(results["methods"]["eMARL"]["win_rates"]) - 
            np.mean(results["methods"][baseline]["win_rates"])
        ) / pooled_std if pooled_std > 0 else 0
        
        # Absolute effect size (more interpretable than Cohen's d for deterministic baselines)
        absolute_diff = np.mean(results["methods"]["eMARL"]["win_rates"]) - np.mean(results["methods"][baseline]["win_rates"])
        
        results["statistical_tests"][f"eMARL_vs_{baseline}"] = {
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "cohens_d": float(cohens_d),
            "significant": p_value < 0.05,
            # More interpretable metrics
            "absolute_difference_pp": float(absolute_diff * 100),  # Percentage points
            "emarl_exceeds_classical_75": bool(np.mean(results["methods"]["eMARL"]["win_rates"]) > 0.75)
        }
    
    # Summary
    if verbose:
        print(f"\n{'='*70}")
        print("RESULTS SUMMARY")
        print(f"{'='*70}")
        print(f"{'Method':<20} {'Win Rate':<15} {'Comm Cost':<15} {'vs Classical'}")
        print("-"*70)
        
        for method, data in results["methods"].items():
            vs_classical = "✓ EXCEEDS" if data["mean"] > 0.75 else "✗ Below"
            print(f"{method:<20} {data['mean']:.2%} ± {data['std']:.2%}    "
                  f"{data['comm_cost']:.2f}           {vs_classical}")
        
        print("-"*70)
        print(f"Classical Limit: 75%")
        print(f"Quantum (Tsirelson) Limit: ~85.4%")
        
        # Clearer statistical summary
        emarl_mean = results["methods"]["eMARL"]["mean"]
        print(f"\n** eMARL exceeds classical (75%) by {(emarl_mean - 0.75) * 100:.1f} percentage points **")
        
        print(f"\n{'='*70}")
        print("STATISTICAL SIGNIFICANCE (eMARL vs Baselines)")
        print(f"{'='*70}")
        
        for test_name, test_data in results["statistical_tests"].items():
            sig = "***" if test_data["p_value"] < 0.001 else ("**" if test_data["p_value"] < 0.01 else ("*" if test_data["p_value"] < 0.05 else ""))
            diff_pp = test_data["absolute_difference_pp"]
            print(f"{test_name}: Δ={diff_pp:+.1f}pp, p={test_data['p_value']:.2e} {sig}")
    
    return results


def run_noise_comparison(
    config: BaselineComparisonConfig,
    verbose: bool = True
) -> Dict:
    """
    Compare methods under different noise levels.
    
    Tests how each method degrades with quantum decoherence / channel noise.
    """
    if verbose:
        print("\n" + "="*70)
        print("NOISE ROBUSTNESS COMPARISON")
        print("="*70)
    
    results = {"noise_levels": list(config.noise_levels), "methods": {}}
    
    for method_name in ["eMARL", "CommNet", "TarMAC"]:
        results["methods"][method_name] = []
        
        for noise in config.noise_levels:
            if verbose:
                print(f"\n{method_name} at noise={noise:.2f}")
            
            win_rates = []
            
            for run in range(min(config.n_runs, 3)):  # Fewer runs for speed
                set_seeds(config.seed + run)
                
                if method_name == "eMARL":
                    policy, _ = train_chsh_agents(
                        n_epochs=config.n_epochs // 2,
                        noise_prob=noise,
                        verbose=False
                    )
                    eval_result = policy.evaluate()
                    win_rates.append(eval_result["win_rate"])
                else:
                    policy, history = train_baseline_chsh(
                        method_name.lower() if method_name != "CommNet" else "commnet",
                        n_epochs=config.n_epochs // 2,
                        verbose=False
                    )
                    win_rates.append(np.mean(history["win_rate"][-50:]))
            
            results["methods"][method_name].append({
                "noise": noise,
                "mean": float(np.mean(win_rates)),
                "std": float(np.std(win_rates))
            })
            
            if verbose:
                print(f"  Win Rate: {np.mean(win_rates):.2%}")
    
    return results


def save_comparison_results(results: Dict, filepath: str):
    """Save comparison results to JSON."""
    import numpy as np
    
    def convert_numpy(obj):
        """Recursively convert numpy types to Python types."""
        if isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(item) for item in obj]
        elif isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    
    # Filter out non-serializable items and convert
    serializable = {}
    for key, value in results.items():
        if key == "methods":
            serializable["methods"] = {}
            for method, data in value.items():
                serializable["methods"][method] = {
                    k: convert_numpy(v) for k, v in data.items() 
                    if k != "representative_history"
                }
        else:
            serializable[key] = convert_numpy(value)
    
    with open(filepath, 'w') as f:
        json.dump(serializable, f, indent=2)


def run_quick_comparison(verbose: bool = True) -> Dict:
    """Run a quick comparison with minimal configuration."""
    config = BaselineComparisonConfig(
        n_runs=3,
        n_epochs=200
    )
    return run_chsh_comparison(config, verbose)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="MARL Baseline Comparison")
    parser.add_argument("--quick", action="store_true", help="Quick test mode")
    parser.add_argument("--n_runs", type=int, default=50, help="Number of runs (R1-#2)")
    parser.add_argument("--epochs", type=int, default=1000, help="Training epochs")
    
    args = parser.parse_args()
    
    if args.quick:
        results = run_quick_comparison()
    else:
        config = BaselineComparisonConfig(
            n_runs=args.n_runs,
            n_epochs=args.epochs
        )
        results = run_chsh_comparison(config)
    
    # Save results
    os.makedirs("results", exist_ok=True)
    filepath = f"results/baseline_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    save_comparison_results(results, filepath)
    print(f"\nResults saved to {filepath}")
