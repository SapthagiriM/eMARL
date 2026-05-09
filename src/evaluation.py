"""
Unified Evaluation Protocol for eMARL Framework
================================================
Standardized evaluation functions used by ALL methods to ensure
fair, reproducible, and scientifically valid comparisons.

This module implements:
1. True CHSH Bell parameter (S) computation from sampled binary outcomes
2. Rigorous win rate measurement
3. Correlation matrix computation
4. Unified interface for all baselines

Author: eMARL Research Team
"""

import numpy as np
from typing import Dict, Tuple, Callable, Optional
import torch


# =============================================================================
# CHSH Evaluation Protocol
# =============================================================================

def evaluate_chsh_policy(
    policy_fn: Callable[[int, int], Tuple[int, int]],
    n_episodes: int = 10000,
    seed: Optional[int] = None
) -> Dict[str, float]:
    """
    Unified CHSH evaluation for all methods.
    
    This is the CANONICAL evaluation function that all methods must use.
    It ensures:
    - True sampled binary outcomes (not continuous expectations)
    - Correct CHSH Bell parameter S computation
    - Fair comparison across all baselines
    
    Args:
        policy_fn: Function (x, y) -> (a, b) returning binary actions {0, 1}
        n_episodes: Number of games to evaluate
        seed: Random seed for reproducibility
        
    Returns:
        Dict with:
            - win_rate: Fraction of games won
            - chsh_S: Bell parameter |S| (classical ≤ 2, quantum ≤ 2.828)
            - E00, E01, E10, E11: Correlation values
    """
    if seed is not None:
        np.random.seed(seed)
    
    wins = 0
    E = np.zeros((2, 2))
    counts = np.zeros((2, 2), dtype=int)
    
    for _ in range(n_episodes):
        # Sample random inputs
        x, y = np.random.randint(0, 2, 2)
        
        # Get binary actions from policy
        a, b = policy_fn(x, y)
        
        # Ensure actions are binary
        a = int(a) % 2
        b = int(b) % 2
        
        # Win condition: a ⊕ b = x ∧ y
        target = x & y
        if (a ^ b) == target:
            wins += 1
        
        # Correlation: E[(-1)^a × (-1)^b | x, y]
        outcome = ((-1) ** a) * ((-1) ** b)
        E[x, y] += outcome
        counts[x, y] += 1
    
    # Normalize correlations
    E = E / np.maximum(counts, 1)
    
    # CHSH Bell parameter: S = E[0,0] + E[0,1] + E[1,0] - E[1,1]
    # This is the standard CHSH formula for testing Bell inequality violation
    # Classical bound: |S| ≤ 2, Quantum bound: |S| ≤ 2√2 ≈ 2.828
    S = E[0, 0] + E[0, 1] + E[1, 0] - E[1, 1]
    
    return {
        "win_rate": wins / n_episodes,
        "chsh_S": abs(S),
        "E00": float(E[0, 0]),
        "E01": float(E[0, 1]),
        "E10": float(E[1, 0]),
        "E11": float(E[1, 1]),
        "n_episodes": n_episodes
    }


def evaluate_quantum_policy(
    get_angles_fn: Callable[[int, int], Tuple[float, float]],
    noise_prob: float = 0.0,
    n_episodes: int = 10000,
    seed: Optional[int] = None
) -> Dict[str, float]:
    """
    Evaluate a quantum policy that outputs measurement angles.
    
    For Bell state |Φ+⟩ = (|00⟩ + |11⟩)/√2:
    - P(a=b | θ_A, θ_B) = cos²((θ_A - θ_B)/2)
    - E[(-1)^a(-1)^b] = cos(θ_A - θ_B)
    
    Args:
        get_angles_fn: Function (x, y) -> (θ_A, θ_B) returning angles
        noise_prob: Depolarizing noise probability
        n_episodes: Number of games
        seed: Random seed
        
    Returns:
        Same format as evaluate_chsh_policy
    """
    if seed is not None:
        np.random.seed(seed)
    
    wins = 0
    E = np.zeros((2, 2))
    counts = np.zeros((2, 2), dtype=int)
    
    for _ in range(n_episodes):
        x, y = np.random.randint(0, 2, 2)
        
        # Get angles from policy
        theta_a, theta_b = get_angles_fn(x, y)
        
        # Compute correlation for Bell state |Φ+⟩
        # For Ry rotations on Alice and Bob's qubits of |Φ+⟩:
        # E[(-1)^a(-1)^b] = cos(θ_A - θ_B)
        angle_diff = theta_a - theta_b
        ideal_correlation = np.cos(angle_diff)
        
        # Apply depolarizing noise
        if noise_prob > 0:
            ideal_correlation *= (1 - noise_prob)
        
        # Sample binary outcomes from correlation
        # P(a = b) = (1 + correlation) / 2
        p_same = (1 + ideal_correlation) / 2
        same = np.random.rand() < p_same
        
        # Generate correlated bits
        a = np.random.randint(0, 2)
        b = a if same else 1 - a
        
        # Win condition
        target = x & y
        if (a ^ b) == target:
            wins += 1
        
        # Record correlation
        outcome = ((-1) ** a) * ((-1) ** b)
        E[x, y] += outcome
        counts[x, y] += 1
    
    # Normalize
    E = E / np.maximum(counts, 1)
    S = E[0, 0] + E[0, 1] + E[1, 0] - E[1, 1]
    
    return {
        "win_rate": wins / n_episodes,
        "chsh_S": abs(S),
        "E00": float(E[0, 0]),
        "E01": float(E[0, 1]),
        "E10": float(E[1, 0]),
        "E11": float(E[1, 1]),
        "n_episodes": n_episodes
    }


# =============================================================================
# Optimal Classical Strategies
# =============================================================================

def optimal_classical_strategy(x: int, y: int) -> Tuple[int, int]:
    """
    Optimal classical CHSH strategy achieving exactly 75%.
    
    Strategy: Both agents always output 0.
    Analysis:
        - When x·y = 0 (3/4 of cases): need a⊕b = 0, we get 0⊕0 = 0 ✓
        - When x·y = 1 (1/4 of cases): need a⊕b = 1, we get 0⊕0 = 0 ✗
    Win rate = 3/4 = 0.75
    """
    return 0, 0


def optimal_quantum_angles(x: int, y: int) -> Tuple[float, float]:
    """
    Optimal quantum measurement angles achieving Tsirelson bound (~85.4%).
    
    Using the convention where E(theta_A, theta_B) = cos(theta_A - theta_B)
    for Alice and Bob both applying Ry(theta) to a Bell state |Φ+>.
    
    Optimal settings for S = E00 + E01 + E10 - E11:
        Alice: x=0 -> 0, x=1 -> π/2
        Bob: y=0 -> π/4, y=1 -> -π/4
    """
    # Alice's angles
    # For S = E00 + E01 + E10 - E11 to reach 2√2
    if x == 0:
        theta_a = 0.0
    else:
        theta_a = np.pi / 2  # 90 degrees
    
    # Bob's angles
    if y == 0:
        theta_b = np.pi / 4  # 45 degrees
    else:
        theta_b = -np.pi / 4 # -45 degrees
    
    return theta_a, theta_b


def random_strategy(x: int, y: int) -> Tuple[int, int]:
    """
    Random strategy achieving exactly 50%.
    """
    return np.random.randint(0, 2), np.random.randint(0, 2)


# =============================================================================
# Verification Tests
# =============================================================================

def verify_classical_bound() -> Dict[str, float]:
    """Verify optimal classical strategy achieves 75%."""
    result = evaluate_chsh_policy(optimal_classical_strategy, n_episodes=100000, seed=42)
    
    expected_win_rate = 0.75
    expected_S = 2.0  # Classical bound
    
    assert abs(result["win_rate"] - expected_win_rate) < 0.01, \
        f"Classical win rate {result['win_rate']} != {expected_win_rate}"
    assert result["chsh_S"] <= 2.01, \
        f"Classical S = {result['chsh_S']} exceeds bound 2"
    
    return result


def verify_quantum_bound() -> Dict[str, float]:
    """Verify optimal quantum strategy achieves Tsirelson bound."""
    result = evaluate_quantum_policy(optimal_quantum_angles, n_episodes=100000, seed=42)
    
    expected_win_rate = np.cos(np.pi / 8) ** 2  # ≈ 0.854
    expected_S = 2 * np.sqrt(2)  # ≈ 2.828
    
    assert abs(result["win_rate"] - expected_win_rate) < 0.02, \
        f"Quantum win rate {result['win_rate']} != {expected_win_rate:.4f}"
    assert result["chsh_S"] > 2.7, \
        f"Quantum S = {result['chsh_S']} doesn't violate Bell inequality significantly"
    
    return result


def verify_random_baseline() -> Dict[str, float]:
    """Verify random strategy achieves 50%."""
    result = evaluate_chsh_policy(random_strategy, n_episodes=100000, seed=42)
    
    assert abs(result["win_rate"] - 0.50) < 0.02, \
        f"Random win rate {result['win_rate']} != 0.50"
    
    return result


# =============================================================================
# Test Suite
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Evaluation Protocol Verification")
    print("=" * 60)
    
    print("\n--- Testing Random Strategy ---")
    random_result = verify_random_baseline()
    print(f"Win Rate: {random_result['win_rate']:.4f} (expected: 0.50)")
    print(f"CHSH S: {random_result['chsh_S']:.4f} (expected: ~0)")
    
    print("\n--- Testing Optimal Classical Strategy ---")
    classical_result = verify_classical_bound()
    print(f"Win Rate: {classical_result['win_rate']:.4f} (expected: 0.75)")
    print(f"CHSH S: {classical_result['chsh_S']:.4f} (expected: ≤2)")
    
    print("\n--- Testing Optimal Quantum Strategy ---")
    quantum_result = verify_quantum_bound()
    print(f"Win Rate: {quantum_result['win_rate']:.4f} (expected: ~0.854)")
    print(f"CHSH S: {quantum_result['chsh_S']:.4f} (expected: ~2.828)")
    
    print("\n--- Correlation Matrix (Quantum) ---")
    print(f"E[0,0] = {quantum_result['E00']:.4f}")
    print(f"E[0,1] = {quantum_result['E01']:.4f}")
    print(f"E[1,0] = {quantum_result['E10']:.4f}")
    print(f"E[1,1] = {quantum_result['E11']:.4f}")
    
    print("\n" + "=" * 60)
    print("All verification tests passed!")
    print("=" * 60)
