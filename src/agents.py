"""
Agents for eMARL Framework
==========================
Multi-agent implementations for entanglement-assisted reinforcement learning.

Agents:
1. QuantumCHSHAgent - Agent for CHSH game with trainable quantum circuit
2. ClassicalCHSHAgent - Classical baseline agent for comparison
3. NoiseAwareAgent - Quantum agent with automatic classical fallback
4. BeamformingAgent - Agent for Cell-Free MIMO coordination

Author: eMARL Research Team
"""

import numpy as np
from typing import Optional, Tuple, List, Dict
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import evaluation

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, DensityMatrix
from qiskit_aer import AerSimulator


# =============================================================================
# CHSH Quantum Agent
# =============================================================================

class QuantumCHSHAgent(nn.Module):
    """
    Quantum agent for the CHSH game.
    
    Each agent learns measurement angles that, when combined with shared
    entanglement, produce correlated outputs that win the CHSH game with
    probability > 0.75 (the classical limit).
    
    Architecture:
    - Input: Binary observation (x or y)
    - Processing: Classical neural network outputs rotation angle
    - Quantum: Apply rotation to shared entangled qubit
    - Output: Measurement outcome (0 or 1)
    """
    
    def __init__(
        self,
        agent_id: str = "alice",
        hidden_dim: int = 16,
        learning_rate: float = 0.01
    ):
        """
        Initialize CHSH quantum agent.
        
        Args:
            agent_id: "alice" (qubit 0) or "bob" (qubit 1)
            hidden_dim: Hidden layer dimension
            learning_rate: Learning rate for optimizer
        """
        super().__init__()
        
        self.agent_id = agent_id
        self.qubit_idx = 0 if agent_id == "alice" else 1
        
        # Neural network to output rotation angle
        self.policy_net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh()  # Output in [-1, 1]
        )
        
        # Optimizer
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
    
    def get_angle(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Get rotation angle from observation.
        
        Args:
            obs: Binary observation [batch_size, 1]
            
        Returns:
            angle: Rotation angle in [-π, π]
        """
        return self.policy_net(obs) * np.pi
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass to get angle."""
        return self.get_angle(obs)


class ClassicalCHSHAgent(nn.Module):
    """
    Classical baseline agent for CHSH game.
    
    Uses a deterministic or learned classical strategy.
    Cannot exceed the 75% classical limit.
    """
    
    def __init__(
        self,
        agent_id: str = "alice",
        strategy: str = "learned"  # "always0", "random", "learned"
    ):
        """
        Initialize classical agent.
        
        Args:
            agent_id: "alice" or "bob"
            strategy: Classical strategy to use
        """
        super().__init__()
        
        self.agent_id = agent_id
        self.strategy = strategy
        
        if strategy == "learned":
            # Learnable lookup table: 2 inputs -> 2 outputs
            self.policy = nn.Parameter(torch.rand(2, 2))
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Get action probabilities.
        
        Args:
            obs: Binary observation [batch_size]
            
        Returns:
            probs: Action probabilities [batch_size, 2]
        """
        if self.strategy == "always0":
            return torch.zeros_like(obs).long()
        elif self.strategy == "random":
            return torch.randint(0, 2, obs.shape)
        else:
            # Learned lookup
            obs_idx = obs.long()
            logits = self.policy[obs_idx]
            return torch.softmax(logits, dim=-1)


# =============================================================================
# Joint CHSH Policy (for training both agents together)
# =============================================================================

class JointCHSHPolicy(nn.Module):
    """
    Joint policy for both CHSH agents.
    
    Manages the shared entanglement and individual policies for Alice and Bob.
    Provides methods for training and evaluation.
    """
    
    def __init__(
        self,
        hidden_dim: int = 32,
        noise_prob: float = 0.0,
        learning_rate: float = 0.01
    ):
        """
        Initialize joint CHSH policy.
        
        Args:
            hidden_dim: Hidden dimension for policy networks
            noise_prob: Depolarizing noise probability
            learning_rate: Learning rate
        """
        super().__init__()
        
        self.noise_prob = noise_prob
        
        # Alice's policy: maps x ∈ {0, 1} to angle θ_A
        self.alice_net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh()
        )
        
        # Bob's policy: maps y ∈ {0, 1} to angle θ_B
        self.bob_net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh()
        )
        
        # Optimizer
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        
        # For tracking
        self.training_history = []
    
    def get_angles(
        self, 
        x: torch.Tensor, 
        y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get rotation angles for both agents.
        
        Args:
            x: Alice's inputs [batch_size]
            y: Bob's inputs [batch_size]
            
        Returns:
            theta_a: Alice's angles [batch_size]
            theta_b: Bob's angles [batch_size]
        """
        x_input = x.float().unsqueeze(-1)
        y_input = y.float().unsqueeze(-1)
        
        theta_a = self.alice_net(x_input).squeeze(-1) * np.pi
        theta_b = self.bob_net(y_input).squeeze(-1) * np.pi
        
        return theta_a, theta_b
    
    def compute_correlation(
        self, 
        theta_a: torch.Tensor, 
        theta_b: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute ZZ correlation using quantum mechanics.
        
        For a Bell state |Φ+⟩ = (|00⟩ + |11⟩)/√2, after local rotations:
        ⟨ZZ⟩ = cos(θ_A - θ_B)
        
        This is exact for noiseless case.
        """
        # Analytical formula for Bell state ZZ correlation
        angle_diff = theta_a - theta_b
        correlation = torch.cos(angle_diff)
        
        # Apply noise effect
        if self.noise_prob > 0:
            # For depolarizing noise: ⟨ZZ⟩' = (1-p)⟨ZZ⟩
            correlation = (1 - self.noise_prob) * correlation
        
        return correlation
    
    def compute_chsh_reward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        correlation: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute reward based on CHSH winning condition.
        
        Winning condition: a ⊕ b = x ∧ y
        
        For correlation approach:
        - If x·y = 0: want a = b, so want positive correlation
        - If x·y = 1: want a ≠ b, so want negative correlation
        """
        target_parity = (x * y).float()
        
        # Reward: positive correlation when target=0, negative when target=1
        reward = torch.where(
            target_parity == 0,
            correlation,  # Want high correlation
            -correlation  # Want anti-correlation
        )
        
        return reward
    
    def forward(
        self, 
        x: torch.Tensor, 
        y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass: compute correlations and rewards.
        
        Args:
            x: Alice's inputs [batch_size]
            y: Bob's inputs [batch_size]
            
        Returns:
            correlation: ZZ correlation values
            reward: CHSH rewards
        """
        theta_a, theta_b = self.get_angles(x, y)
        correlation = self.compute_correlation(theta_a, theta_b)
        reward = self.compute_chsh_reward(x, y, correlation)
        
        return correlation, reward
    
    def train_step(self, batch_size: int = 64) -> Dict[str, float]:
        """
        Perform one training step.
        
        Returns:
            Dict with loss and win_rate
        """
        self.optimizer.zero_grad()
        
        # Sample inputs uniformly
        x = torch.randint(0, 2, (batch_size,))
        y = torch.randint(0, 2, (batch_size,))
        
        # Compute rewards
        _, reward = self.forward(x, y)
        
        # Loss: negative expected reward
        loss = -reward.mean()
        
        # Backprop
        loss.backward()
        self.optimizer.step()
        
        # Compute win rate (rigorous probabilistic definition)
        # Reward is the correlation term (-1 to 1) aligned with the target
        # Win probability = (1 + correlation) / 2
        # This correctly maps correlation 1.0 -> 100% win, 0.0 -> 50% win (random), -1.0 -> 0% win
        win_rate = ((reward + 1) / 2).mean().item()
        
        return {"loss": loss.item(), "win_rate": win_rate}
    
    def evaluate(self, n_samples: int = 10000, seed: Optional[int] = None) -> Dict[str, float]:
        """
        Evaluate current policy using the CANONICAL evaluation protocol.
        
        This uses sampled binary bits and the rigorous CHSH Bell parameter S.
        """
        def policy_fn(x, y):
            with torch.no_grad():
                x_tensor = torch.tensor([x])
                y_tensor = torch.tensor([y])
                theta_a, theta_b = self.get_angles(x_tensor, y_tensor)
                
                # Sample binary outcomes from correlation E = cos(theta_A - theta_B)
                corr = self.compute_correlation(theta_a, theta_b)
                p_same = (1 + corr.item()) / 2
                same = np.random.rand() < p_same
                
                a = np.random.randint(0, 2)
                b = a if same else 1 - a
                return a, b

        # Use canonical evaluator
        return evaluation.evaluate_chsh_policy(policy_fn, n_episodes=n_samples, seed=seed)


# =============================================================================
# Noise-Aware Agent
# =============================================================================

class NoiseAwareAgent(nn.Module):
    """
    Quantum agent with automatic fallback to classical policy.
    
    Key feature: If entanglement fidelity drops below threshold,
    the agent switches to a classical policy to maintain performance.
    
    This implements the Lagrangian penalty formulation:
    J(θ) = E[R] - λ·(1 - F(ρ))
    """
    
    def __init__(
        self,
        agent_id: str = "alice",
        hidden_dim: int = 32,
        fidelity_threshold: float = 0.5,
        lambda_penalty: float = 0.1
    ):
        """
        Initialize noise-aware agent.
        
        Args:
            agent_id: Agent identifier
            hidden_dim: Hidden layer dimension
            fidelity_threshold: Below this, use classical policy
            lambda_penalty: Lagrangian multiplier for fidelity penalty
        """
        super().__init__()
        
        self.agent_id = agent_id
        self.fidelity_threshold = fidelity_threshold
        self.lambda_penalty = lambda_penalty
        
        # Quantum policy
        self.quantum_policy = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh()
        )
        
        # Classical fallback: DETERMINISTIC optimal strategy
        # For CHSH, optimal classical achieves 75% by always outputting 0
        # We keep this as a placeholder for compatibility, but override in get_classical_action
        self.classical_policy = None  # Not used - we use deterministic strategy
    
    def should_use_quantum(self, fidelity: float) -> bool:
        """Determine if quantum policy should be used."""
        return fidelity >= self.fidelity_threshold
    
    def get_quantum_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Get rotation angle for quantum policy."""
        return self.quantum_policy(obs.float().unsqueeze(-1)).squeeze(-1) * np.pi
    
    def get_classical_action(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Get deterministic optimal classical action.
        
        Optimal CHSH classical strategy: always output 0.
        This achieves exactly 75% win rate (the classical limit).
        """
        # Return 0 for all inputs (optimal classical strategy)
        return torch.zeros_like(obs, dtype=torch.long)
    
    def forward(
        self, 
        obs: torch.Tensor, 
        fidelity: float = 1.0
    ) -> Tuple[torch.Tensor, bool]:
        """
        Get action based on fidelity.
        
        Returns:
            action: Either rotation angle (quantum) or action probs (classical)
            used_quantum: Whether quantum policy was used
        """
        if self.should_use_quantum(fidelity):
            return self.get_quantum_action(obs), True
        else:
            return self.get_classical_action(obs), False
    
    def compute_penalized_reward(
        self, 
        reward: torch.Tensor, 
        fidelity: float
    ) -> torch.Tensor:
        """
        Compute reward with Lagrangian fidelity penalty.
        
        J(θ) = E[R] - λ·(1 - F(ρ))
        """
        penalty = self.lambda_penalty * (1.0 - fidelity)
        return reward - penalty


# =============================================================================
# Beamforming Agent for Cell-Free MIMO
# =============================================================================

class BeamformingAgent(nn.Module):
    """
    Agent for distributed beamforming coordination.
    
    Uses entanglement-assisted coordination to select orthogonal beams
    without explicit signaling between access points.
    
    Architecture:
    1. Encode local CSI into quantum rotation
    2. Measure shared entangled state
    3. Use measurement outcome to select beam/precoding
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        n_beams: int = 4
    ):
        """
        Initialize beamforming agent.
        
        Args:
            obs_dim: Dimension of local CSI observation
            action_dim: Dimension of precoding vector output
            hidden_dim: Hidden layer dimension
            n_beams: Number of discrete beam options
        """
        super().__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_beams = n_beams
        
        # Actor: outputs precoding vector
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()
        )
        
        # Critic: estimates value
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Quantum angle encoder for coordination
        self.quantum_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh()
        )
    
    def get_quantum_angle(self, obs: torch.Tensor) -> torch.Tensor:
        """Get rotation angle for quantum coordination."""
        return self.quantum_encoder(obs) * np.pi
    
    def get_action(
        self, 
        obs: torch.Tensor,
        quantum_measurement: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Get precoding action.
        
        Args:
            obs: Local CSI observation
            quantum_measurement: Result of quantum measurement (optional)
            
        Returns:
            action: Precoding vector
        """
        action = self.actor(obs)
        
        # Modulate action based on quantum measurement if available
        if quantum_measurement is not None:
            # Use measurement to bias beam selection
            action = action * (1 + 0.5 * quantum_measurement.unsqueeze(-1))
        
        return action
    
    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Get value estimate."""
        return self.critic(obs)
    
    def forward(
        self, 
        obs: torch.Tensor,
        quantum_measurement: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Returns:
            action: Precoding vector
            value: Value estimate
        """
        action = self.get_action(obs, quantum_measurement)
        value = self.get_value(obs)
        return action, value


# =============================================================================
# MADDPG Centralized Critic for Multi-Agent Training
# =============================================================================

class MADDPGCritic(nn.Module):
    """
    Centralized critic for MADDPG training.
    
    Sees global state (all observations) and all actions.
    Used during centralized training, while execution is decentralized.
    """
    
    def __init__(
        self,
        n_agents: int,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256
    ):
        """
        Initialize MADDPG critic.
        
        Args:
            n_agents: Number of agents
            obs_dim: Observation dimension per agent
            action_dim: Action dimension per agent
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        total_input_dim = n_agents * (obs_dim + action_dim)
        
        self.network = nn.Sequential(
            nn.Linear(total_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(
        self, 
        observations: List[torch.Tensor], 
        actions: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        Compute Q-value for joint state-action.
        
        Args:
            observations: List of observations per agent
            actions: List of actions per agent
            
        Returns:
            q_value: Joint Q-value
        """
        # Concatenate all observations and actions
        combined = torch.cat(observations + actions, dim=-1)
        return self.network(combined)


# =============================================================================
# Training Utilities
# =============================================================================

def train_chsh_agents(
    n_epochs: int = 1000,
    batch_size: int = 64,
    hidden_dim: int = 32,
    noise_prob: float = 0.0,
    learning_rate: float = 0.01,
    verbose: bool = True
) -> Tuple[JointCHSHPolicy, Dict]:
    """
    Train joint CHSH policy to break classical limit.
    
    Args:
        n_epochs: Number of training epochs
        batch_size: Batch size per epoch
        hidden_dim: Hidden dimension
        noise_prob: Depolarizing noise probability
        learning_rate: Learning rate
        verbose: Print progress
        
    Returns:
        policy: Trained policy
        history: Training history
    """
    policy = JointCHSHPolicy(
        hidden_dim=hidden_dim,
        noise_prob=noise_prob,
        learning_rate=learning_rate
    )
    
    history = {"loss": [], "win_rate": [], "chsh_S": []}
    
    for epoch in range(n_epochs):
        metrics = policy.train_step(batch_size)
        history["win_rate"].append(metrics["win_rate"])
        history["loss"].append(metrics["loss"])
        
        if epoch % 100 == 0:
            eval_metrics = policy.evaluate()
            history["chsh_S"].append(eval_metrics["chsh_S"])
            
            if verbose:
                print(f"Epoch {epoch}: Win Rate = {metrics['win_rate']:.2%}, "
                      f"CHSH = {eval_metrics['chsh_S']:.4f}")
    
    # Final evaluation
    final_eval = policy.evaluate()
    if verbose:
        print(f"\nFinal: Win Rate = {final_eval['win_rate']:.2%}, "
              f"CHSH = {final_eval['chsh_S']:.4f}")
        print(f"Classical limit: 75%, Quantum limit: ~85.4%")
    
    return policy, history


def train_with_noise_sweep(
    noise_levels: List[float],
    n_epochs: int = 500,
    batch_size: int = 64,
    verbose: bool = True
) -> Dict[float, Dict]:
    """
    Train agents across different noise levels.
    
    Args:
        noise_levels: List of noise probabilities to test
        n_epochs: Training epochs per noise level
        batch_size: Batch size
        verbose: Print progress
        
    Returns:
        results: Dict mapping noise level to performance
    """
    results = {}
    
    for p in noise_levels:
        if verbose:
            print(f"\n{'='*50}")
            print(f"Training with noise p = {p:.2f}")
            print(f"{'='*50}")
        
        policy, history = train_chsh_agents(
            n_epochs=n_epochs,
            batch_size=batch_size,
            noise_prob=p,
            verbose=verbose
        )
        
        final_eval = policy.evaluate()
        results[p] = {
            "win_rate": final_eval["win_rate"],
            "chsh_S": final_eval["chsh_S"],
            "history": history
        }
    
    return results


# =============================================================================
# Test Functions
# =============================================================================

def test_chsh_agents():
    """Test CHSH agent training."""
    print("Testing JointCHSHPolicy training...")
    
    policy, history = train_chsh_agents(
        n_epochs=500,
        batch_size=64,
        verbose=True
    )
    
    final_win_rate = history["win_rate"][-1]
    assert final_win_rate > 0.75, f"Failed to exceed classical limit: {final_win_rate}"
    print(f"\nTest passed! Final win rate: {final_win_rate:.2%}")


def test_noise_aware_agent():
    """Test noise-aware agent fallback mechanism."""
    print("\nTesting NoiseAwareAgent...")
    
    agent = NoiseAwareAgent(fidelity_threshold=0.5)
    
    # Test with high fidelity (should use quantum)
    obs = torch.tensor([0, 1, 0, 1])
    action, used_quantum = agent(obs, fidelity=0.8)
    assert used_quantum == True, "Should use quantum with high fidelity"
    print(f"High fidelity (0.8): used_quantum = {used_quantum}")
    
    # Test with low fidelity (should use classical)
    action, used_quantum = agent(obs, fidelity=0.3)
    assert used_quantum == False, "Should use classical with low fidelity"
    print(f"Low fidelity (0.3): used_quantum = {used_quantum}")
    
    print("NoiseAwareAgent test passed!")


def test_beamforming_agent():
    """Test beamforming agent."""
    print("\nTesting BeamformingAgent...")
    
    obs_dim = 16
    action_dim = 16
    agent = BeamformingAgent(obs_dim, action_dim)
    
    obs = torch.randn(8, obs_dim)
    action, value = agent(obs)
    
    assert action.shape == (8, action_dim), f"Wrong action shape: {action.shape}"
    assert value.shape == (8, 1), f"Wrong value shape: {value.shape}"
    
    # Test with quantum measurement
    measurement = torch.randint(0, 2, (8,)).float() * 2 - 1  # {-1, 1}
    action_q, _ = agent(obs, quantum_measurement=measurement)
    
    print("BeamformingAgent test passed!")


if __name__ == "__main__":
    test_chsh_agents()
    test_noise_aware_agent()
    test_beamforming_agent()
    print("\nAll agent tests passed!")
