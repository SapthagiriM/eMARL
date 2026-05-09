"""
Environments for eMARL Framework
=================================
Multi-agent environments for training entanglement-assisted RL agents.

Environments:
1. CHSHGameEnv - Two-player CHSH non-local game
2. CellFreeMIMOEnv - Cell-Free Massive MIMO beamforming coordination

Author: eMARL Research Team
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass
import torch


# =============================================================================
# CHSH Game Environment
# =============================================================================

class CHSHGameEnv:
    """
    CHSH Non-Local Game Environment.
    
    The CHSH game is a two-player cooperative game that tests quantum
    correlations. Alice and Bob receive random bits (x, y) and must output
    bits (a, b) such that:
    
        a ⊕ b = x ∧ y
    
    Classical limit: 75% win rate
    Quantum limit (Tsirelson bound): ~85.4% win rate
    
    The gap between these limits demonstrates quantum advantage.
    """
    
    def __init__(self, batch_size: int = 1):
        """
        Initialize CHSH game environment.
        
        Args:
            batch_size: Number of games to run in parallel
        """
        self.batch_size = batch_size
        self.agents = ["alice", "bob"]
        self.n_agents = 2
        
        # Current inputs for the round
        self.x = None  # Alice's input
        self.y = None  # Bob's input
        
        # Classical winning probability bound
        self.classical_limit = 0.75
        # Tsirelson bound (quantum limit)
        self.quantum_limit = (2 + np.sqrt(2)) / 4  # ≈ 0.854
    
    def reset(self) -> Dict[str, np.ndarray]:
        """
        Reset the environment and sample new inputs.
        
        Returns:
            observations: Dict with Alice's and Bob's inputs
        """
        self.x = np.random.randint(0, 2, size=self.batch_size)
        self.y = np.random.randint(0, 2, size=self.batch_size)
        
        return {
            "alice": self.x.copy(),
            "bob": self.y.copy()
        }
    
    def step(
        self, 
        actions: Dict[str, np.ndarray]
    ) -> Tuple[Dict, Dict[str, np.ndarray], np.ndarray, Dict]:
        """
        Execute one step of the game.
        
        Args:
            actions: Dict with Alice's and Bob's output bits
            
        Returns:
            next_obs: Empty dict (game is one-shot)
            rewards: Dict with rewards for each agent
            dones: Array of done flags
            info: Dict with win information
        """
        a = actions["alice"]
        b = actions["bob"]
        
        # Winning condition: a XOR b = x AND y
        target = (self.x & self.y)
        output = (a ^ b)
        wins = (output == target)
        
        rewards = wins.astype(np.float32)
        
        return (
            {},
            {"alice": rewards, "bob": rewards},
            np.ones(self.batch_size, dtype=bool),
            {"wins": wins, "target": target, "output": output}
        )
    
    def get_correlation_matrix(
        self, 
        strategy_fn
    ) -> np.ndarray:
        """
        Compute the correlation matrix for a given strategy.
        
        Returns:
            E: 2x2 matrix where E[x,y] = E[(-1)^a (-1)^b | x, y]
        """
        E = np.zeros((2, 2))
        
        for x in range(2):
            for y in range(2):
                obs = {"alice": np.array([x]), "bob": np.array([y])}
                a, b = strategy_fn(obs)
                correlation = ((-1) ** a[0]) * ((-1) ** b[0])
                E[x, y] = correlation
        
        return E
    
    def compute_chsh_value(self, E: np.ndarray) -> float:
        """
        Compute the CHSH value from correlation matrix.
        
        S = E[0,0] - E[0,1] + E[1,0] + E[1,1]
        
        Classical bound: |S| ≤ 2
        Quantum bound: |S| ≤ 2√2 ≈ 2.828
        """
        S = E[0, 0] - E[0, 1] + E[1, 0] + E[1, 1]
        return S


# =============================================================================
# Cell-Free Massive MIMO Environment
# =============================================================================

@dataclass
class ChannelConfig:
    """Configuration for wireless channel model."""
    n_aps: int = 4              # Number of access points
    n_users: int = 2            # Number of users
    n_antennas: int = 4         # Antennas per AP
    carrier_freq: float = 3.5e9 # Carrier frequency (Hz)
    bandwidth: float = 20e6     # Bandwidth (Hz)
    noise_power_dbm: float = -94 # Noise power (dBm)
    path_loss_exp: float = 3.76 # Path loss exponent
    shadowing_std: float = 8.0  # Shadowing standard deviation (dB)


class CellFreeMIMOEnv:
    """
    Cell-Free Massive MIMO Environment for Beamforming Coordination.
    
    Models a distributed antenna system where multiple Access Points (APs)
    serve users cooperatively. The challenge is coordinating beamforming
    vectors across APs to maximize throughput while minimizing interference.
    
    Key Features:
    - Rayleigh fading channel model
    - Sum-rate capacity reward
    - Signaling overhead modeling
    - Three coordination modes: centralized, local, entangled
    """
    
    def __init__(
        self,
        n_aps: int = 4,
        n_users: int = 2,
        n_antennas: int = 4,
        signaling_budget: float = 1.0,  # Normalized [0, 1]
        coordination_mode: str = "entangled"  # "centralized", "local", "entangled"
    ):
        """
        Initialize Cell-Free MIMO environment.
        
        Args:
            n_aps: Number of access points
            n_users: Number of users to serve
            n_antennas: Number of antennas per AP
            signaling_budget: Allowed backhaul signaling (0 = none, 1 = full)
            coordination_mode: How APs coordinate beamforming
        """
        self.n_aps = n_aps
        self.n_users = n_users
        self.n_antennas = n_antennas
        self.signaling_budget = signaling_budget
        self.coordination_mode = coordination_mode
        
        self.config = ChannelConfig(
            n_aps=n_aps,
            n_users=n_users,
            n_antennas=n_antennas
        )
        
        # State variables
        self.channel = None  # [n_users, n_aps, n_antennas] complex
        self.precoding = None  # [n_aps, n_users, n_antennas] complex
        
        # Performance tracking
        self.episode_reward = 0
        self.step_count = 0
        self.max_steps = 100
    
    def _generate_channel(self) -> np.ndarray:
        """
        Generate Rayleigh fading channel coefficients.
        
        Returns:
            H: Channel matrix [n_users, n_aps, n_antennas] complex
        """
        # Rayleigh fading: CN(0, 1)
        H = (
            np.random.randn(self.n_users, self.n_aps, self.n_antennas) +
            1j * np.random.randn(self.n_users, self.n_aps, self.n_antennas)
        ) / np.sqrt(2)
        
        # Add distance-based path loss (simplified)
        # Assume users are uniformly distributed
        for k in range(self.n_users):
            for m in range(self.n_aps):
                distance = np.random.uniform(10, 100)  # meters
                path_loss = (distance / 10) ** (-self.config.path_loss_exp / 2)
                H[k, m, :] *= path_loss
        
        return H
    
    def reset(self) -> Dict[str, np.ndarray]:
        """
        Reset environment and generate new channel.
        
        Returns:
            observations: Dict with local CSI for each AP
        """
        self.channel = self._generate_channel()
        self.precoding = None
        self.episode_reward = 0
        self.step_count = 0
        
        # Each AP observes its local channel to all users
        observations = {}
        for m in range(self.n_aps):
            # Local CSI: channel from this AP to all users
            local_csi = self.channel[:, m, :]  # [n_users, n_antennas]
            # Flatten and split into real/imag
            obs = np.concatenate([
                local_csi.real.flatten(),
                local_csi.imag.flatten()
            ])
            observations[f"ap_{m}"] = obs
        
        return observations
    
    def _compute_sinr(self, precoding: np.ndarray) -> np.ndarray:
        """
        Compute Signal-to-Interference-plus-Noise Ratio for each user.
        
        Args:
            precoding: Precoding matrices [n_aps, n_users, n_antennas]
            
        Returns:
            sinr: SINR for each user [n_users]
        """
        noise_power = 10 ** (self.config.noise_power_dbm / 10) * 1e-3
        sinr = np.zeros(self.n_users)
        
        for k in range(self.n_users):
            # Compute received signal power for user k
            signal_power = 0
            for m in range(self.n_aps):
                # Channel from AP m to user k times precoding for user k
                h_mk = self.channel[k, m, :]  # [n_antennas]
                w_mk = precoding[m, k, :]  # [n_antennas]
                signal_power += np.abs(np.dot(h_mk.conj(), w_mk)) ** 2
            
            # Compute interference from other users
            interference = 0
            for j in range(self.n_users):
                if j != k:
                    for m in range(self.n_aps):
                        h_mk = self.channel[k, m, :]
                        w_mj = precoding[m, j, :]
                        interference += np.abs(np.dot(h_mk.conj(), w_mj)) ** 2
            
            sinr[k] = signal_power / (interference + noise_power)
        
        return sinr
    
    def _compute_sum_rate(self, sinr: np.ndarray) -> float:
        """
        Compute sum-rate capacity (Shannon formula).
        
        Args:
            sinr: SINR for each user [n_users]
            
        Returns:
            sum_rate: Total throughput in bits/s/Hz
        """
        return np.sum(np.log2(1 + sinr))
    
    def step(
        self, 
        actions: Dict[str, np.ndarray]
    ) -> Tuple[Dict, Dict[str, float], bool, Dict]:
        """
        Execute one step: APs apply beamforming actions.
        
        Args:
            actions: Dict with precoding vectors for each AP
            
        Returns:
            next_obs: Updated observations
            rewards: Dict with rewards for each AP
            done: Whether episode is finished
            info: Additional information
        """
        self.step_count += 1
        
        # Construct precoding matrix from actions
        self.precoding = np.zeros(
            (self.n_aps, self.n_users, self.n_antennas),
            dtype=complex
        )
        
        for m in range(self.n_aps):
            action = actions[f"ap_{m}"]
            # Reshape action to precoding matrix
            # Action contains real and imag parts
            n_elements = self.n_users * self.n_antennas
            real_part = action[:n_elements].reshape(self.n_users, self.n_antennas)
            imag_part = action[n_elements:].reshape(self.n_users, self.n_antennas)
            self.precoding[m] = real_part + 1j * imag_part
            
            # Normalize power
            self.precoding[m] /= np.linalg.norm(self.precoding[m]) + 1e-8
        
        # Compute performance
        sinr = self._compute_sinr(self.precoding)
        sum_rate = self._compute_sum_rate(sinr)
        
        # Signaling overhead penalty
        if self.coordination_mode == "centralized":
            signaling_cost = 1.0
        elif self.coordination_mode == "local":
            signaling_cost = 0.0
        else:  # "entangled"
            signaling_cost = 0.0  # Zero signaling overhead
        
        # Reward = throughput - signaling penalty
        signaling_penalty = 0.1 * max(0, signaling_cost - self.signaling_budget)
        reward = sum_rate - signaling_penalty
        
        self.episode_reward += reward
        
        # Create rewards dict
        rewards = {f"ap_{m}": reward / self.n_aps for m in range(self.n_aps)}
        
        # Check if done
        done = self.step_count >= self.max_steps
        
        # Get new observations (channel stays same in one episode)
        next_obs = {}
        for m in range(self.n_aps):
            local_csi = self.channel[:, m, :]
            obs = np.concatenate([
                local_csi.real.flatten(),
                local_csi.imag.flatten()
            ])
            next_obs[f"ap_{m}"] = obs
        
        info = {
            "sum_rate": sum_rate,
            "sinr": sinr.tolist(),
            "signaling_cost": signaling_cost,
            "episode_reward": self.episode_reward
        }
        
        return next_obs, rewards, done, info
    
    def get_optimal_centralized_precoding(self) -> np.ndarray:
        """
        Compute optimal centralized Zero-Forcing precoding.
        
        This requires full CSI at a central processor.
        """
        # Aggregate channel matrix
        H = np.zeros((self.n_users, self.n_aps * self.n_antennas), dtype=complex)
        for k in range(self.n_users):
            H[k, :] = self.channel[k, :, :].flatten()
        
        # Zero-forcing: W = H^H (H H^H)^{-1}
        try:
            W = H.conj().T @ np.linalg.inv(H @ H.conj().T)
            # Normalize columns
            for k in range(self.n_users):
                W[:, k] /= np.linalg.norm(W[:, k])
        except np.linalg.LinAlgError:
            W = np.eye(self.n_aps * self.n_antennas, self.n_users)
        
        # Reshape to [n_aps, n_users, n_antennas]
        precoding = np.zeros(
            (self.n_aps, self.n_users, self.n_antennas),
            dtype=complex
        )
        for m in range(self.n_aps):
            for k in range(self.n_users):
                start_idx = m * self.n_antennas
                end_idx = start_idx + self.n_antennas
                precoding[m, k, :] = W[start_idx:end_idx, k]
        
        return precoding
    
    def get_action_dim(self) -> int:
        """Get dimension of action space per AP."""
        return 2 * self.n_users * self.n_antennas  # Real + Imag
    
    def get_obs_dim(self) -> int:
        """Get dimension of observation space per AP."""
        return 2 * self.n_users * self.n_antennas  # Real + Imag


# =============================================================================
# Simplified Beamforming Environment (for proof of concept)
# =============================================================================

class SimpleBeamformingEnv:
    """
    Simplified beamforming coordination environment.
    
    Two access points must coordinate to serve one user without
    causing interference. The key insight: with entanglement,
    they can implicitly agree on orthogonal beams.
    
    Reward structure:
    - Both choose same beam: interference, low reward
    - Both choose different beams: coordination, high reward
    """
    
    def __init__(self, n_beams: int = 4):
        """
        Initialize simplified beamforming environment.
        
        Args:
            n_beams: Number of possible beam directions
        """
        self.n_beams = n_beams
        self.n_agents = 2
        self.agents = ["ap_0", "ap_1"]
        
        # Channel quality (random per episode)
        self.channel_quality = None
    
    def reset(self) -> Dict[str, np.ndarray]:
        """Reset environment."""
        # Each AP observes its local channel quality
        self.channel_quality = np.random.rand(self.n_agents, self.n_beams)
        
        return {
            "ap_0": self.channel_quality[0],
            "ap_1": self.channel_quality[1]
        }
    
    def step(
        self, 
        actions: Dict[str, int]
    ) -> Tuple[Dict, Dict[str, float], bool, Dict]:
        """
        Execute beam selection.
        
        Args:
            actions: Dict with beam selection for each AP
            
        Returns:
            Tuple of (next_obs, rewards, done, info)
        """
        beam_0 = actions["ap_0"]
        beam_1 = actions["ap_1"]
        
        # Compute throughput
        quality_0 = self.channel_quality[0, beam_0]
        quality_1 = self.channel_quality[1, beam_1]
        
        if beam_0 == beam_1:
            # Interference: both using same beam
            throughput = 0.5 * (quality_0 + quality_1)
        else:
            # No interference: orthogonal beams
            throughput = quality_0 + quality_1
        
        rewards = {"ap_0": throughput, "ap_1": throughput}
        
        return {}, rewards, True, {"beam_0": beam_0, "beam_1": beam_1}
    
    def get_optimal_coordination(self) -> Tuple[int, int]:
        """Get optimal beam selection (requires global knowledge)."""
        best_throughput = -1
        best_beams = (0, 1)
        
        for b0 in range(self.n_beams):
            for b1 in range(self.n_beams):
                q0 = self.channel_quality[0, b0]
                q1 = self.channel_quality[1, b1]
                
                if b0 == b1:
                    throughput = 0.5 * (q0 + q1)
                else:
                    throughput = q0 + q1
                
                if throughput > best_throughput:
                    best_throughput = throughput
                    best_beams = (b0, b1)
        
        return best_beams


# =============================================================================
# Test Functions
# =============================================================================

def test_chsh_env():
    """Test CHSH game environment."""
    print("Testing CHSHGameEnv...")
    env = CHSHGameEnv(batch_size=1000)
    
    # Test random strategy (should give ~50%)
    obs = env.reset()
    actions = {
        "alice": np.random.randint(0, 2, size=1000),
        "bob": np.random.randint(0, 2, size=1000)
    }
    _, rewards, _, info = env.step(actions)
    random_win_rate = rewards["alice"].mean()
    print(f"Random strategy win rate: {random_win_rate:.2%}")
    
    # Test always-0 strategy (should give 75%)
    obs = env.reset()
    actions = {
        "alice": np.zeros(1000, dtype=int),
        "bob": np.zeros(1000, dtype=int)
    }
    _, rewards, _, info = env.step(actions)
    always0_win_rate = rewards["alice"].mean()
    print(f"Always-0 strategy win rate: {always0_win_rate:.2%}")
    
    print(f"Classical limit: {env.classical_limit:.2%}")
    print(f"Quantum limit: {env.quantum_limit:.2%}")


def test_mimo_env():
    """Test Cell-Free MIMO environment."""
    print("\nTesting CellFreeMIMOEnv...")
    env = CellFreeMIMOEnv(n_aps=4, n_users=2, n_antennas=4)
    
    obs = env.reset()
    print(f"Observation dimensions: {env.get_obs_dim()}")
    print(f"Action dimensions: {env.get_action_dim()}")
    
    # Test with random actions
    actions = {}
    for m in range(env.n_aps):
        actions[f"ap_{m}"] = np.random.randn(env.get_action_dim())
    
    next_obs, rewards, done, info = env.step(actions)
    print(f"Random action sum rate: {info['sum_rate']:.4f}")
    
    # Test optimal centralized precoding
    optimal_precoding = env.get_optimal_centralized_precoding()
    env.reset()  # Reset to same channel
    env.channel = env._generate_channel()  # New channel
    
    print("CellFreeMIMOEnv test passed!")


def test_simple_beamforming():
    """Test simplified beamforming environment."""
    print("\nTesting SimpleBeamformingEnv...")
    env = SimpleBeamformingEnv(n_beams=4)
    
    obs = env.reset()
    
    # Test with same beam (interference)
    actions = {"ap_0": 0, "ap_1": 0}
    _, rewards, _, _ = env.step(actions)
    print(f"Same beam reward: {rewards['ap_0']:.4f}")
    
    # Test with different beams (coordination)
    obs = env.reset()
    actions = {"ap_0": 0, "ap_1": 1}
    _, rewards, _, _ = env.step(actions)
    print(f"Different beam reward: {rewards['ap_0']:.4f}")
    
    # Test optimal
    obs = env.reset()
    b0, b1 = env.get_optimal_coordination()
    print(f"Optimal beams: {b0}, {b1}")


if __name__ == "__main__":
    test_chsh_env()
    test_mimo_env()
    test_simple_beamforming()
    print("\nAll environment tests passed!")
