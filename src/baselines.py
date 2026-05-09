"""
MARL Baselines for eMARL Comparison
====================================
Implementation of state-of-the-art multi-agent reinforcement learning baselines
for rigorous comparison with the eMARL framework.

Baselines:
1. IndependentLearners - No communication/coordination
2. CommNet - Communication Neural Network (Sukhbaatar et al., 2016)
3. QMIX - Monotonic Value Factorization (Rashid et al., 2018)
4. TarMAC - Targeted Multi-Agent Communication (Das et al., 2019)
5. SharedBits - Classical shared randomness baseline

Author: eMARL Research Team
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical


# =============================================================================
# Independent Learners (No Coordination)
# =============================================================================

class IndependentLearner(nn.Module):
    """
    Independent Learner baseline.
    
    Each agent learns independently without any communication or coordination.
    This represents the lower bound for multi-agent coordination performance.
    """
    
    def __init__(
        self,
        obs_dim: int = 1,
        action_dim: int = 2,
        hidden_dim: int = 32
    ):
        super().__init__()
        
        self.policy = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Get action probabilities."""
        return self.policy(obs)
    
    def get_action(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample action from policy."""
        probs = self.forward(obs)
        dist = Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob


class IndependentLearnersPolicy(nn.Module):
    """
    Multi-agent policy with independent learners.
    """
    
    def __init__(
        self,
        n_agents: int = 2,
        obs_dim: int = 1,
        action_dim: int = 2,
        hidden_dim: int = 32,
        learning_rate: float = 0.01
    ):
        super().__init__()
        
        self.n_agents = n_agents
        self.agents = nn.ModuleList([
            IndependentLearner(obs_dim, action_dim, hidden_dim)
            for _ in range(n_agents)
        ])
        
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
    
    def forward(
        self, 
        observations: List[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Get actions and log probs for all agents."""
        actions = []
        log_probs = []
        
        for i, obs in enumerate(observations):
            action, log_prob = self.agents[i].get_action(obs.unsqueeze(-1) if obs.dim() == 1 else obs)
            actions.append(action)
            log_probs.append(log_prob)
        
        return actions, log_probs
    
    def train_step(
        self,
        observations: List[torch.Tensor],
        rewards: torch.Tensor
    ) -> Dict[str, float]:
        """REINFORCE training step."""
        self.optimizer.zero_grad()
        
        _, log_probs = self.forward(observations)
        
        # Policy gradient loss
        loss = 0
        for log_prob in log_probs:
            loss -= (log_prob * rewards).mean()
        
        loss.backward()
        self.optimizer.step()
        
        return {"loss": loss.item()}


# =============================================================================
# CommNet - Communication Neural Network
# =============================================================================

class CommNet(nn.Module):
    """
    CommNet: Learning Multiagent Communication with Backpropagation
    (Sukhbaatar et al., NeurIPS 2016)
    
    Agents communicate through a learned communication channel.
    Messages are aggregated and used to inform action selection.
    
    Key features:
    - Continuous communication vector exchange
    - Mean aggregation of messages
    - End-to-end trainable
    """
    
    def __init__(
        self,
        n_agents: int = 2,
        obs_dim: int = 1,
        action_dim: int = 2,
        hidden_dim: int = 64,
        comm_dim: int = 32,
        n_comm_rounds: int = 2
    ):
        super().__init__()
        
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
        self.comm_dim = comm_dim
        self.n_comm_rounds = n_comm_rounds
        
        # Observation encoder
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Communication layers (one per round)
        self.comm_layers = nn.ModuleList([
            nn.Linear(hidden_dim + comm_dim, hidden_dim)
            for _ in range(n_comm_rounds)
        ])
        
        # Message generator
        self.message_generator = nn.Linear(hidden_dim, comm_dim)
        
        # Action head
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
    
    def forward(
        self, 
        observations: List[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], Dict]:
        """
        Forward pass with communication rounds.
        
        Args:
            observations: List of observations per agent [agent_i: (batch,)]
            
        Returns:
            action_probs: List of action probabilities per agent
            comm_info: Dictionary with communication statistics
        """
        batch_size = observations[0].shape[0] if observations[0].dim() > 0 else 1
        
        # Encode observations
        hidden_states = []
        for obs in observations:
            if obs.dim() == 1:
                obs = obs.unsqueeze(-1)
            h = self.obs_encoder(obs.float())
            hidden_states.append(h)
        
        # Stack: (n_agents, batch_size, hidden_dim)
        hidden_states = torch.stack(hidden_states, dim=0)
        
        # Communication rounds
        comm_costs = []
        for round_idx in range(self.n_comm_rounds):
            # Generate messages
            messages = self.message_generator(hidden_states)
            
            # Aggregate messages (mean of other agents' messages)
            aggregated = []
            for i in range(self.n_agents):
                # Mask out self
                mask = torch.ones(self.n_agents, device=messages.device)
                mask[i] = 0
                other_messages = messages * mask.view(-1, 1, 1)
                agg = other_messages.sum(dim=0) / (self.n_agents - 1)
                aggregated.append(agg)
            
            aggregated = torch.stack(aggregated, dim=0)
            
            # Update hidden states
            combined = torch.cat([hidden_states, aggregated], dim=-1)
            hidden_states = F.relu(self.comm_layers[round_idx](combined))
            
            # Track communication cost (bits exchanged)
            comm_costs.append(messages.abs().mean().item())
        
        # Compute action probabilities
        action_probs = []
        for i in range(self.n_agents):
            probs = self.action_head(hidden_states[i])
            action_probs.append(probs)
        
        comm_info = {
            "total_comm_cost": sum(comm_costs),
            "bits_per_round": comm_costs
        }
        
        return action_probs, comm_info
    
    def get_actions(
        self, 
        observations: List[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], Dict]:
        """Sample actions from policy."""
        action_probs, comm_info = self.forward(observations)
        
        actions = []
        log_probs = []
        for probs in action_probs:
            dist = Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            actions.append(action)
            log_probs.append(log_prob)
        
        return actions, log_probs, comm_info


class CommNetPolicy(nn.Module):
    """CommNet policy wrapper for CHSH experiments."""
    
    def __init__(
        self,
        n_agents: int = 2,
        obs_dim: int = 1,
        action_dim: int = 2,
        hidden_dim: int = 64,
        learning_rate: float = 0.01
    ):
        super().__init__()
        
        self.commnet = CommNet(
            n_agents=n_agents,
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim
        )
        
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        self.training_history = []
    
    def train_step(
        self,
        observations: List[torch.Tensor],
        rewards: torch.Tensor
    ) -> Dict[str, float]:
        """REINFORCE training step."""
        self.optimizer.zero_grad()
        
        _, log_probs, comm_info = self.commnet.get_actions(observations)
        
        # Policy gradient loss
        loss = 0
        for log_prob in log_probs:
            loss -= (log_prob * rewards).mean()
        
        loss.backward()
        self.optimizer.step()
        
        return {
            "loss": loss.item(),
            "comm_cost": comm_info["total_comm_cost"]
        }


# =============================================================================
# QMIX - Monotonic Value Factorization
# =============================================================================

class QMIXAgent(nn.Module):
    """Individual agent network for QMIX."""
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 64
    ):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Get Q-values for all actions."""
        return self.network(obs)


class QMIXMixer(nn.Module):
    """
    QMIX mixing network.
    
    Combines individual Q-values into a global Q-value using a monotonic
    non-linear combination. Ensures that argmax of Q_tot = argmax of individual Qs.
    
    Q_tot = f(Q_1, ..., Q_n, s) where ∂Q_tot/∂Q_i ≥ 0
    """
    
    def __init__(
        self,
        n_agents: int,
        state_dim: int,
        embed_dim: int = 32,
        hypernet_dim: int = 64
    ):
        super().__init__()
        
        self.n_agents = n_agents
        self.embed_dim = embed_dim
        
        # Hyper-networks generate mixing weights from state
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, hypernet_dim),
            nn.ReLU(),
            nn.Linear(hypernet_dim, n_agents * embed_dim)
        )
        
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, hypernet_dim),
            nn.ReLU(),
            nn.Linear(hypernet_dim, embed_dim)
        )
        
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1)
        )
    
    def forward(
        self, 
        agent_qs: torch.Tensor, 
        state: torch.Tensor
    ) -> torch.Tensor:
        """
        Mix individual Q-values.
        
        Args:
            agent_qs: Individual Q-values (batch, n_agents)
            state: Global state (batch, state_dim)
            
        Returns:
            q_tot: Mixed Q-value (batch, 1)
        """
        batch_size = agent_qs.shape[0]
        
        # First layer
        w1 = torch.abs(self.hyper_w1(state))  # Ensure positive weights
        w1 = w1.view(batch_size, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(state).view(batch_size, 1, self.embed_dim)
        
        agent_qs = agent_qs.view(batch_size, 1, self.n_agents)
        hidden = F.elu(torch.bmm(agent_qs, w1) + b1)
        
        # Second layer
        w2 = torch.abs(self.hyper_w2(state))
        w2 = w2.view(batch_size, self.embed_dim, 1)
        b2 = self.hyper_b2(state).view(batch_size, 1, 1)
        
        q_tot = torch.bmm(hidden, w2) + b2
        
        return q_tot.squeeze(-1).squeeze(-1)


class QMIX(nn.Module):
    """
    QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent RL
    (Rashid et al., ICML 2018)
    
    Uses a mixing network to combine individual Q-values while maintaining
    the Individual-Global-Max (IGM) principle.
    """
    
    def __init__(
        self,
        n_agents: int = 2,
        obs_dim: int = 1,
        state_dim: int = 2,
        action_dim: int = 2,
        hidden_dim: int = 64,
        learning_rate: float = 0.001
    ):
        super().__init__()
        
        self.n_agents = n_agents
        self.action_dim = action_dim
        
        # Individual agent networks
        self.agents = nn.ModuleList([
            QMIXAgent(obs_dim, action_dim, hidden_dim)
            for _ in range(n_agents)
        ])
        
        # Mixing network
        self.mixer = QMIXMixer(n_agents, state_dim)
        
        # Target networks
        self.target_agents = nn.ModuleList([
            QMIXAgent(obs_dim, action_dim, hidden_dim)
            for _ in range(n_agents)
        ])
        self.target_mixer = QMIXMixer(n_agents, state_dim)
        
        # Copy weights to targets
        self.update_targets(tau=1.0)
        
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        self.gamma = 0.99
    
    def update_targets(self, tau: float = 0.01):
        """Soft update of target networks."""
        for target, source in zip(self.target_agents, self.agents):
            for tp, sp in zip(target.parameters(), source.parameters()):
                tp.data.copy_(tau * sp.data + (1 - tau) * tp.data)
        
        for tp, sp in zip(self.target_mixer.parameters(), self.mixer.parameters()):
            tp.data.copy_(tau * sp.data + (1 - tau) * tp.data)
    
    def get_q_values(
        self, 
        observations: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        """Get Q-values for each agent."""
        q_values = []
        for i, obs in enumerate(observations):
            if obs.dim() == 1:
                obs = obs.unsqueeze(-1)
            q = self.agents[i](obs.float())
            q_values.append(q)
        return q_values
    
    def get_actions(
        self, 
        observations: List[torch.Tensor],
        epsilon: float = 0.1
    ) -> List[torch.Tensor]:
        """Epsilon-greedy action selection."""
        q_values = self.get_q_values(observations)
        actions = []
        
        for q in q_values:
            if np.random.random() < epsilon:
                action = torch.randint(0, self.action_dim, (q.shape[0],))
            else:
                action = q.argmax(dim=-1)
            actions.append(action)
        
        return actions
    
    def train_step(
        self,
        observations: List[torch.Tensor],
        actions: List[torch.Tensor],
        rewards: torch.Tensor,
        next_observations: List[torch.Tensor],
        state: torch.Tensor,
        next_state: torch.Tensor,
        dones: torch.Tensor
    ) -> Dict[str, float]:
        """
        QMIX training step.
        """
        self.optimizer.zero_grad()
        
        # Current Q-values
        q_values = self.get_q_values(observations)
        chosen_q_values = []
        for i, (q, a) in enumerate(zip(q_values, actions)):
            chosen_q = q.gather(1, a.unsqueeze(-1)).squeeze(-1)
            chosen_q_values.append(chosen_q)
        
        chosen_q_values = torch.stack(chosen_q_values, dim=1)
        q_tot = self.mixer(chosen_q_values, state)
        
        # Target Q-values
        with torch.no_grad():
            target_q_values = []
            for i, obs in enumerate(next_observations):
                if obs.dim() == 1:
                    obs = obs.unsqueeze(-1)
                q = self.target_agents[i](obs.float())
                target_q_values.append(q.max(dim=-1)[0])
            
            target_q_values = torch.stack(target_q_values, dim=1)
            target_q_tot = self.target_mixer(target_q_values, next_state)
            
            target = rewards + self.gamma * (1 - dones.float()) * target_q_tot
        
        # Loss
        loss = F.mse_loss(q_tot, target)
        loss.backward()
        self.optimizer.step()
        
        # Soft update targets
        self.update_targets()
        
        return {"loss": loss.item()}


class QMIXPolicy(nn.Module):
    """QMIX policy wrapper for CHSH experiments."""
    
    def __init__(
        self,
        n_agents: int = 2,
        obs_dim: int = 1,
        action_dim: int = 2,
        hidden_dim: int = 64,
        learning_rate: float = 0.001
    ):
        super().__init__()
        
        self.n_agents = n_agents
        self.qmix = QMIX(
            n_agents=n_agents,
            obs_dim=obs_dim,
            state_dim=n_agents * obs_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            learning_rate=learning_rate
        )
        
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
    
    def get_actions(
        self, 
        observations: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        """Get actions with epsilon-greedy exploration."""
        return self.qmix.get_actions(observations, self.epsilon)
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


# =============================================================================
# TarMAC - Targeted Multi-Agent Communication
# =============================================================================

class TarMAC(nn.Module):
    """
    TarMAC: Targeted Multi-Agent Communication
    (Das et al., ICML 2019)
    
    Agents learn to send targeted messages to specific other agents
    using attention mechanisms.
    
    Key features:
    - Soft attention over message recipients
    - Query-key-value mechanism for targeted communication
    - Bandwidth-aware communication
    """
    
    def __init__(
        self,
        n_agents: int = 2,
        obs_dim: int = 1,
        action_dim: int = 2,
        hidden_dim: int = 64,
        key_dim: int = 16
    ):
        super().__init__()
        
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
        self.key_dim = key_dim
        
        # Observation encoder
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Query, Key, Value projections for attention
        self.query_proj = nn.Linear(hidden_dim, key_dim)
        self.key_proj = nn.Linear(hidden_dim, key_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Signature for targeted communication
        self.signature = nn.Linear(hidden_dim, key_dim)
        
        # Message aggregator
        self.message_agg = nn.Linear(hidden_dim + hidden_dim, hidden_dim)
        
        # Action head
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
    
    def forward(
        self, 
        observations: List[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], Dict]:
        """
        Forward pass with targeted communication.
        """
        batch_size = observations[0].shape[0] if observations[0].dim() > 0 else 1
        
        # Encode observations
        hidden_states = []
        for obs in observations:
            if obs.dim() == 1:
                obs = obs.unsqueeze(-1)
            h = self.encoder(obs.float())
            hidden_states.append(h)
        
        hidden_states = torch.stack(hidden_states, dim=0)  # (n_agents, batch, hidden)
        
        # Compute attention weights
        queries = self.query_proj(hidden_states)  # (n_agents, batch, key_dim)
        keys = self.key_proj(hidden_states)
        values = self.value_proj(hidden_states)
        
        # Attention: (n_agents, n_agents, batch)
        attention = torch.einsum('ibk,jbk->ijb', queries, keys) / np.sqrt(self.key_dim)
        
        # Mask self-attention
        mask = 1 - torch.eye(self.n_agents, device=attention.device).unsqueeze(-1)
        attention = attention * mask
        attention = F.softmax(attention, dim=1)
        
        # Aggregate messages
        received_messages = torch.einsum('ijb,jbh->ibh', attention, values)
        
        # Combine with local hidden state
        combined = torch.cat([hidden_states, received_messages], dim=-1)
        final_hidden = F.relu(self.message_agg(combined))
        
        # Compute action probabilities
        action_probs = []
        for i in range(self.n_agents):
            probs = self.action_head(final_hidden[i])
            action_probs.append(probs)
        
        # Communication statistics
        comm_info = {
            "attention_entropy": -(attention * torch.log(attention + 1e-8)).sum().item(),
            "comm_sparsity": (attention < 0.1).float().mean().item()
        }
        
        return action_probs, comm_info
    
    def get_actions(
        self, 
        observations: List[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], Dict]:
        """Sample actions from policy."""
        action_probs, comm_info = self.forward(observations)
        
        actions = []
        log_probs = []
        for probs in action_probs:
            dist = Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            actions.append(action)
            log_probs.append(log_prob)
        
        return actions, log_probs, comm_info


class TarMACPolicy(nn.Module):
    """TarMAC policy wrapper for CHSH experiments."""
    
    def __init__(
        self,
        n_agents: int = 2,
        obs_dim: int = 1,
        action_dim: int = 2,
        hidden_dim: int = 64,
        learning_rate: float = 0.01
    ):
        super().__init__()
        
        self.tarmac = TarMAC(
            n_agents=n_agents,
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim
        )
        
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
    
    def train_step(
        self,
        observations: List[torch.Tensor],
        rewards: torch.Tensor
    ) -> Dict[str, float]:
        """REINFORCE training step."""
        self.optimizer.zero_grad()
        
        _, log_probs, comm_info = self.tarmac.get_actions(observations)
        
        loss = 0
        for log_prob in log_probs:
            loss -= (log_prob * rewards).mean()
        
        loss.backward()
        self.optimizer.step()
        
        return {
            "loss": loss.item(),
            "attention_entropy": comm_info["attention_entropy"]
        }


# =============================================================================
# Shared Randomness Baseline
# =============================================================================

class SharedRandomness(nn.Module):
    """
    Shared Randomness Baseline.
    
    Agents share classical random bits (not quantum entanglement).
    This is the fairest classical comparison to eMARL.
    
    For CHSH game: This achieves exactly the 75% classical limit.
    """
    
    def __init__(
        self,
        n_agents: int = 2,
        n_shared_bits: int = 10,
        obs_dim: int = 1,
        action_dim: int = 2,
        hidden_dim: int = 32
    ):
        super().__init__()
        
        self.n_agents = n_agents
        self.n_shared_bits = n_shared_bits
        
        # Policy conditioned on observation + shared randomness
        self.policies = nn.ModuleList([
            nn.Sequential(
                nn.Linear(obs_dim + n_shared_bits, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, action_dim),
                nn.Softmax(dim=-1)
            )
            for _ in range(n_agents)
        ])
    
    def forward(
        self, 
        observations: List[torch.Tensor],
        shared_random: Optional[torch.Tensor] = None
    ) -> List[torch.Tensor]:
        """Get action probabilities."""
        batch_size = observations[0].shape[0] if observations[0].dim() > 0 else 1
        
        # Generate shared randomness if not provided
        if shared_random is None:
            shared_random = torch.randint(0, 2, (batch_size, self.n_shared_bits)).float()
        
        action_probs = []
        for i, obs in enumerate(observations):
            if obs.dim() == 1:
                obs = obs.unsqueeze(-1)
            
            combined = torch.cat([obs.float(), shared_random], dim=-1)
            probs = self.policies[i](combined)
            action_probs.append(probs)
        
        return action_probs


class SharedRandomnessPolicy(nn.Module):
    """Shared Randomness policy wrapper for CHSH experiments."""
    
    def __init__(
        self,
        n_agents: int = 2,
        n_shared_bits: int = 10,
        obs_dim: int = 1,
        action_dim: int = 2,
        hidden_dim: int = 32,
        learning_rate: float = 0.01
    ):
        super().__init__()
        
        self.shared_randomness = SharedRandomness(
            n_agents=n_agents,
            n_shared_bits=n_shared_bits,
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim
        )
        
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
    
    def get_actions(
        self, 
        observations: List[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Sample actions."""
        action_probs = self.shared_randomness(observations)
        
        actions = []
        log_probs = []
        for probs in action_probs:
            dist = Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            actions.append(action)
            log_probs.append(log_prob)
        
        return actions, log_probs
    
    def train_step(
        self,
        observations: List[torch.Tensor],
        rewards: torch.Tensor
    ) -> Dict[str, float]:
        """REINFORCE training step."""
        self.optimizer.zero_grad()
        
        _, log_probs = self.get_actions(observations)
        
        loss = 0
        for log_prob in log_probs:
            loss -= (log_prob * rewards).mean()
        
        loss.backward()
        self.optimizer.step()
        
        return {"loss": loss.item()}


# =============================================================================
# Training Utilities for Baselines
# =============================================================================

def train_baseline_chsh(
    baseline_type: str,
    n_epochs: int = 500,
    batch_size: int = 64,
    hidden_dim: int = 64,
    learning_rate: float = 0.01,
    verbose: bool = True
) -> Tuple[nn.Module, Dict]:
    """
    Train a baseline on the CHSH game.
    
    Args:
        baseline_type: One of "independent", "commnet", "qmix", "tarmac", "shared"
        n_epochs: Number of training epochs
        batch_size: Batch size
        hidden_dim: Hidden layer dimension
        learning_rate: Learning rate
        verbose: Print progress
        
    Returns:
        policy: Trained policy
        history: Training history
    """
    # Create policy
    if baseline_type == "independent":
        policy = IndependentLearnersPolicy(
            n_agents=2, obs_dim=1, action_dim=2,
            hidden_dim=hidden_dim, learning_rate=learning_rate
        )
    elif baseline_type == "commnet":
        policy = CommNetPolicy(
            n_agents=2, obs_dim=1, action_dim=2,
            hidden_dim=hidden_dim, learning_rate=learning_rate
        )
    elif baseline_type == "tarmac":
        policy = TarMACPolicy(
            n_agents=2, obs_dim=1, action_dim=2,
            hidden_dim=hidden_dim, learning_rate=learning_rate
        )
    elif baseline_type == "shared":
        policy = SharedRandomnessPolicy(
            n_agents=2, n_shared_bits=10, obs_dim=1, action_dim=2,
            hidden_dim=hidden_dim, learning_rate=learning_rate
        )
    else:
        raise ValueError(f"Unknown baseline type: {baseline_type}")
    
    history = {"win_rate": [], "loss": []}
    
    for epoch in range(n_epochs):
        # Sample CHSH inputs
        x = torch.randint(0, 2, (batch_size,))
        y = torch.randint(0, 2, (batch_size,))
        
        observations = [x.float(), y.float()]
        
        # Get actions
        if baseline_type == "commnet":
            actions, log_probs, _ = policy.commnet.get_actions(observations)
        elif baseline_type == "tarmac":
            actions, log_probs, _ = policy.tarmac.get_actions(observations)
        else:
            actions, log_probs = policy.get_actions(observations) if hasattr(policy, 'get_actions') else policy(observations)
        
        # CHSH reward
        a = actions[0]
        b = actions[1]
        target = (x & y)
        output = (a ^ b)
        wins = (output == target)
        rewards = wins.float()
        
        # Train
        metrics = policy.train_step(observations, rewards)
        
        win_rate = wins.float().mean().item()
        history["win_rate"].append(win_rate)
        history["loss"].append(metrics.get("loss", 0))
        
        if verbose and epoch % 100 == 0:
            print(f"Epoch {epoch}: Win Rate = {win_rate:.2%}")
    
    return policy, history


def compare_all_baselines(
    n_epochs: int = 500,
    n_runs: int = 5,
    verbose: bool = True
) -> Dict:
    """
    Compare all baselines on the CHSH game.
    
    Returns:
        results: Dictionary with results for each baseline
    """
    baselines = ["independent", "commnet", "tarmac", "shared"]
    results = {}
    
    for baseline in baselines:
        if verbose:
            print(f"\n{'='*50}")
            print(f"Training {baseline.upper()}")
            print(f"{'='*50}")
        
        all_win_rates = []
        
        for run in range(n_runs):
            policy, history = train_baseline_chsh(
                baseline,
                n_epochs=n_epochs,
                verbose=verbose and run == 0
            )
            final_win_rate = np.mean(history["win_rate"][-50:])
            all_win_rates.append(final_win_rate)
        
        results[baseline] = {
            "mean_win_rate": float(np.mean(all_win_rates)),
            "std_win_rate": float(np.std(all_win_rates)),
            "final_history": history
        }
        
        if verbose:
            print(f"{baseline}: {np.mean(all_win_rates):.2%} ± {np.std(all_win_rates):.2%}")
    
    return results


# =============================================================================
# Test Functions
# =============================================================================

def test_independent_learners():
    """Test independent learners baseline."""
    print("Testing IndependentLearnersPolicy...")
    policy = IndependentLearnersPolicy()
    
    obs = [torch.tensor([0, 1, 0, 1]).float(), torch.tensor([0, 0, 1, 1]).float()]
    actions, log_probs = policy(obs)
    
    assert len(actions) == 2, "Should have 2 agents"
    assert len(log_probs) == 2, "Should have 2 log probs"
    print("Test passed!")


def test_commnet():
    """Test CommNet baseline."""
    print("\nTesting CommNetPolicy...")
    policy = CommNetPolicy()
    
    obs = [torch.tensor([0, 1, 0, 1]).float(), torch.tensor([0, 0, 1, 1]).float()]
    actions, log_probs, comm_info = policy.commnet.get_actions(obs)
    
    assert len(actions) == 2, "Should have 2 agents"
    assert "total_comm_cost" in comm_info, "Should have comm cost"
    print(f"Communication cost: {comm_info['total_comm_cost']:.4f}")
    print("Test passed!")


def test_tarmac():
    """Test TarMAC baseline."""
    print("\nTesting TarMACPolicy...")
    policy = TarMACPolicy()
    
    obs = [torch.tensor([0, 1, 0, 1]).float(), torch.tensor([0, 0, 1, 1]).float()]
    actions, log_probs, comm_info = policy.tarmac.get_actions(obs)
    
    assert len(actions) == 2, "Should have 2 agents"
    print(f"Attention entropy: {comm_info['attention_entropy']:.4f}")
    print("Test passed!")


def test_shared_randomness():
    """Test shared randomness baseline."""
    print("\nTesting SharedRandomnessPolicy...")
    policy = SharedRandomnessPolicy()
    
    obs = [torch.tensor([0, 1, 0, 1]).float(), torch.tensor([0, 0, 1, 1]).float()]
    actions, log_probs = policy.get_actions(obs)
    
    assert len(actions) == 2, "Should have 2 agents"
    print("Test passed!")


if __name__ == "__main__":
    test_independent_learners()
    test_commnet()
    test_tarmac()
    test_shared_randomness()
    
    print("\n" + "="*50)
    print("Quick Baseline Comparison (100 epochs)")
    print("="*50)
    
    results = compare_all_baselines(n_epochs=100, n_runs=2, verbose=False)
    
    print("\nResults:")
    print("-" * 40)
    for baseline, data in results.items():
        print(f"{baseline:15s}: {data['mean_win_rate']:.2%} ± {data['std_win_rate']:.2%}")
    
    print("\nClassical Limit: 75%")
    print("eMARL Target: > 85%")
    print("\nAll baseline tests passed!")
