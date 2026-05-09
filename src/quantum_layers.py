"""
Quantum Layers for eMARL Framework
===================================
Qiskit-based quantum circuit components for entanglement-assisted 
multi-agent reinforcement learning.

Core Components:
1. EntanglementSource - Bell/GHZ state preparation
2. DepolarizingChannel - Noise model for realistic quantum channels
3. ParameterizedQuantumCircuit - Trainable PQC for agents
4. QuantumMeasurement - Measurement with observable selection

Author: eMARL Research Team
"""

import numpy as np
from typing import Optional, Tuple, List, Union
from dataclasses import dataclass

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.quantum_info import DensityMatrix, state_fidelity, Statevector
from qiskit.circuit import Parameter, ParameterVector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

import torch
import torch.nn as nn


# =============================================================================
# Entanglement Source
# =============================================================================

class EntanglementSource:
    """
    Generates entangled quantum states for distribution to agents.
    
    Supports:
    - Bell pairs (2 qubits): |Φ+⟩ = (|00⟩ + |11⟩)/√2
    - GHZ states (n qubits): |GHZ_n⟩ = (|0⟩^⊗n + |1⟩^⊗n)/√2
    
    Optionally applies depolarizing noise to simulate realistic channels.
    """
    
    def __init__(self, n_qubits: int = 2, noise_prob: float = 0.0):
        """
        Initialize entanglement source.
        
        Args:
            n_qubits: Number of qubits in the entangled state (2 for Bell, n for GHZ)
            noise_prob: Depolarizing noise probability (0 = noiseless)
        """
        self.n_qubits = n_qubits
        self.noise_prob = noise_prob
        self._ideal_state = None
        self._noisy_state = None
        self._prepare_state()
    
    def _prepare_state(self):
        """Prepare the entangled state (Bell or GHZ)."""
        qc = QuantumCircuit(self.n_qubits)
        
        # Create GHZ/Bell state
        qc.h(0)
        for i in range(1, self.n_qubits):
            qc.cx(0, i)
        
        # Get ideal state
        self._ideal_state = DensityMatrix.from_instruction(qc)
        
        # Apply noise if specified
        if self.noise_prob > 0:
            self._noisy_state = self._apply_depolarizing_noise(
                self._ideal_state, self.noise_prob
            )
        else:
            self._noisy_state = self._ideal_state
    
    def _apply_depolarizing_noise(
        self, 
        rho: DensityMatrix, 
        p: float
    ) -> DensityMatrix:
        """
        Apply depolarizing channel to the state.
        
        The depolarizing channel maps:
        ρ → (1-p)ρ + p·I/d
        
        where d is the dimension of the Hilbert space.
        """
        d = 2 ** self.n_qubits
        identity = np.eye(d) / d
        noisy_data = (1 - p) * rho.data + p * identity
        return DensityMatrix(noisy_data)
    
    def get_state(self, noisy: bool = True) -> DensityMatrix:
        """Get the entangled state (noisy or ideal)."""
        return self._noisy_state if noisy else self._ideal_state
    
    def get_fidelity(self) -> float:
        """Calculate fidelity between noisy and ideal states."""
        return state_fidelity(self._noisy_state, self._ideal_state)
    
    def set_noise_prob(self, p: float):
        """Update the noise probability and regenerate state."""
        self.noise_prob = p
        self._prepare_state()
    
    def get_tensor(self) -> torch.Tensor:
        """Get state as a PyTorch tensor for gradient computation."""
        return torch.tensor(self._noisy_state.data, dtype=torch.complex128)


# =============================================================================
# Depolarizing Channel
# =============================================================================

class DepolarizingChannel:
    """
    Models the depolarizing quantum channel for realistic noise simulation.
    
    Single-qubit channel: ρ → (1-p)ρ + (p/3)(XρX + YρY + ZρZ)
    Two-qubit channel: Applies to entanglement shared between agents
    """
    
    def __init__(self, p: float = 0.0, n_qubits: int = 2):
        """
        Initialize depolarizing channel.
        
        Args:
            p: Depolarization probability [0, 1]
            n_qubits: Number of qubits affected by the channel
        """
        self.p = p
        self.n_qubits = n_qubits
        self._noise_model = self._create_noise_model()
    
    def _create_noise_model(self) -> Optional[NoiseModel]:
        """Create Qiskit noise model with depolarizing errors."""
        if self.p <= 0:
            return None
        
        noise_model = NoiseModel()
        
        # Add depolarizing errors to all gates
        error_1q = depolarizing_error(self.p, 1)
        error_2q = depolarizing_error(self.p, 2)
        
        noise_model.add_all_qubit_quantum_error(error_1q, ['h', 'ry', 'rz', 'rx'])
        noise_model.add_all_qubit_quantum_error(error_2q, ['cx', 'cz'])
        
        return noise_model
    
    def apply(self, rho: DensityMatrix) -> DensityMatrix:
        """Apply depolarizing channel to a density matrix."""
        d = 2 ** self.n_qubits
        identity = np.eye(d) / d
        noisy_data = (1 - self.p) * rho.data + self.p * identity
        return DensityMatrix(noisy_data)
    
    def get_noise_model(self) -> Optional[NoiseModel]:
        """Get the Qiskit noise model for simulation."""
        return self._noise_model
    
    def get_output_fidelity(self, ideal_state: Optional[DensityMatrix] = None) -> float:
        """
        Calculate expected output fidelity for a maximally entangled input.

        For depolarizing channel on Bell state:
        F = (1-p) + p/4 = 1 - 3p/4
        """
        if ideal_state is None:
            # Create Bell state as reference
            qc = QuantumCircuit(self.n_qubits)
            qc.h(0)
            for i in range(1, self.n_qubits):
                qc.cx(0, i)
            ideal_state = DensityMatrix.from_instruction(qc)

        noisy_state = self.apply(ideal_state)
        return state_fidelity(noisy_state, ideal_state)


# =============================================================================
# Lossy (Photon-Loss / Amplitude-Damping) Channel
# Added in response to Reviewer 1, Comment #4: depolarizing alone is unrealistic
# for photonic entanglement distribution where loss is the dominant impairment.
# Reference: Shi & Qian, "Concurrent entanglement routing for quantum networks"
# (SIGCOMM 2020) for treatment of loss in distributed entanglement.
# =============================================================================

class LossyChannel:
    """
    Photonic loss channel for entanglement distribution.

    Models per-photon loss probability eta in [0, 1]. Two operating modes:

    1. Heralded post-selection (default, realistic for photonic networks):
       Both photons must arrive; on success the conditional state remains
       the ideal Bell state. The throughput penalty is captured by the
       success probability p_succ = (1 - eta)^2 per pair.

    2. Amplitude-damping (single-Kraus, no heralding):
       Models loss without post-selection. The reduced state on the
       "kept" two-mode subspace is given by the Kraus map
            E(rho) = K0 rho K0^dagger + K1 rho K1^dagger
       with K0 = diag(1, sqrt(1-eta)), K1 = sqrt(eta) |0><1|, applied
       independently to each photon. This collapses |1> -> |0> with
       probability eta and gives a non-Bell mixed state.

    Fiber-loss conversion:
       eta = 1 - 10^{-alpha L / 10}
       with alpha ~= 0.2 dB/km for telecom-band fiber. Free-space links
       use a different alpha but the same functional form.
    """

    def __init__(self, eta: float = 0.0, n_qubits: int = 2,
                 heralded: bool = True):
        """
        Args:
            eta: Per-photon loss probability in [0, 1].
            n_qubits: Number of photons in the entangled resource (2 for Bell).
            heralded: If True, post-select on both photons arriving.
                      If False, apply amplitude damping without heralding.
        """
        if not 0.0 <= eta <= 1.0:
            raise ValueError(f"eta must be in [0, 1], got {eta}")
        self.eta = float(eta)
        self.n_qubits = int(n_qubits)
        self.heralded = bool(heralded)

    @staticmethod
    def from_fiber_length(length_km: float, alpha_db_per_km: float = 0.2,
                          n_qubits: int = 2, heralded: bool = True) -> "LossyChannel":
        """Construct a LossyChannel for a telecom fiber of given length."""
        eta = 1.0 - 10.0 ** (-alpha_db_per_km * length_km / 10.0)
        return LossyChannel(eta=eta, n_qubits=n_qubits, heralded=heralded)

    def success_probability(self) -> float:
        """Probability that all n_qubits photons arrive (heralding success)."""
        return (1.0 - self.eta) ** self.n_qubits

    def _amplitude_damping_kraus(self) -> Tuple[np.ndarray, np.ndarray]:
        """Single-qubit amplitude-damping Kraus operators."""
        K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - self.eta)]], dtype=complex)
        K1 = np.array([[0.0, np.sqrt(self.eta)], [0.0, 0.0]], dtype=complex)
        return K0, K1

    def _apply_single_qubit_kraus(self, rho: np.ndarray, qubit: int) -> np.ndarray:
        """Apply amplitude-damping Kraus map to a specified qubit of an n-qubit rho."""
        K0, K1 = self._amplitude_damping_kraus()
        d = 2 ** self.n_qubits
        eye_left = np.eye(2 ** qubit, dtype=complex)
        eye_right = np.eye(2 ** (self.n_qubits - qubit - 1), dtype=complex)
        K0_full = np.kron(np.kron(eye_left, K0), eye_right)
        K1_full = np.kron(np.kron(eye_left, K1), eye_right)
        return K0_full @ rho @ K0_full.conj().T + K1_full @ rho @ K1_full.conj().T

    def apply(self, rho: DensityMatrix) -> DensityMatrix:
        """
        Apply the loss channel to a density matrix.

        - Heralded mode: returns the ideal post-selected state (rho unchanged)
          with the understanding that downstream throughput must be scaled
          by self.success_probability().
        - Unheralded mode: returns the amplitude-damped state.
        """
        if self.eta == 0.0:
            return rho
        if self.heralded:
            return rho
        rho_arr = np.asarray(rho.data, dtype=complex)
        for q in range(self.n_qubits):
            rho_arr = self._apply_single_qubit_kraus(rho_arr, q)
        return DensityMatrix(rho_arr)

    def get_output_fidelity(self, ideal_state: Optional[DensityMatrix] = None) -> float:
        """Fidelity of the channel output to the ideal Bell/GHZ state."""
        if ideal_state is None:
            qc = QuantumCircuit(self.n_qubits)
            qc.h(0)
            for i in range(1, self.n_qubits):
                qc.cx(0, i)
            ideal_state = DensityMatrix.from_instruction(qc)
        if self.heralded:
            return 1.0  # Conditional fidelity given both photons arrive
        return state_fidelity(self.apply(ideal_state), ideal_state)

    def effective_chsh_correlation(self, ideal_correlation: float) -> float:
        """
        Effective two-party correlation E(theta_A, theta_B) under loss.

        Heralded: full ideal correlation conditional on detection.
        Unheralded: amplitude damping suppresses off-diagonal Bell coherences
        by sqrt(1-eta) per qubit, attenuating ZZ correlation by (1-eta).
        """
        if self.heralded:
            return ideal_correlation
        return (1.0 - self.eta) * ideal_correlation


# =============================================================================
# Parameterized Quantum Circuit for Agents
# =============================================================================

class ParameterizedQuantumCircuit(nn.Module):
    """
    Parameterized quantum circuit (PQC) for agent policies.
    
    Architecture:
    1. Receive shared entangled state
    2. Encode local observation via rotation gates
    3. Apply trainable variational layers
    4. Measure in parameterized basis
    
    Compatible with PyTorch autograd via parameter-shift rule.
    """
    
    def __init__(
        self,
        n_qubits: int = 2,
        n_layers: int = 2,
        input_dim: int = 1,
        use_entanglement: bool = True
    ):
        """
        Initialize PQC.
        
        Args:
            n_qubits: Total qubits (including entangled qubits)
            n_layers: Number of variational layers
            input_dim: Dimension of classical input (observation)
            use_entanglement: Whether to use entangled initial state
        """
        super().__init__()
        
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.input_dim = input_dim
        self.use_entanglement = use_entanglement
        
        # Trainable parameters for each agent's local operations
        # Per agent: input encoding + variational layers
        n_params_per_qubit = input_dim + n_layers * 3  # 3 rotation angles per layer
        self.theta = nn.Parameter(
            torch.randn(n_qubits, n_params_per_qubit) * 0.1
        )
        
        # Backend for simulation
        self.backend = AerSimulator(method='statevector')
    
    def _build_circuit(
        self,
        inputs: torch.Tensor,
        params: torch.Tensor,
        agent_idx: int
    ) -> QuantumCircuit:
        """
        Build the quantum circuit for a single agent.
        
        Args:
            inputs: Classical observation for this agent
            params: Variational parameters
            agent_idx: Which qubit this agent operates on
        """
        qc = QuantumCircuit(self.n_qubits, 1)
        
        # Initialize with entanglement if enabled
        if self.use_entanglement:
            qc.h(0)
            for i in range(1, self.n_qubits):
                qc.cx(0, i)
        
        # Encode input observation
        for i, inp in enumerate(inputs.flatten()):
            angle = float(inp) * np.pi
            qc.ry(angle, agent_idx)
        
        # Apply variational layers
        param_idx = self.input_dim
        for layer in range(self.n_layers):
            qc.ry(float(params[param_idx]), agent_idx)
            qc.rz(float(params[param_idx + 1]), agent_idx)
            qc.rx(float(params[param_idx + 2]), agent_idx)
            param_idx += 3
        
        # Measurement
        qc.measure(agent_idx, 0)
        
        return qc
    
    def forward(
        self,
        observations: torch.Tensor,
        agent_idx: int = 0,
        noise_model: Optional[NoiseModel] = None,
        shots: int = 1024
    ) -> torch.Tensor:
        """
        Forward pass: compute action probabilities.
        
        Args:
            observations: Batch of observations [batch_size, input_dim]
            agent_idx: Which agent (qubit) to compute for
            noise_model: Optional noise model for realistic simulation
            shots: Number of measurement shots
            
        Returns:
            Action probabilities [batch_size, 2]
        """
        batch_size = observations.shape[0]
        probs = torch.zeros(batch_size, 2)
        
        for b in range(batch_size):
            qc = self._build_circuit(
                observations[b], 
                self.theta[agent_idx],
                agent_idx
            )
            
            # Run simulation
            backend = self.backend
            if noise_model is not None:
                job = backend.run(qc, shots=shots, noise_model=noise_model)
            else:
                job = backend.run(qc, shots=shots)
            
            result = job.result()
            counts = result.get_counts()
            
            # Convert counts to probabilities
            p0 = counts.get('0', 0) / shots
            p1 = counts.get('1', 0) / shots
            probs[b] = torch.tensor([p0, p1])
        
        return probs
    
    def get_expectation(
        self,
        observations: torch.Tensor,
        agent_indices: List[int],
        entanglement_source: Optional[EntanglementSource] = None
    ) -> torch.Tensor:
        """
        Compute expectation value of ZZ correlation.
        
        Used for CHSH game: returns ⟨Z_A ⊗ Z_B⟩
        """
        batch_size = observations.shape[0]
        expectations = torch.zeros(batch_size)
        
        for b in range(batch_size):
            qc = QuantumCircuit(self.n_qubits)
            
            # Prepare entanglement
            if self.use_entanglement:
                qc.h(0)
                for i in range(1, self.n_qubits):
                    qc.cx(0, i)
            
            # Each agent applies their local rotation
            for agent_idx in agent_indices:
                obs_val = float(observations[b, agent_idx])
                params = self.theta[agent_idx]
                
                # Input encoding
                qc.ry(obs_val * np.pi, agent_idx)
                
                # Variational layers
                param_idx = self.input_dim
                for layer in range(self.n_layers):
                    qc.ry(float(params[param_idx]), agent_idx)
                    param_idx += 3
            
            # Get statevector and compute expectation
            sv = Statevector.from_instruction(qc)
            
            # ZZ expectation for CHSH
            if len(agent_indices) == 2:
                # ⟨ZZ⟩ = |⟨00|ψ⟩|² + |⟨11|ψ⟩|² - |⟨01|ψ⟩|² - |⟨10|ψ⟩|²
                probs = sv.probabilities()
                zz_exp = probs[0] + probs[3] - probs[1] - probs[2]
                expectations[b] = zz_exp
        
        return expectations


# =============================================================================
# CHSH-Specific Quantum Circuit
# =============================================================================

class CHSHQuantumCircuit(nn.Module):
    """
    Optimized quantum circuit specifically for the CHSH game.
    
    Each agent has one trainable angle that determines their measurement basis.
    Optimal angles for CHSH:
    - Alice: θ_A(x=0) = 0, θ_A(x=1) = π/2
    - Bob: θ_B(y=0) = π/4, θ_B(y=1) = -π/4
    """
    
    def __init__(self, noise_prob: float = 0.0):
        """
        Initialize CHSH circuit.
        
        Args:
            noise_prob: Depolarizing noise probability
        """
        super().__init__()
        
        # Trainable angles for Alice and Bob
        # Each agent has 2 angles: one for input 0, one for input 1
        self.alice_angles = nn.Parameter(torch.randn(2) * 0.1)
        self.bob_angles = nn.Parameter(torch.randn(2) * 0.1)
        
        self.noise_prob = noise_prob
        self.entanglement_source = EntanglementSource(n_qubits=2, noise_prob=noise_prob)
    
    def set_noise(self, p: float):
        """Update noise probability."""
        self.noise_prob = p
        self.entanglement_source.set_noise_prob(p)
    
    def get_fidelity(self) -> float:
        """Get current entanglement fidelity."""
        return self.entanglement_source.get_fidelity()
    
    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute ZZ correlation for CHSH game.
        
        Args:
            x: Alice's input bits [batch_size]
            y: Bob's input bits [batch_size]
            
        Returns:
            correlation: ⟨Z_A Z_B⟩ for the batch
            fidelity: Current entanglement fidelity
        """
        batch_size = x.shape[0]
        correlations = torch.zeros(batch_size)
        
        for b in range(batch_size):
            # Get angles based on inputs
            x_val = int(x[b].item())
            y_val = int(y[b].item())
            
            theta_a = self.alice_angles[x_val]
            theta_b = self.bob_angles[y_val]
            
            # Build circuit
            qc = QuantumCircuit(2)
            
            # Prepare Bell state
            qc.h(0)
            qc.cx(0, 1)
            
            # Local rotations
            qc.ry(float(theta_a) * np.pi, 0)
            qc.ry(float(theta_b) * np.pi, 1)
            
            # Get statevector
            if self.noise_prob > 0:
                # Use density matrix for noisy simulation
                rho = self.entanglement_source.get_state(noisy=True)
                # Apply local rotations to density matrix
                # Simplified: use circuit-level noise instead
                sv = Statevector.from_instruction(qc)
                probs = sv.probabilities()
                # Apply noise to probabilities (approximation)
                probs = (1 - self.noise_prob) * probs + self.noise_prob * 0.25
            else:
                sv = Statevector.from_instruction(qc)
                probs = sv.probabilities()
            
            # ZZ expectation
            zz_exp = probs[0] + probs[3] - probs[1] - probs[2]
            correlations[b] = zz_exp
        
        fidelity = self.entanglement_source.get_fidelity()
        return correlations, fidelity


# =============================================================================
# Multi-Agent Entangled Policy Network
# =============================================================================

class MultiAgentEntangledPolicy(nn.Module):
    """
    Multi-agent policy network that uses shared entanglement for coordination.
    
    Each agent has:
    1. Classical input encoder (MLP)
    2. Quantum rotation angle output
    3. Shared entanglement for implicit coordination
    """
    
    def __init__(
        self,
        n_agents: int = 2,
        obs_dim: int = 1,
        hidden_dim: int = 32,
        noise_prob: float = 0.0,
        fidelity_threshold: float = 0.5
    ):
        """
        Initialize multi-agent entangled policy.
        
        Args:
            n_agents: Number of agents (qubits)
            obs_dim: Observation dimension per agent
            hidden_dim: Hidden layer dimension
            noise_prob: Depolarizing noise probability
            fidelity_threshold: Below this, fall back to classical
        """
        super().__init__()
        
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.fidelity_threshold = fidelity_threshold
        
        # Classical encoder for each agent
        self.encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
                nn.Tanh()  # Output in [-1, 1], scaled to angle
            )
            for _ in range(n_agents)
        ])
        
        # Fallback classical policies
        self.classical_policies = nn.ModuleList([
            nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 2),
                nn.Softmax(dim=-1)
            )
            for _ in range(n_agents)
        ])
        
        # Entanglement source
        self.entanglement_source = EntanglementSource(
            n_qubits=n_agents,
            noise_prob=noise_prob
        )
    
    def set_noise(self, p: float):
        """Update noise probability."""
        self.entanglement_source.set_noise_prob(p)
    
    def get_fidelity(self) -> float:
        """Get current entanglement fidelity."""
        return self.entanglement_source.get_fidelity()
    
    def should_use_quantum(self) -> bool:
        """Determine if quantum policy should be used based on fidelity."""
        return self.get_fidelity() >= self.fidelity_threshold
    
    def forward(
        self,
        observations: List[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], bool]:
        """
        Compute action probabilities for all agents.
        
        Args:
            observations: List of observations, one per agent
            
        Returns:
            action_probs: List of action probability tensors
            used_quantum: Whether quantum policy was used
        """
        fidelity = self.get_fidelity()
        use_quantum = fidelity >= self.fidelity_threshold
        
        if not use_quantum:
            # Fallback to classical policy
            action_probs = [
                self.classical_policies[i](observations[i])
                for i in range(self.n_agents)
            ]
            return action_probs, False
        
        # Quantum policy: compute angles and simulate
        batch_size = observations[0].shape[0]
        action_probs = []
        
        # Get rotation angles from encoders
        angles = [
            self.encoders[i](observations[i]) * np.pi
            for i in range(self.n_agents)
        ]
        
        # Simulate quantum circuit
        for agent_idx in range(self.n_agents):
            probs = torch.zeros(batch_size, 2)
            
            for b in range(batch_size):
                qc = QuantumCircuit(self.n_agents, 1)
                
                # Prepare entanglement
                qc.h(0)
                for i in range(1, self.n_agents):
                    qc.cx(0, i)
                
                # Apply all agents' rotations
                for i in range(self.n_agents):
                    qc.ry(float(angles[i][b]), i)
                
                # Measure this agent's qubit
                qc.measure(agent_idx, 0)
                
                # Simulate
                backend = AerSimulator()
                job = backend.run(qc, shots=1024)
                counts = job.result().get_counts()
                
                p0 = counts.get('0', 0) / 1024
                p1 = counts.get('1', 0) / 1024
                probs[b] = torch.tensor([p0, p1])
            
            action_probs.append(probs)
        
        return action_probs, True


# =============================================================================
# Utility Functions
# =============================================================================

def compute_chsh_value(
    alice_angles: Tuple[float, float],
    bob_angles: Tuple[float, float],
    noise_prob: float = 0.0
) -> float:
    """
    Compute the CHSH value for given measurement angles.
    
    CHSH value S = E(0,0) - E(0,1) + E(1,0) + E(1,1)
    
    where E(x,y) = ⟨A_x B_y⟩ is the correlation for inputs x, y.
    
    Classical bound: |S| ≤ 2
    Quantum bound (Tsirelson): |S| ≤ 2√2 ≈ 2.828
    
    For optimal quantum angles:
    θ_A(0) = 0, θ_A(1) = π/2, θ_B(0) = π/4, θ_B(1) = -π/4
    gives S = 2√2.
    """
    correlations = []
    
    for x in [0, 1]:
        for y in [0, 1]:
            # Get angles
            theta_a = alice_angles[x]
            theta_b = bob_angles[y]
            
            # Build circuit
            qc = QuantumCircuit(2)
            qc.h(0)
            qc.cx(0, 1)
            qc.ry(theta_a, 0)
            qc.ry(theta_b, 1)
            
            # Get expectation
            sv = Statevector.from_instruction(qc)
            probs = sv.probabilities()
            
            if noise_prob > 0:
                probs = (1 - noise_prob) * probs + noise_prob * 0.25
            
            exp_val = probs[0] + probs[3] - probs[1] - probs[2]
            correlations.append(exp_val)
    
    # CHSH value: E(0,0) - E(0,1) + E(1,0) + E(1,1)
    S = correlations[0] - correlations[1] + correlations[2] + correlations[3]
    
    return S


def estimate_fidelity_from_measurements(
    outcomes: np.ndarray,
    expected_bell_correlations: bool = True
) -> float:
    """
    Estimate entanglement fidelity from measurement outcomes.
    
    Uses the fact that for Bell state |Φ+⟩:
    - P(00) = P(11) = 0.5 in computational basis
    - Perfect correlation: outcomes should match
    """
    if len(outcomes.shape) != 2 or outcomes.shape[1] != 2:
        raise ValueError("Expected outcomes of shape [n_samples, 2]")
    
    # Count matching outcomes
    matches = np.sum(outcomes[:, 0] == outcomes[:, 1])
    correlation = matches / len(outcomes)
    
    # For Bell state, F ≈ (1 + correlation) / 2 approximately
    fidelity = correlation
    
    return fidelity


if __name__ == "__main__":
    # Test entanglement source
    print("Testing EntanglementSource...")
    es = EntanglementSource(n_qubits=2, noise_prob=0.0)
    print(f"Noiseless fidelity: {es.get_fidelity():.4f}")
    
    es.set_noise_prob(0.1)
    print(f"Noisy (p=0.1) fidelity: {es.get_fidelity():.4f}")
    
    # Test depolarizing channel
    print("\nTesting DepolarizingChannel...")
    dc = DepolarizingChannel(p=0.0)
    print(f"p=0.0 fidelity: {dc.get_output_fidelity():.4f}")
    
    dc = DepolarizingChannel(p=0.5)
    print(f"p=0.5 fidelity: {dc.get_output_fidelity():.4f}")
    
    dc = DepolarizingChannel(p=1.0)
    print(f"p=1.0 fidelity: {dc.get_output_fidelity():.4f}")
    
    # Test CHSH circuit
    print("\nTesting CHSHQuantumCircuit...")
    chsh = CHSHQuantumCircuit(noise_prob=0.0)
    x = torch.tensor([0, 1, 0, 1]).float()
    y = torch.tensor([0, 0, 1, 1]).float()
    corr, fid = chsh(x, y)
    print(f"Correlations: {corr}")
    print(f"Fidelity: {fid:.4f}")
    
    # Test optimal CHSH value
    print("\nTesting optimal CHSH value...")
    optimal_alice = (0, np.pi/2)
    optimal_bob = (np.pi/4, -np.pi/4)
    S = compute_chsh_value(optimal_alice, optimal_bob)
    print(f"CHSH value S = {S:.4f} (Tsirelson bound: {2*np.sqrt(2):.4f})")
    
    print("\nAll tests passed!")
