# eMARL

Source code for eMARL: Entanglement-Assisted Multi-Agent Reinforcement Learning for zero-signaling coordination in 6G edge networks.

## Contents

- `src/agents.py` - eMARL agent and policy implementations.
- `src/baselines.py` - classical MARL baselines including CommNet and TarMAC.
- `src/baseline_comparison.py` - baseline comparison experiments.
- `src/environments.py` - CHSH and Cell-Free MIMO environments.
- `src/evaluation.py` - CHSH evaluation utilities.
- `src/experiments.py` - main experiment phases, including noise and loss robustness.
- `src/quantum_layers.py` - Qiskit quantum layers, channels, and circuits.
- `src/visualization.py` - plotting utilities.
- `src/run_experiments.py` - command-line entry point.

Generated figures, logs, result JSON files, manuscript files, and bytecode caches are intentionally excluded.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python src/run_experiments.py --quick_test
python src/run_experiments.py --phase 1
python src/run_experiments.py --phase 2b
python src/run_experiments.py --baselines
```

