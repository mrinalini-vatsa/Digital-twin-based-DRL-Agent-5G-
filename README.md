# Digital Twin-Based DRL Agent for 5G Network Slicing

## Overview

This project implements a Deep Reinforcement Learning (DRL)-based resource allocation framework for 5G network slicing using a Digital Twin environment.

The framework models three major 5G service categories — Enhanced Mobile Broadband (eMBB), Massive Machine-Type Communications (mMTC), and Ultra-Reliable Low-Latency Communications (URLLC) — and uses reinforcement learning to dynamically allocate Physical Resource Blocks (PRBs) according to changing network conditions.

A simulated network environment is used to train and evaluate the DRL agent, enabling adaptive resource allocation while considering the varying requirements of different network slices.

## Key Features

- **5G Network Slicing:** Models eMBB, mMTC, and URLLC service categories.
- **Digital Twin Environment:** Provides a simulated representation of network conditions for agent training and evaluation.
- **Deep Reinforcement Learning:** Implements an agent for learning adaptive resource allocation policies.
- **Dynamic PRB Allocation:** Optimizes resource distribution across network slices based on observed network states.
- **Training and Evaluation:** Includes scripts for agent training, performance evaluation, and visualization of training results.

## Project Structure

| File | Description |
|---|---|
| `agent.py` | DRL agent implementation |
| `common.py` | Shared utilities and common functions |
| `train.py` | Agent training pipeline |
| `evaluate.py` | Evaluation of the trained agent |
| `fake_ns3.py` | Simulated network environment |
| `plot_training.py` | Training performance visualization |
| `run.sh` | Execution script |

## Technologies Used

- Python
- Deep Reinforcement Learning
- 5G Network Slicing
- Digital Twin Simulation
- NS-3-inspired network environment

## Getting Started

### Prerequisites

- Python 3.x
- Required Python dependencies

### Installation

Clone the repository:

```bash
git clone https://github.com/mrinalini-vatsa/Digital-twin-based-DRL-Agent-5G-.git
cd Digital-twin-based-DRL-Agent-5G-
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

*Note: Add a requirements.txt file containing the actual project dependencies before using this command.*

### Running the Project

Execute the training script:

```bash
python train.py
```

Evaluate the trained agent:

```bash
python evaluate.py
```

Generate training visualizations:

```bash
python plot_training.py
```

## Research Context

This project explores the application of Digital Twin technology and Deep Reinforcement Learning for intelligent resource management in 5G networks, with a focus on adaptive and efficient network slicing.

---

**Developed as part of an undergraduate research dissertation at Jawaharlal Nehru University (JNU).**
