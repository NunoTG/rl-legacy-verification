# RL Framework for Behavioral Verification in Legacy Web Systems

This repository contains the complete implementation of the two-phase Reinforcement Learning framework described in the paper *"From UI Consistency to Security Assurance: A Reinforcement Learning Framework for Behavioral Verification in Legacy Web Systems"*.

## Repository Structure

| File | Description |
|------|-------------|
| `GroceryEnvCurriculum.py` | Gymnasium environment wrapper implementing the three-phase curriculum learning pipeline and UI/Backend Inconsistency detector |
| `GroceryEnv.py` | Base environment wrapper (earlier version, kept for reference) |
| `train_agent.py` | DQN training pipeline across Easy, Medium, and Hard curriculum phases |
| `evaluate_agent.py` | Evaluation script producing success rate, reward metrics, and action frequency reports |
| `main.py` | Legacy grocery web application (FastAPI) — the target testbed |
| `managers_db.py` | Database managers for the client and purchase tables (MySQL) |
| `schemas.py` | Pydantic schemas for the target application API |
| `index_rl_training.html` | Frontend of the legacy grocery testbed |
| `Dockerfile.rl` | Dockerfile for the RL Agent Service |
| `compose.yaml` | Docker Compose manifest orchestrating all four services |
| `training_curves.png` | Training reward curves across the three curriculum phases (Figure 3 in the paper) |
| `evaluation_plots.png` | Evaluation results over 20 episodes (Figure 4 in the paper) |

## Requirements

- Docker and Docker Compose
- A machine with at least 8 GB RAM and 4 CPU cores
- GPU optional but recommended for faster training (tested on NVIDIA RTX 3090)

The expected total runtime to reproduce the full training and evaluation pipeline is approximately **3 hours** on equivalent hardware (Intel Core i9-12900K, 64 GB RAM, NVIDIA RTX 3090).

## Reproduction Instructions

### Step 1 — Clone the repository

```bash
git clone <repository-url>
cd <repository-name>
```

### Step 2 — Start the infrastructure

```bash
docker-compose up -d database mercearia-app selenium-hub chrome
```

Wait approximately 30 seconds for all services to become healthy.

### Step 3 — Train the agent

Edit `compose.yaml` and set the RL agent command to:

```yaml
command: ["python", "train_agent.py"]
```

Then run:

```bash
docker-compose up rl-agent
```

This executes the three-phase curriculum:
- **Phase Easy** (2,000 steps): client registration sub-flow
- **Phase Medium** (5,000 steps): client registration + product selection
- **Phase Hard** (25,000 steps): complete normative purchase flow with UI/Backend Inconsistency monitoring

The trained model is saved to `rl_models/phase3_hard_final.zip`.

### Step 4 — Evaluate the agent

Edit `compose.yaml` and set the RL agent command to:

```yaml
command: ["python", "evaluate_agent.py"]
```

Then run:

```bash
docker-compose up rl-agent
```

The evaluation runs 20 episodes in deterministic mode and prints a report with success rate, mean reward, and action frequency distribution.

### Expected Results

| Metric | Expected Value |
|--------|---------------|
| Training episodes | ~671 |
| Evaluation episodes | 20 |
| Success rate | ~45% (9/20) |
| Avg. steps to completion (successful) | ~40.7 |
| Avg. episode reward (successful) | ~+321 |
| Avg. episode reward (overall) | ~-121.9 |

## Hardware Configuration

All experiments reported in the paper were conducted on:
- OS: Ubuntu 22.04 LTS
- CPU: Intel Core i9-12900K (16 cores, 3.2 GHz)
- RAM: 64 GB DDR4
- GPU: NVIDIA GeForce RTX 3090 (24 GB VRAM)

## Notes

- The `compose.yaml` configures the Selenium Grid with a 2 GB shared memory allocation (`shm_size: 2gb`) to prevent Out-of-Memory crashes during extended training sessions.
- The target application (`main.py`) contains a deliberate logic gap vulnerability in the checkout flow, which serves as the controlled evaluation target described in the paper.
- The RL agent uses symbolic state representation ($s_t \in \mathbb{R}^{12}$) rather than pixel-based inputs, making training significantly faster than visual RL approaches.
