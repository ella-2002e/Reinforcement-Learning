# 🚦 Reinforcement Learning for Traffic Light Control

This project implements **Reinforcement Learning (RL)** methods for optimizing traffic signal control at a simplified intersection, as part of **CS 7642: Reinforcement Learning Project 1**.  

It includes both **planning algorithms** (Value Iteration, Policy Iteration) and **learning agents** (Q-Learning, SARSA), and evaluates their performance under different reward functions, terminal conditions, traffic flow patterns, and hyperparameters.

---

## 📂 Project Structure

- `traffic_simulator.py` — Simulator for traffic arrivals and departures (Poisson-based).  
- `traffic_environment.py` — Gymnasium-compatible environment with configurable reward functions and terminal conditions.  
- `rl_planners.py` — Planning methods: Value Iteration and Policy Iteration.  
- `rl_agents.py` — RL agents: base Agent class, Q-Learning, and SARSA implementations.  
- `traffic_execution.py` — Main script to run training, evaluation, and experiments.  
- `evaluation_results/` — Folder where CSV outputs from evaluation are saved.  
- `learning_curves/` — Folder where training plots (rewards, epsilon decay) are saved.  
- `README.md` — Project documentation (this file).  

---

## Modifying the Environment

### 1. Reward Functions
Reward functions are defined in **`traffic_environment.py`** inside the `get_rewards()` function.  
Available options:
- `clear_intersection` — reward for fully clearing the intersection.  
- `min_waittime` — penalizes long queues, encourages balanced flow.  
- `min_total_cars` — penalizes total cars waiting, encourages throughput.  
- `clear_intersection_with_queue_bonus` — shaped reward combining clearing bonus with queue-reduction reward.  

Select a reward function in **`traffic_execution.py`**:
```python
env = TrafficEnv(reward_type="min_waittime", max_steps=200)
