# Autonomous Maze-Solving Agent — Q-Learning & DQN

**Devnexes Digital Solutions — AI Internship Project (4-Week Track)**

An autonomous reinforcement-learning agent that learns to navigate a grid maze,
avoid walls, and reach a goal cell — implemented two ways: **tabular Q-Learning**
and a **PyTorch Deep Q-Network (DQN)** with experience replay and a target network.

---

## 1. Project Structure

```
maze_rl_project/
├── env/
│   └── grid_world.py        # Module 1: custom Gymnasium GridWorld maze
├── agents/
│   ├── q_learning.py        # Module 2: tabular Q-Learning agent
│   └── dqn.py                # Module 3: PyTorch DQN (replay buffer + target net)
├── train_q_learning.py       # Week 2: train & plot Q-Learning agent
├── train_dqn.py               # Week 3: train & plot DQN agent
├── evaluate.py                 # Week 4: evaluate both agents on dynamic obstacles
├── results/                    # generated: plots, trained weights, report
├── requirements.txt
└── README.md
```

## 2. Installation

Requires Python 3.9+.

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Dependencies** (100% free / open-source):
- `gymnasium` — environment API
- `torch` — DQN neural network
- `numpy` — numerical arrays / Q-table
- `matplotlib` — reward curve plots

## 3. How to Run

```bash
# Week 2: train tabular Q-Learning
python train_q_learning.py --episodes 800

# Week 3: train DQN
python train_dqn.py --episodes 400

# Week 4: evaluate both agents on a maze with dynamic obstacles + plot comparison
python evaluate.py
```

All outputs (trained weights, reward-curve PNGs, evaluation report) are written to `results/`.

## 4. Environment Design (Module 1)

`GridWorldMazeEnv` is a custom Gymnasium-compatible environment:

- **Grid:** 8×8 maze with static wall cells (`1`) and free cells (`0`).
- **Actions (Discrete(4)):** `UP`, `DOWN`, `LEFT`, `RIGHT`.
- **Observation:** normalized `(row, col)` agent position, `Box(2,)`.
- **Reward shaping:**
  - `-0.01` per step (encourages shorter paths)
  - `-0.5` for hitting a wall or the grid boundary (invalid move)
  - `+10.0` for reaching the goal
  - Dynamic-obstacle mode adds an extra penalty and early termination on collision.
- **Dynamic obstacles (Week 4):** optional randomly-wandering obstacles used only
  at evaluation time, to test whether a policy generalizes beyond the exact
  conditions it was trained under.

## 5. Q-Learning (Module 2)

Standard tabular update rule:

```
Q(s, a) ← Q(s, a) + α · [ r + γ · max_a' Q(s', a') − Q(s, a) ]
```

- Q-table shape: `(rows, cols, actions)`.
- **Epsilon-greedy** exploration with exponential decay
  (`ε: 1.0 → 0.05`, decay `0.995`/episode) — this is the key lever for the
  "poor convergence" failure mode called out in the task brief: too little
  decay never exploits the learned policy; too much decay collapses into
  early, suboptimal exploitation.

## 6. Deep Q-Network (Module 3)

- **Q-network:** 2 → 64 → 64 → 4 fully-connected MLP (ReLU activations).
- **Experience Replay Buffer:** capacity 20,000 transitions, sampled in random
  mini-batches of 64 — this decorrelates consecutive states, which is the main
  source of instability mentioned in the task's technical challenge.
- **Target Network:** a frozen copy of the policy network used to compute
  TD targets, synced every 200 gradient steps — stops the network from
  "chasing a moving target" during training.
- **Loss:** Smooth L1 (Huber) loss with gradient clipping for stability.

## 7. Results

| Agent | Training success rate | Eval. success rate (w/ dynamic obstacles) | Avg. eval. reward |
|---|---|---|---|
| Q-Learning | 100% | 38.0% | 3.07 |
| DQN | 100% | 53.0% | 4.71 |

*(See `results/q_learning_reward_curve.png`, `results/dqn_reward_curve.png`, and
`results/evaluation_comparison.png` for plots, and `results/evaluation_report.md`
for the full table.)*

**Takeaway:** both agents fully solve the static maze they were trained on.
When tested against dynamic obstacles never seen during training, the DQN's
learned function approximation generalizes noticeably better than the
Q-table's memorized per-cell values, at the cost of longer training time and
more hyperparameters to tune.

## 8. Key Design Decisions & Challenges

- **Reward balance:** a small per-step penalty was needed so agents prefer
  short paths, but it had to stay small relative to the wall penalty and goal
  reward or agents learned to avoid moving entirely.
- **Epsilon decay schedule:** tuned per-agent — DQN needed a slower decay
  than Q-Learning since it also needs a full buffer of diverse experience
  before its gradient updates are meaningful.
- **Target-network sync frequency:** updating too often reintroduces DQN's
  instability; too rarely slows learning. 200 steps was a good balance for
  this environment size.

## 9. Next Steps (Extensions)

- Log training curves live to TensorBoard (`torch.utils.tensorboard.SummaryWriter`).
- Add a convolutional DQN variant taking the full maze image as input instead
  of just the (row, col) position.
- Curriculum learning: gradually increase the number of dynamic obstacles.

---
*Devnexes Digital Solutions — Official Internship Project Specification Document*
