"""
Week 4: Evaluation & Reward Plots
====================================
Loads the trained Q-Learning and DQN agents, tests them on the maze
WITH dynamic obstacles (harder than training conditions), and produces
a comparison plot + summary report.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import torch

from env.grid_world import GridWorldMazeEnv
from agents.q_learning import QLearningAgent
from agents.dqn import DQNAgent


def evaluate_agent(agent_type, agent, n_episodes=100, dynamic_obstacles=3, max_steps=200, seed=42):
    env = GridWorldMazeEnv(max_steps=max_steps, n_dynamic_obstacles=dynamic_obstacles)
    rewards, successes, lengths = [], [], []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        total_reward = 0.0
        for t in range(max_steps):
            action = agent.select_action(obs, greedy=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        rewards.append(total_reward)
        successes.append(1 if info["agent_pos"] == env.goal else 0)
        lengths.append(t + 1)

    return {
        "agent": agent_type,
        "avg_reward": float(np.mean(rewards)),
        "success_rate": float(np.mean(successes) * 100),
        "avg_length": float(np.mean(lengths)),
        "rewards": rewards,
    }


def main():
    env_ref = GridWorldMazeEnv()

    results = []

    # --- Q-Learning ---
    q_path = "results/q_table.npy"
    if os.path.exists(q_path):
        q_agent = QLearningAgent(n_rows=env_ref.n_rows, n_cols=env_ref.n_cols)
        q_agent.load(q_path)
        results.append(evaluate_agent("Q-Learning", q_agent))
    else:
        print("No Q-table found. Run train_q_learning.py first.")

    # --- DQN ---
    dqn_path = "results/dqn_policy.pt"
    if os.path.exists(dqn_path):
        dqn_agent = DQNAgent(obs_dim=2, n_actions=4)
        dqn_agent.load(dqn_path)
        results.append(evaluate_agent("DQN", dqn_agent))
    else:
        print("No DQN policy found. Run train_dqn.py first.")

    if not results:
        return

    print("\n=== Evaluation on maze WITH dynamic obstacles ===")
    for r in results:
        print(
            f"{r['agent']:12s} | Success rate: {r['success_rate']:5.1f}% "
            f"| Avg reward: {r['avg_reward']:6.2f} | Avg episode length: {r['avg_length']:5.1f}"
        )

    # Bar chart comparison
    os.makedirs("results", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    names = [r["agent"] for r in results]

    axes[0].bar(names, [r["success_rate"] for r in results], color=["#4C72B0", "#DD8452"][: len(results)])
    axes[0].set_ylabel("Success rate (%)")
    axes[0].set_title("Goal-reaching success rate\n(with dynamic obstacles)")
    axes[0].set_ylim(0, 100)

    axes[1].bar(names, [r["avg_reward"] for r in results], color=["#4C72B0", "#DD8452"][: len(results)])
    axes[1].set_ylabel("Average episode reward")
    axes[1].set_title("Average reward\n(with dynamic obstacles)")

    plt.tight_layout()
    plt.savefig("results/evaluation_comparison.png", dpi=150)
    print("\nSaved: results/evaluation_comparison.png")

    # Write a short text report
    with open("results/evaluation_report.md", "w") as f:
        f.write("# Week 4 Evaluation Report\n\n")
        f.write("Agents were trained on a static maze, then evaluated on the same maze ")
        f.write("with 3 randomly-moving dynamic obstacles added (unseen during training).\n\n")
        f.write("| Agent | Success Rate | Avg Reward | Avg Episode Length |\n")
        f.write("|---|---|---|---|\n")
        for r in results:
            f.write(
                f"| {r['agent']} | {r['success_rate']:.1f}% | {r['avg_reward']:.2f} | {r['avg_length']:.1f} |\n"
            )
    print("Saved: results/evaluation_report.md")


if __name__ == "__main__":
    main()
