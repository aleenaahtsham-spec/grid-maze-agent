"""
Week 2: Train the tabular Q-Learning agent on the fixed maze layout.

Usage:
    python train_q_learning.py --episodes 1000
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt

from env.grid_world import GridWorldMazeEnv
from agents.q_learning import QLearningAgent


def moving_average(x, window=20):
    if len(x) < window:
        return np.array(x)
    return np.convolve(x, np.ones(window) / window, mode="valid")


def train(episodes=1000, max_steps=200, seed=0):
    np.random.seed(seed)
    env = GridWorldMazeEnv(max_steps=max_steps)
    agent = QLearningAgent(n_rows=env.n_rows, n_cols=env.n_cols)

    episode_rewards = []
    episode_lengths = []
    success_flags = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        total_reward = 0.0
        for t in range(max_steps):
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.update(obs, action, reward, next_obs, terminated)
            obs = next_obs
            total_reward += reward
            if done:
                break

        agent.decay_epsilon()
        episode_rewards.append(total_reward)
        episode_lengths.append(t + 1)
        success_flags.append(1 if info["agent_pos"] == env.goal else 0)

        if (ep + 1) % 100 == 0:
            avg_r = np.mean(episode_rewards[-100:])
            success_rate = np.mean(success_flags[-100:]) * 100
            print(
                f"Episode {ep+1:5d} | AvgReward(last100)={avg_r:6.2f} "
                f"| Success%={success_rate:5.1f} | Epsilon={agent.epsilon:.3f}"
            )

    os.makedirs("results", exist_ok=True)
    agent.save("results/q_table.npy")

    # Plot reward curve
    plt.figure(figsize=(8, 5))
    plt.plot(episode_rewards, alpha=0.3, label="Episode reward")
    if len(episode_rewards) >= 20:
        ma = moving_average(episode_rewards, 20)
        plt.plot(range(19, len(episode_rewards)), ma, label="Moving avg (20)")
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.title("Q-Learning Training Reward Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/q_learning_reward_curve.png", dpi=150)
    print("Saved: results/q_learning_reward_curve.png")
    print("Saved: results/q_table.npy")

    return episode_rewards, success_flags


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(episodes=args.episodes, max_steps=args.max_steps, seed=args.seed)
