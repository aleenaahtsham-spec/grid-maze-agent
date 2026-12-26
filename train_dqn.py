"""
Week 3: Train the PyTorch DQN agent (with Experience Replay + Target Network)
on the maze environment.

Usage:
    python train_dqn.py --episodes 500
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt

from env.grid_world import GridWorldMazeEnv
from agents.dqn import DQNAgent


def moving_average(x, window=20):
    if len(x) < window:
        return np.array(x)
    return np.convolve(x, np.ones(window) / window, mode="valid")


def train(episodes=500, max_steps=200, seed=0):
    np.random.seed(seed)
    env = GridWorldMazeEnv(max_steps=max_steps)
    agent = DQNAgent(obs_dim=2, n_actions=4)

    episode_rewards = []
    episode_losses = []
    success_flags = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        total_reward = 0.0
        ep_losses = []
        for t in range(max_steps):
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.store(obs, action, reward, next_obs, float(terminated))
            loss = agent.train_step()
            if loss is not None:
                ep_losses.append(loss)
            obs = next_obs
            total_reward += reward
            if done:
                break

        agent.decay_epsilon()
        episode_rewards.append(total_reward)
        episode_losses.append(np.mean(ep_losses) if ep_losses else 0.0)
        success_flags.append(1 if info["agent_pos"] == env.goal else 0)

        if (ep + 1) % 25 == 0:
            avg_r = np.mean(episode_rewards[-25:])
            success_rate = np.mean(success_flags[-25:]) * 100
            print(
                f"Episode {ep+1:5d} | AvgReward(last25)={avg_r:6.2f} "
                f"| Success%={success_rate:5.1f} | Epsilon={agent.epsilon:.3f} "
                f"| BufferSize={len(agent.replay_buffer)}"
            )

    os.makedirs("results", exist_ok=True)
    agent.save("results/dqn_policy.pt")

    # Plot reward curve
    plt.figure(figsize=(8, 5))
    plt.plot(episode_rewards, alpha=0.3, label="Episode reward")
    if len(episode_rewards) >= 20:
        ma = moving_average(episode_rewards, 20)
        plt.plot(range(19, len(episode_rewards)), ma, label="Moving avg (20)")
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.title("DQN Training Reward Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/dqn_reward_curve.png", dpi=150)
    print("Saved: results/dqn_reward_curve.png")
    print("Saved: results/dqn_policy.pt")

    return episode_rewards, success_flags


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(episodes=args.episodes, max_steps=args.max_steps, seed=args.seed)
