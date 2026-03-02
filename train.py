"""
Training Script for Snake AI
==============================
This script trains the DQN agent to play the Snake game.
Tracks and saves 4 charts: Score, Loss, Epsilon decay, AI vs Random comparison.

Usage:
    python train.py [--episodes N] [--speed S] [--no-render]
"""

import sys
import os
import argparse
import random
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from snake_env import SnakeGameEnv
from dqn_agent import DQNAgent


def _save_fig(fig, path):
    """Save a Figure to disk using the Agg backend (no GUI needed)."""
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved {os.path.basename(path)}")


def save_all_plots(scores, mean_scores, losses, epsilons, save_dir):
    """Save all training charts as PNG files (GUI-independent)."""
    os.makedirs(save_dir, exist_ok=True)

    # ---- 1. Training Progress (Score) ----
    fig1 = Figure(figsize=(10, 5))
    ax1 = fig1.add_subplot(111)
    ax1.plot(scores, alpha=0.5, color="blue", label="Score per game")
    ax1.plot(mean_scores, color="red", linewidth=2, label="Running average")
    ax1.set_xlabel("Number of Games")
    ax1.set_ylabel("Score")
    ax1.set_title("Training Progress - Score per Episode")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    _save_fig(fig1, os.path.join(save_dir, "training_progress.png"))

    # ---- 2. Loss Curve ----
    fig2 = Figure(figsize=(10, 5))
    ax2 = fig2.add_subplot(111)
    ax2.plot(losses, alpha=0.4, color="orange", label="Loss per episode")
    if len(losses) >= 10:
        window = 10
        smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")
        ax2.plot(
            range(window - 1, len(losses)),
            smoothed,
            color="red",
            linewidth=2,
            label=f"Smoothed (window={window})",
        )
    ax2.set_xlabel("Number of Games")
    ax2.set_ylabel("Loss")
    ax2.set_title("Training Loss Curve")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    _save_fig(fig2, os.path.join(save_dir, "loss_curve.png"))

    # ---- 3. Epsilon Decay ----
    fig3 = Figure(figsize=(10, 5))
    ax3 = fig3.add_subplot(111)
    ax3.plot(epsilons, color="green", linewidth=2)
    ax3.set_xlabel("Number of Games")
    ax3.set_ylabel("Epsilon (Exploration Rate)")
    ax3.set_title("Epsilon-Greedy Exploration Decay")
    ax3.set_ylim(-0.02, max(epsilons) * 1.1)
    ax3.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax3.fill_between(range(len(epsilons)), epsilons, alpha=0.2, color="green")
    ax3.grid(True, alpha=0.3)
    fig3.tight_layout()
    _save_fig(fig3, os.path.join(save_dir, "epsilon_decay.png"))


def save_comparison_plot(agent, save_dir, num_eval_games=50):
    """Run evaluation and save AI vs Random comparison chart."""
    os.makedirs(save_dir, exist_ok=True)

    # Evaluate trained agent (no exploration)
    game = SnakeGameEnv(render=False)
    ai_scores = []
    for _ in range(num_eval_games):
        state = game.reset()
        done = False
        while not done:
            action = agent.get_action_no_explore(state)
            _, done, score = game.step(action)
            state = game.get_state()
        ai_scores.append(score)

    # Evaluate random agent
    rand_scores = []
    for _ in range(num_eval_games):
        game.reset()
        done = False
        while not done:
            action = random.randint(0, 2)
            _, done, score = game.step(action)
        rand_scores.append(score)

    # ---- 4. AI vs Random Comparison ----
    fig4 = Figure(figsize=(14, 5))
    ax_box = fig4.add_subplot(121)
    ax_bar = fig4.add_subplot(122)

    # Box plot
    bp = ax_box.boxplot(
        [rand_scores, ai_scores],
        tick_labels=["Random Agent", "Trained DQN"],
        widths=0.5,
        patch_artist=True,
    )
    bp["boxes"][0].set_facecolor("lightcoral")
    bp["boxes"][1].set_facecolor("lightgreen")
    ax_box.set_ylabel("Score")
    ax_box.set_title(f"Score Distribution ({num_eval_games} games each)")
    ax_box.grid(True, alpha=0.3)

    # Bar chart of averages
    means = [np.mean(rand_scores), np.mean(ai_scores)]
    bars = ax_bar.bar(
        ["Random Agent", "Trained DQN"],
        means,
        color=["lightcoral", "lightgreen"],
        edgecolor="black",
    )
    ax_bar.set_ylabel("Average Score")
    ax_bar.set_title("Average Score Comparison")
    ax_bar.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, means):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            f"{val:.1f}",
            ha="center",
            fontweight="bold",
            fontsize=12,
        )

    fig4.tight_layout()
    _save_fig(fig4, os.path.join(save_dir, "ai_vs_random.png"))

    print(f"  Random Agent  -> Avg: {np.mean(rand_scores):.1f}, Best: {max(rand_scores)}")
    print(f"  Trained DQN   -> Avg: {np.mean(ai_scores):.1f}, Best: {max(ai_scores)}")


def train(num_episodes=200, speed=200, render=True, model_dir="model"):
    """Main training loop for the Snake AI agent."""
    scores = []
    mean_scores = []
    losses = []
    epsilons = []
    total_score = 0
    best_score = 0

    agent = DQNAgent(gamma=0.9)
    game = SnakeGameEnv(speed=speed, render=render)

    # Try to set up real-time plot (optional, may fail without display)
    live_plot = False
    try:
        import matplotlib
        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt
        plt.ion()
        _, ax = plt.subplots(figsize=(10, 5))
        live_plot = True
    except Exception:
        print("  (Live plot disabled - no display available)")

    print("=" * 60)
    print("  Snake AI - Deep Q-Learning Training")
    print("=" * 60)
    print(f"  Episodes: {num_episodes}")
    print(f"  Learning Rate: 0.001")
    print(f"  Discount Factor (gamma): 0.9")
    print(f"  Epsilon Decay: 80 -> 0 over first 80 games")
    print(f"  Replay Memory Size: 100,000")
    print(f"  Batch Size: 1,000")
    print("=" * 60)

    try:
        while agent.n_games < num_episodes:
            state_old = game.get_state()
            action = agent.get_action(state_old)
            reward, done, score = game.step(action)
            state_new = game.get_state()

            agent.train_short_memory(state_old, action, reward, state_new, done)
            agent.remember(state_old, action, reward, state_new, done)

            if done:
                game.reset()
                agent.n_games += 1

                episode_loss = agent.train_long_memory()
                losses.append(episode_loss if episode_loss is not None else 0)

                epsilon_val = max(80 - agent.n_games, 0) / 200.0
                epsilons.append(epsilon_val)

                scores.append(score)
                total_score += score
                mean_score = total_score / agent.n_games
                mean_scores.append(mean_score)

                if score > best_score:
                    best_score = score
                    agent.model.save(model_dir=model_dir)

                print(
                    f"Game {agent.n_games:4d} | "
                    f"Score: {score:3d} | "
                    f"Best: {best_score:3d} | "
                    f"Avg: {mean_score:.1f} | "
                    f"Loss: {losses[-1]:.4f} | "
                    f"Eps: {epsilon_val:.2f}"
                )

                if live_plot:
                    try:
                        ax.clear()
                        ax.plot(scores, alpha=0.5, color="blue", label="Score")
                        ax.plot(mean_scores, color="red", linewidth=2, label="Average")
                        ax.set_xlabel("Games")
                        ax.set_ylabel("Score")
                        ax.set_title("Snake AI Training (live)")
                        ax.legend(loc="upper left")
                        ax.grid(True, alpha=0.3)
                        plt.pause(0.01)
                    except Exception:
                        live_plot = False

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")

    finally:
        # Always save model + plots, no matter how we exit
        agent.model.save(file_name="model_final.pth", model_dir=model_dir)

        if live_plot:
            try:
                plt.ioff()
                plt.close("all")
            except Exception:
                pass

        if len(scores) == 0:
            print("No episodes completed, nothing to save.")
            return

        # Save all 4 plots using Agg backend (no GUI needed)
        plot_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
        print(f"\nSaving training plots to {plot_dir} ...")
        save_all_plots(scores, mean_scores, losses, epsilons, plot_dir)
        save_comparison_plot(agent, plot_dir)

        print("\n" + "=" * 60)
        print(f"  Training Complete!")
        print(f"  Total Games: {agent.n_games}")
        print(f"  Best Score: {best_score}")
        print(f"  Final Average: {mean_scores[-1]:.1f}")
        print(f"  All plots saved to: {plot_dir}/")
        print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Snake AI with Deep Q-Learning")
    parser.add_argument(
        "--episodes", type=int, default=200, help="Number of training episodes"
    )
    parser.add_argument(
        "--speed", type=int, default=200, help="Game speed during training (FPS)"
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Disable Pygame rendering for faster training",
    )
    args = parser.parse_args()

    model_save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
    train(
        num_episodes=args.episodes,
        speed=args.speed,
        render=not args.no_render,
        model_dir=model_save_dir,
    )
