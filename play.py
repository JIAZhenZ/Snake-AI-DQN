"""
Play/Demo Script for Snake AI
===============================
This script loads a trained DQN model and demonstrates the AI playing
the Snake game. It can also run in human-play mode for comparison.

The demo shows:
  - The trained AI agent controlling the snake
  - Real-time display of score and game state
  - Statistics at the end of each game

Usage:
    python play.py              # AI plays with trained model
    python play.py --human      # Human plays with keyboard
    python play.py --games 10   # AI plays 10 games
"""

import sys
import os
import argparse
import pygame
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from snake_env import SnakeGameEnv, SnakeGameHuman, FONT, WHITE, BLOCK_SIZE
from dqn_model import DQN
from dqn_agent import DQNAgent


def play_ai(model_path=None, num_games=5, speed=15):
    """
    Run the trained AI agent to play the Snake game.

    Args:
        model_path (str): Path to the trained model file
        num_games (int): Number of games to play
        speed (int): Game speed (FPS)
    """
    # Initialize agent and load trained model
    agent = DQNAgent()

    if model_path and os.path.exists(model_path):
        agent.model.load(
            file_name=os.path.basename(model_path),
            model_dir=os.path.dirname(model_path),
        )
        print(f"Loaded model from: {model_path}")
    else:
        default_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "model", "model.pth"
        )
        if os.path.exists(default_path):
            agent.model.load(model_dir=os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "model"
            ))
        else:
            print("Warning: No trained model found. Agent will use random actions.")
            print(f"Expected model at: {default_path}")
            print("Run train.py first to train the model.")

    game = SnakeGameEnv(speed=speed, render=True)

    scores = []
    print("\n" + "=" * 50)
    print("  Snake AI - Demo Mode")
    print("  Press Ctrl+C or close window to exit")
    print("=" * 50)

    for i in range(num_games):
        state = game.reset()
        done = False
        steps = 0

        while not done:
            # AI selects the best action (no exploration)
            action = agent.get_action_no_explore(state)

            # Execute action
            reward, done, score = game.step(action)
            state = game.get_state()
            steps += 1

        scores.append(score)
        print(f"Game {i+1}/{num_games}: Score = {score}, Steps = {steps}")

    # Print statistics
    print("\n" + "-" * 50)
    print(f"  Results over {num_games} games:")
    print(f"  Average Score: {np.mean(scores):.1f}")
    print(f"  Best Score:    {max(scores)}")
    print(f"  Worst Score:   {min(scores)}")
    print("-" * 50)

    pygame.quit()


def play_human():
    """Let a human play the Snake game using keyboard controls."""
    print("\n" + "=" * 50)
    print("  Snake Game - Human Mode")
    print("  Controls: Arrow Keys to move")
    print("  Press Ctrl+C or close window to exit")
    print("=" * 50)

    game = SnakeGameHuman(speed=5)
    game.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play Snake with AI or Human control")
    parser.add_argument(
        "--human", action="store_true", help="Play as human instead of AI"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to trained model file",
    )
    parser.add_argument(
        "--games", type=int, default=5, help="Number of games for AI to play"
    )
    parser.add_argument("--speed", type=int, default=15, help="Game speed (FPS)")
    args = parser.parse_args()

    if args.human:
        play_human()
    else:
        play_ai(model_path=args.model, num_games=args.games, speed=args.speed)
