"""
DQN Agent for Snake Game
=========================
This module implements the DQN agent that learns to play the Snake game
using Deep Q-Learning with experience replay and epsilon-greedy exploration.

Key Components:
  - Experience Replay: Stores past experiences in a memory buffer and
    randomly samples batches for training, breaking temporal correlations.
  - Epsilon-Greedy Strategy: Balances exploration (random actions) and
    exploitation (best known actions) with a decaying epsilon value.
  - Short-term and Long-term Training: The agent trains after each step
    (short-term) and at the end of each episode (long-term with replay).
"""

import torch
import random
import numpy as np
from collections import deque
from dqn_model import DQN, QTrainer

# Hyperparameters
MAX_MEMORY = 100_000  # Maximum size of the replay buffer
BATCH_SIZE = 1000  # Number of experiences per training batch
LEARNING_RATE = 0.001  # Optimizer learning rate


class DQNAgent:
    """
    Deep Q-Learning Agent for the Snake game.

    The agent maintains a replay memory buffer and uses a DQN model
    to learn the optimal policy through interaction with the environment.

    Attributes:
        n_games (int): Number of games played
        epsilon (float): Current exploration rate (decays over time)
        gamma (float): Discount factor for future rewards
        memory (deque): Experience replay buffer
        model (DQN): The neural network model
        trainer (QTrainer): The training module
    """

    def __init__(self, gamma=0.9):
        self.n_games = 0
        self.epsilon = 0  # Will be computed dynamically
        self.gamma = gamma
        self.memory = deque(maxlen=MAX_MEMORY)
        self.model = DQN(input_size=11, hidden_size=256, output_size=3)
        self.trainer = QTrainer(self.model, lr=LEARNING_RATE, gamma=self.gamma)

    def remember(self, state, action, reward, next_state, done):
        """
        Store an experience tuple in the replay memory.

        Args:
            state: Current state vector
            action: Action taken (index)
            reward: Reward received
            next_state: Resulting state vector
            done: Whether the episode ended
        """
        self.memory.append((state, action, reward, next_state, done))

    def train_short_memory(self, state, action, reward, next_state, done):
        """
        Train the model on a single experience (online learning).
        Called after every game step for immediate learning.
        """
        self.trainer.train_step(state, action, reward, next_state, done)

    def train_long_memory(self):
        """
        Train the model using experience replay.

        Randomly samples a batch of experiences from memory and performs
        a training step. This helps break temporal correlations and
        stabilize training.

        Called at the end of each game episode.
        """
        if len(self.memory) > BATCH_SIZE:
            mini_batch = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_batch = list(self.memory)

        states, actions, rewards, next_states, dones = zip(*mini_batch)
        return self.trainer.train_step(states, actions, rewards, next_states, dones)

    def get_action(self, state):
        """
        Select an action using the epsilon-greedy strategy.

        Exploration rate (epsilon) decreases as more games are played:
            epsilon = max(80 - n_games, 0)

        With probability epsilon/200: random action (exploration)
        Otherwise: action with highest Q-value (exploitation)

        Args:
            state: Current state vector

        Returns:
            int: Action index (0=straight, 1=right, 2=left)
        """
        # Epsilon decays as training progresses
        self.epsilon = max(80 - self.n_games, 0)

        # Exploration: take a random action
        if random.randint(0, 200) < self.epsilon:
            return random.randint(0, 2)
        else:
            # Exploitation: choose the best action based on Q-values
            state_tensor = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state_tensor)
            return torch.argmax(prediction).item()

    def get_action_no_explore(self, state):
        """
        Select the best action without exploration (for evaluation/demo).

        Args:
            state: Current state vector

        Returns:
            int: Action index (0=straight, 1=right, 2=left)
        """
        state_tensor = torch.tensor(state, dtype=torch.float)
        prediction = self.model(state_tensor)
        return torch.argmax(prediction).item()
