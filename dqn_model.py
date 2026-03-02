"""
Deep Q-Network (DQN) Model
===========================
This module implements the neural network used for Q-value approximation
in the Deep Q-Learning algorithm.

Architecture:
  - Input Layer: 11 neurons (state dimension)
  - Hidden Layer 1: 256 neurons with ReLU activation
  - Hidden Layer 2: 128 neurons with ReLU activation
  - Output Layer: 3 neurons (action dimension)

The network learns to predict Q-values for each possible action
given the current state of the game.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os


class DQN(nn.Module):
    """
    Deep Q-Network for approximating Q-values.

    The network takes the game state as input and outputs Q-values
    for each possible action (straight, turn right, turn left).

    Parameters:
        input_size (int): Dimension of the state vector (default 11)
        hidden_size (int): Number of neurons in hidden layers (default 256)
        output_size (int): Number of possible actions (default 3)
    """

    def __init__(self, input_size=11, hidden_size=256, output_size=3):
        super(DQN, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2),  # 128 neurons
            nn.ReLU(),
            nn.Linear(hidden_size // 2, output_size),
        )

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x (torch.Tensor): State tensor of shape (batch_size, input_size)

        Returns:
            torch.Tensor: Q-values for each action, shape (batch_size, output_size)
        """
        return self.network(x)

    def save(self, file_name="model.pth", model_dir="model"):
        """Save the model weights to a file."""
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        file_path = os.path.join(model_dir, file_name)
        torch.save(self.state_dict(), file_path)
        print(f"Model saved to {file_path}")

    def load(self, file_name="model.pth", model_dir="model"):
        """Load model weights from a file."""
        file_path = os.path.join(model_dir, file_name)
        if os.path.exists(file_path):
            self.load_state_dict(torch.load(file_path, weights_only=True))
            self.eval()
            print(f"Model loaded from {file_path}")
        else:
            print(f"No model found at {file_path}")


class QTrainer:
    """
    Trainer class for the DQN model using experience replay.

    Implements the Q-learning update rule:
        Q_new = reward + gamma * max(Q(next_state)) if not done
        Q_new = reward                               if done

    Parameters:
        model (DQN): The neural network model
        lr (float): Learning rate for the optimizer (default 0.001)
        gamma (float): Discount factor for future rewards (default 0.9)
    """

    def __init__(self, model, lr=0.001, gamma=0.9):
        self.model = model
        self.lr = lr
        self.gamma = gamma
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()

    def train_step(self, state, action, reward, next_state, done):
        """
        Perform one training step using a batch of experiences.

        Supports both single experiences and batches:
          - Single: each parameter is a 1D tensor/value
          - Batch: each parameter is a 2D tensor/array

        Args:
            state: Current state(s)
            action: Action(s) taken
            reward: Reward(s) received
            next_state: Next state(s)
            done: Whether episode(s) ended
        """
        state = torch.tensor(np.array(state), dtype=torch.float)
        next_state = torch.tensor(np.array(next_state), dtype=torch.float)
        action = torch.tensor(np.array(action), dtype=torch.long)
        reward = torch.tensor(np.array(reward), dtype=torch.float)

        # Handle single experience (add batch dimension)
        if len(state.shape) == 1:
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            done = (done,)

        # Predict Q-values for current states
        pred = self.model(state)

        # Compute target Q-values using the Bellman equation
        target = pred.clone()
        for idx in range(len(done)):
            Q_new = reward[idx]
            if not done[idx]:
                # Q_new = reward + gamma * max(Q(next_state))
                Q_new = reward[idx] + self.gamma * torch.max(
                    self.model(next_state[idx])
                )
            target[idx][action[idx].item()] = Q_new

        # Backpropagation
        self.optimizer.zero_grad()
        loss = self.criterion(pred, target)
        loss.backward()
        self.optimizer.step()

        return loss.item()
