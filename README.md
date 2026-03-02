# Snake AI - Deep Q-Learning

CDS524 Assignment 1 - Reinforcement Learning Game Design

A Snake game where an AI agent learns to play using Deep Q-Learning (DQN).

## Project Structure

| File | Description |
|------|-------------|
| `snake_env.py` | Game environment with Pygame UI |
| `dqn_model.py` | DQN neural network (11→256→128→3) |
| `dqn_agent.py` | Agent with epsilon-greedy exploration + experience replay |
| `train.py` | Training script with real-time visualization |
| `play.py` | Demo: AI plays / Human plays |
| `Snake_AI_DQN.ipynb` | Jupyter Notebook version (Google Colab compatible) |
| `plots/` | Training charts (score, loss, epsilon, AI vs random) |
| `model/` | Trained model weights |

## Quick Start

```bash
pip install -r requirements.txt

# Train the AI (200 episodes)
python train.py

# Watch AI play
python play.py --games 10

# Play yourself
python play.py --human
```

## Q-Learning Design

- **State**: 11-dim vector (danger detection, direction, food position)
- **Actions**: straight, turn right, turn left
- **Rewards**: +10 food, -10 death, +1/-1 proximity
- **Network**: 3-layer DQN with ReLU, trained via experience replay

## Training Results

| Metric | Value |
|--------|-------|
| Episodes | 200 |
| Learning Rate | 0.001 |
| Discount Factor | 0.9 |
| Replay Memory | 100,000 |
| Batch Size | 1,000 |
