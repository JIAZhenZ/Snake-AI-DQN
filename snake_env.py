"""
Snake Game Environment with Pygame UI
======================================
This module implements the Snake game environment for reinforcement learning.
The snake moves on a grid, eats food to grow, and must avoid hitting walls or itself.

State Space (11 dimensions):
  - Danger straight, danger right, danger left (3)
  - Current direction: left, right, up, down (4)
  - Food relative position: left, right, up, down (4)

Action Space (3 actions):
  - 0: Go straight
  - 1: Turn right
  - 2: Turn left

Rewards:
  - +10 for eating food
  - -10 for dying (hitting wall or self)
  - +1 for moving closer to food (encourages efficiency)
  - -1 for moving away from food
"""

import pygame
import random
import numpy as np
from enum import Enum
from collections import namedtuple

# Initialize pygame
pygame.init()

# Define font for UI display
FONT = pygame.font.SysFont("arial", 25)
SMALL_FONT = pygame.font.SysFont("arial", 18)

# Color definitions
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (200, 0, 0)
RED_LIGHT = (255, 100, 100)
GREEN = (0, 180, 0)
GREEN_DARK = (0, 140, 0)
BLUE = (0, 0, 255)
GRAY = (40, 40, 40)
GRID_COLOR = (30, 30, 30)
BG_COLOR = (15, 15, 15)

BLOCK_SIZE = 20

Point = namedtuple("Point", "x, y")


class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


class SnakeGameEnv:
    """
    Snake Game Environment for RL training and playing.

    The game runs on a grid of configurable size. The snake starts in the center
    and must eat food to score points while avoiding walls and its own body.

    Parameters:
        width (int): Width of the game area in pixels (default 640)
        height (int): Height of the game area in pixels (default 480)
        speed (int): Game speed in FPS (default 40)
        render (bool): Whether to render the Pygame UI (default True)
    """

    def __init__(self, width=640, height=480, speed=40, render=True):
        self.width = width
        self.height = height
        self.speed = speed
        self.render_ui = render

        if self.render_ui:
            self.display = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("Snake AI - Q-Learning")
            self.clock = pygame.time.Clock()

        self.reset()

    def reset(self):
        """Reset the game to initial state. Returns the initial state vector."""
        # Initial direction is right
        self.direction = Direction.RIGHT

        # Place snake in the center of the grid
        center_x = (self.width // 2) // BLOCK_SIZE * BLOCK_SIZE
        center_y = (self.height // 2) // BLOCK_SIZE * BLOCK_SIZE
        self.head = Point(center_x, center_y)
        self.snake = [
            self.head,
            Point(self.head.x - BLOCK_SIZE, self.head.y),
            Point(self.head.x - 2 * BLOCK_SIZE, self.head.y),
        ]

        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0
        self.total_reward = 0

        return self.get_state()

    def _place_food(self):
        """Place food at a random position not occupied by the snake."""
        while True:
            x = random.randint(0, (self.width - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
            y = (
                random.randint(0, (self.height - BLOCK_SIZE) // BLOCK_SIZE)
                * BLOCK_SIZE
            )
            self.food = Point(x, y)
            if self.food not in self.snake:
                break

    def get_state(self):
        """
        Get the current state representation as an 11-dimensional numpy array.

        The state captures:
        1. Danger detection: whether moving straight, right, or left would
           result in a collision (3 values)
        2. Current direction: one-hot encoding of the snake's direction (4 values)
        3. Food location: relative position of food to the snake's head (4 values)

        Returns:
            numpy.ndarray: 11-dimensional state vector
        """
        head = self.head
        dir_r = self.direction == Direction.RIGHT
        dir_l = self.direction == Direction.LEFT
        dir_u = self.direction == Direction.UP
        dir_d = self.direction == Direction.DOWN

        # Points around the head in each relative direction
        point_straight = self._get_point_in_direction(head, self.direction)
        point_right = self._get_point_in_direction(
            head, self._clockwise(self.direction)
        )
        point_left = self._get_point_in_direction(
            head, self._counter_clockwise(self.direction)
        )

        state = [
            # Danger straight
            self._is_collision(point_straight),
            # Danger right
            self._is_collision(point_right),
            # Danger left
            self._is_collision(point_left),
            # Current direction (one-hot)
            dir_l,
            dir_r,
            dir_u,
            dir_d,
            # Food location relative to head
            self.food.x < head.x,  # Food is to the left
            self.food.x > head.x,  # Food is to the right
            self.food.y < head.y,  # Food is above (y decreases upward)
            self.food.y > head.y,  # Food is below
        ]

        return np.array(state, dtype=np.float32)

    def _get_point_in_direction(self, point, direction):
        """Get the adjacent point in the given direction."""
        if direction == Direction.RIGHT:
            return Point(point.x + BLOCK_SIZE, point.y)
        elif direction == Direction.LEFT:
            return Point(point.x - BLOCK_SIZE, point.y)
        elif direction == Direction.UP:
            return Point(point.x, point.y - BLOCK_SIZE)
        elif direction == Direction.DOWN:
            return Point(point.x, point.y + BLOCK_SIZE)

    def _clockwise(self, direction):
        """Get the clockwise direction."""
        cycle = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = cycle.index(direction)
        return cycle[(idx + 1) % 4]

    def _counter_clockwise(self, direction):
        """Get the counter-clockwise direction."""
        cycle = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = cycle.index(direction)
        return cycle[(idx - 1) % 4]

    def _is_collision(self, point=None):
        """Check if a point collides with walls or the snake body."""
        if point is None:
            point = self.head
        # Hit boundary
        if (
            point.x >= self.width
            or point.x < 0
            or point.y >= self.height
            or point.y < 0
        ):
            return True
        # Hit itself
        if point in self.snake[1:]:
            return True
        return False

    def step(self, action):
        """
        Execute one step of the game given an action.

        Action encoding:
          - [1, 0, 0] or 0: Go straight
          - [0, 1, 0] or 1: Turn right
          - [0, 0, 1] or 2: Turn left

        Returns:
            tuple: (reward, done, score)
                - reward (float): Reward received for this step
                - done (bool): Whether the game is over
                - score (int): Current score
        """
        self.frame_iteration += 1

        # Handle pygame events (allow window close)
        if self.render_ui:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.render_ui = False
                    pygame.quit()
                    return 0, True, self.score  # Graceful exit, don't kill process

        # Calculate distance to food before moving
        old_distance = abs(self.head.x - self.food.x) + abs(
            self.head.y - self.food.y
        )

        # Update direction based on action
        if isinstance(action, (list, np.ndarray)):
            action = np.argmax(action)

        if action == 1:  # Turn right
            self.direction = self._clockwise(self.direction)
        elif action == 2:  # Turn left
            self.direction = self._counter_clockwise(self.direction)
        # action == 0: go straight, no direction change

        # Move the snake
        self._move()
        self.snake.insert(0, self.head)

        # Check game over conditions
        reward = 0
        done = False

        # Die if hit wall/self or taking too long without eating
        if self._is_collision() or self.frame_iteration > 100 * len(self.snake):
            done = True
            reward = -10
            self.total_reward += reward
            if self.render_ui:
                self._update_ui()
            return reward, done, self.score

        # Check if food was eaten
        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food()
        else:
            self.snake.pop()
            # Small reward for getting closer to food
            new_distance = abs(self.head.x - self.food.x) + abs(
                self.head.y - self.food.y
            )
            if new_distance < old_distance:
                reward = 1
            else:
                reward = -1

        self.total_reward += reward

        # Render the UI
        if self.render_ui:
            self._update_ui()
            self.clock.tick(self.speed)

        return reward, done, self.score

    def _move(self):
        """Move the snake head in the current direction."""
        x = self.head.x
        y = self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE
        self.head = Point(x, y)

    def _update_ui(self):
        """Render the game state using Pygame."""
        self.display.fill(BG_COLOR)

        # Draw grid lines
        for x in range(0, self.width, BLOCK_SIZE):
            pygame.draw.line(self.display, GRID_COLOR, (x, 0), (x, self.height))
        for y in range(0, self.height, BLOCK_SIZE):
            pygame.draw.line(self.display, GRID_COLOR, (0, y), (self.width, y))

        # Draw snake body
        for i, pt in enumerate(self.snake):
            if i == 0:
                # Head - brighter green
                pygame.draw.rect(
                    self.display,
                    GREEN,
                    pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE),
                )
                pygame.draw.rect(
                    self.display,
                    GREEN_DARK,
                    pygame.Rect(pt.x + 2, pt.y + 2, BLOCK_SIZE - 4, BLOCK_SIZE - 4),
                )
            else:
                # Body - slightly darker
                pygame.draw.rect(
                    self.display,
                    (0, 160, 0),
                    pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE),
                )
                pygame.draw.rect(
                    self.display,
                    (0, 120, 0),
                    pygame.Rect(pt.x + 2, pt.y + 2, BLOCK_SIZE - 4, BLOCK_SIZE - 4),
                )

        # Draw food
        pygame.draw.rect(
            self.display,
            RED,
            pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE),
        )
        pygame.draw.rect(
            self.display,
            RED_LIGHT,
            pygame.Rect(
                self.food.x + 2, self.food.y + 2, BLOCK_SIZE - 4, BLOCK_SIZE - 4
            ),
        )

        # Draw score and info
        score_text = FONT.render(f"Score: {self.score}", True, WHITE)
        self.display.blit(score_text, (5, 5))

        pygame.display.flip()


class SnakeGameHuman:
    """
    Human-playable version of the Snake game for testing and comparison.
    """

    def __init__(self, width=640, height=480, speed=5):
        self.width = width
        self.height = height
        self.speed = speed
        self.display = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Snake Game - Human Player")
        self.clock = pygame.time.Clock()
        self.reset()

    def reset(self):
        self.direction = Direction.RIGHT
        center_x = (self.width // 2) // BLOCK_SIZE * BLOCK_SIZE
        center_y = (self.height // 2) // BLOCK_SIZE * BLOCK_SIZE
        self.head = Point(center_x, center_y)
        self.snake = [
            self.head,
            Point(self.head.x - BLOCK_SIZE, self.head.y),
            Point(self.head.x - 2 * BLOCK_SIZE, self.head.y),
        ]
        self.score = 0
        self.food = None
        self._place_food()

    def _place_food(self):
        while True:
            x = random.randint(0, (self.width - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
            y = (
                random.randint(0, (self.height - BLOCK_SIZE) // BLOCK_SIZE)
                * BLOCK_SIZE
            )
            self.food = Point(x, y)
            if self.food not in self.snake:
                break

    def play_step(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True, self.score
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT and self.direction != Direction.RIGHT:
                    self.direction = Direction.LEFT
                elif event.key == pygame.K_RIGHT and self.direction != Direction.LEFT:
                    self.direction = Direction.RIGHT
                elif event.key == pygame.K_UP and self.direction != Direction.DOWN:
                    self.direction = Direction.UP
                elif event.key == pygame.K_DOWN and self.direction != Direction.UP:
                    self.direction = Direction.DOWN

        x, y = self.head.x, self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE
        self.head = Point(x, y)
        self.snake.insert(0, self.head)

        if (
            self.head.x >= self.width
            or self.head.x < 0
            or self.head.y >= self.height
            or self.head.y < 0
            or self.head in self.snake[1:]
        ):
            return True, self.score

        if self.head == self.food:
            self.score += 1
            self._place_food()
        else:
            self.snake.pop()

        # Render
        self.display.fill(BG_COLOR)
        for x_pos in range(0, self.width, BLOCK_SIZE):
            pygame.draw.line(
                self.display, GRID_COLOR, (x_pos, 0), (x_pos, self.height)
            )
        for y_pos in range(0, self.height, BLOCK_SIZE):
            pygame.draw.line(
                self.display, GRID_COLOR, (0, y_pos), (self.width, y_pos)
            )

        for i, pt in enumerate(self.snake):
            color = GREEN if i == 0 else (0, 160, 0)
            inner = GREEN_DARK if i == 0 else (0, 120, 0)
            pygame.draw.rect(
                self.display, color, pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE)
            )
            pygame.draw.rect(
                self.display,
                inner,
                pygame.Rect(pt.x + 2, pt.y + 2, BLOCK_SIZE - 4, BLOCK_SIZE - 4),
            )

        pygame.draw.rect(
            self.display,
            RED,
            pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE),
        )
        score_text = FONT.render(f"Score: {self.score}", True, WHITE)
        self.display.blit(score_text, (5, 5))
        pygame.display.flip()
        self.clock.tick(self.speed)

        return False, self.score

    def run(self):
        """Main game loop for human play."""
        while True:
            done, score = self.play_step()
            if done:
                print(f"Game Over! Score: {score}")
                break
        pygame.quit()
