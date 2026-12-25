"""DQN that sees only the picture on Chrome's canvas, and trains with late key presses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from flashrl.agents.dqn.agent import DQN, DQNConfig
from flashrl.agents.dqn.networks import PixelDQN
from flashrl.envs.chrome import VIEW_SHAPE, Rollout
from flashrl.schemas import ACTION_NAMES


@dataclass
class PixelDQNConfig(DQNConfig):
    learning_rate: float = 2.5e-4
    batch_size: int = 64
    # Without these two, scores swung wildly from one checkpoint to the next.
    averaging: float = 0.002
    final_learning_rate: float = 0.1
    # The agent sees its newest view and the ones before it, so it can tell how things move.
    views: int = 3
    # Every key press arrives 0 to this many frames late, at random. One frame is 17 ms.
    most_frames_late: int = 2

    def __post_init__(self) -> None:
        if self.prioritized_replay:
            raise ValueError("The pixel agent has no prioritized replay")


class ViewReplay:
    """Stores each view once per page and rebuilds stacks and N-step returns when sampling."""

    def __init__(self, pages: int, capacity: int, views: int, n_step: int, gamma: float, seed: int):
        self.capacity = capacity // pages
        self.stack, self.n_step, self.gamma = views, n_step, gamma
        shape = (pages, self.capacity)
        self.views = np.zeros((*shape, *VIEW_SHAPE), dtype=np.uint8)
        self.action = np.zeros(shape, dtype=np.int64)
        self.reward = np.zeros(shape, dtype=np.float32)
        self.terminated = np.zeros(shape, dtype=bool)
        self.truncated = np.zeros(shape, dtype=bool)
        self.age = np.zeros(shape, dtype=np.int64)  # decisions since the game began
        self.next_age = [0] * pages
        self.written = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return min(self.written, self.capacity) * len(self.next_age)

    def append(self, rollouts: list[Rollout]) -> None:
        steps = len(rollouts[0].action)
        where = np.arange(self.written, self.written + steps) % self.capacity
        for page, rollout in enumerate(rollouts):
            for name in ("views", "action", "reward", "terminated", "truncated"):
                getattr(self, name)[page, where] = getattr(rollout, name)
            age = self.next_age[page]
            for index, ended in zip(where, rollout.terminated | rollout.truncated, strict=True):
                self.age[page, index] = age
                age = 0 if ended else age + 1
            self.next_age[page] = age
        self.written += steps

    def stacks(self, page: np.ndarray, index: np.ndarray) -> np.ndarray:
        """Newest view first. Views from before the game began are empty."""

        out = np.zeros((len(page), self.stack, *VIEW_SHAPE), dtype=np.uint8)
        for back in range(self.stack):
            known = self.age[page, index] >= back
            out[known, back] = self.views[page[known], (index[known] - back) % self.capacity]
        return out

    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        filled = min(self.written, self.capacity)
        page = self.rng.integers(len(self.next_age), size=batch_size)
        offset = self.rng.integers(self.stack - 1, filled - self.n_step, size=batch_size)
        index = (self.written - filled + offset) % self.capacity
        reward = np.zeros(batch_size, dtype=np.float32)
        going = np.ones(batch_size, dtype=bool)
        cut = np.zeros(batch_size, dtype=bool)
        for ahead in range(self.n_step):
            at = (index + ahead) % self.capacity
            reward += going * self.gamma**ahead * self.reward[page, at]
            cut |= going & self.truncated[page, at]
            going &= ~self.terminated[page, at]
        # The view after a time limit is not stored, so those rare samples are left out.
        page, index, reward, going = (values[~cut] for values in (page, index, reward, going))
        return (
            self.stacks(page, index),
            self.action[page, index],
            reward,
            self.stacks(page, (index + self.n_step) % self.capacity),
            ~going,
        )


class PixelAgent(DQN):
    config: PixelDQNConfig

    def build_network(self) -> nn.Module:
        shape = (self.config.views, *VIEW_SHAPE)
        return PixelDQN(shape, len(ACTION_NAMES), dueling=self.config.dueling)

    @property
    def algorithm_id(self) -> str:
        return f"pixel_{super().algorithm_id}"

    def policy(self, mode: str = "greedy", epsilon: float = 0.0) -> dict[str, Any]:
        return super().policy(mode, epsilon) | {"late": [0, self.config.most_frames_late]}

    def make_replay(self, pages: int, seed: int) -> ViewReplay:
        cfg = self.config
        return ViewReplay(pages, cfg.replay_size, cfg.views, cfg.n_step, cfg.gamma, seed)

    def store(self, replay: ViewReplay, rollouts: list[Rollout]) -> None:
        replay.append(rollouts)

    def _learn(self, replay: ViewReplay) -> float:
        obs, action, reward, next_obs, terminated = map(
            torch.from_numpy, replay.sample(self.config.batch_size)
        )
        discount = torch.full_like(reward, self.config.gamma**self.config.n_step)
        weights = torch.ones_like(reward)
        return self._update(obs, action, reward, next_obs, discount, terminated, weights)[0]
