"""DQN and its optional parts: Double, Dueling, prioritized replay and N-step returns."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from flashrl.agents.dqn.networks import DuelingHead, StateDQN
from flashrl.agents.dqn.replay import NStepBuffer, PrioritizedReplayBuffer, ReplayBuffer, Transition
from flashrl.agents.policy import page_policy
from flashrl.envs.chrome import OBS_SIZE, ChromeDino, Rollout
from flashrl.identity import algorithm_id
from flashrl.schemas import ACTION_NAMES


@dataclass
class DQNConfig:
    total_decisions: int = 1_000_000
    pages: int = 2
    steps_per_page: int = 512
    learning_rate: float = 5e-4
    gamma: float = 0.99
    batch_size: int = 128
    replay_size: int = 200_000
    warmup_decisions: int = 5_000
    train_every: int = 8
    target_update_decisions: int = 8_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.02
    epsilon_decay_decisions: int = 100_000
    double_dqn: bool = True
    dueling: bool = True
    prioritized_replay: bool = False
    n_step: int = 3
    # Same training-only start as PPO, so the two are compared fairly.
    random_speed_probability: float = 0.5
    jump_cost: float = 0.02
    # Exploration mostly runs, for the same reason PPO starts that way.
    explore_run_probability: float = 0.9


def td_target(
    rewards: torch.Tensor, discounts: torch.Tensor, next_q: torch.Tensor, terminated: torch.Tensor
) -> torch.Tensor:
    """A crash ends the future; a time limit does not."""

    return rewards + discounts * next_q * (~terminated.bool()).float()


class DQN:
    def __init__(self, config: DQNConfig) -> None:
        self.config = config
        self.online = StateDQN(OBS_SIZE, len(ACTION_NAMES), dueling=config.dueling)
        self.target = StateDQN(OBS_SIZE, len(ACTION_NAMES), dueling=config.dueling)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)

    @property
    def algorithm_id(self) -> str:
        cfg = self.config
        return algorithm_id(cfg.double_dqn, cfg.dueling, cfg.prioritized_replay, cfg.n_step)

    def policy(self, mode: str = "greedy", epsilon: float = 0.0) -> dict[str, Any]:
        head = self.online.head
        # The state value shifts every action equally, so choosing needs only the advantages.
        last = list(head.advantage) if isinstance(head, DuelingHead) else [head]
        return page_policy(
            [*self.online.body, *last], mode, epsilon, self.config.explore_run_probability
        )

    def state_dict(self) -> dict[str, Any]:
        return self.online.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.online.load_state_dict(state)
        self.target.load_state_dict(state)

    def epsilon(self, decisions: int) -> float:
        cfg = self.config
        done = min(1.0, decisions / cfg.epsilon_decay_decisions)
        return cfg.epsilon_start + done * (cfg.epsilon_end - cfg.epsilon_start)

    def train(self, chrome: ChromeDino, seed: int) -> Iterator[tuple[int, list[Rollout], float]]:
        """Yield (decisions so far, newest experience, loss) after every round of updates."""

        cfg = self.config
        kind = PrioritizedReplayBuffer if cfg.prioritized_replay else ReplayBuffer
        replay = kind(cfg.replay_size, seed=seed)
        waiting = [NStepBuffer(cfg.n_step, cfg.gamma) for _ in range(len(chrome))]
        decisions = 0
        next_target_update = cfg.target_update_decisions
        while decisions < cfg.total_decisions:
            rollouts = chrome.rollout(
                self.policy("epsilon", self.epsilon(decisions)),
                cfg.steps_per_page,
                seed=seed,
                reward={"alive": 0.02, "crash": -1.0, "jump": -cfg.jump_cost},
                start={"probability": cfg.random_speed_probability, "skipIntro": True},
            )
            for buffer, rollout in zip(waiting, rollouts, strict=True):
                self._remember(replay, buffer, rollout)
            collected = cfg.steps_per_page * len(rollouts)
            decisions += collected
            losses = []
            if len(replay) >= max(cfg.warmup_decisions, cfg.batch_size):
                losses = [self._learn(replay) for _ in range(collected // cfg.train_every)]
            if decisions >= next_target_update:
                self.target.load_state_dict(self.online.state_dict())
                next_target_update += cfg.target_update_decisions
            yield decisions, rollouts, float(np.mean(losses)) if losses else float("nan")

    def _remember(self, replay: ReplayBuffer, buffer: NStepBuffer, rollout: Rollout) -> None:
        for t in range(len(rollout.action)):
            terminated, truncated = bool(rollout.terminated[t]), bool(rollout.truncated[t])
            ready = buffer.append(
                Transition(
                    rollout.obs[t],
                    int(rollout.action[t]),
                    float(rollout.reward[t]),
                    rollout.next_obs[t],
                    terminated,
                    truncated,
                    self.config.gamma,
                )
            )
            if ready is not None:
                replay.push(ready)
            if terminated or truncated:
                for transition in buffer.flush():
                    replay.push(transition)

    def _learn(self, replay: ReplayBuffer) -> float:
        batch, indices, weights = replay.sample(self.config.batch_size)
        obs = torch.from_numpy(np.stack([t.obs for t in batch]))
        next_obs = torch.from_numpy(np.stack([t.next_obs for t in batch]))
        action = torch.tensor([t.action for t in batch])
        reward = torch.tensor([t.reward for t in batch], dtype=torch.float32)
        discount = torch.tensor([t.discount for t in batch], dtype=torch.float32)
        terminated = torch.tensor([t.terminated for t in batch])
        q = self.online(obs).gather(1, action[:, None]).squeeze(1)
        with torch.no_grad():
            future = self.target(next_obs)
            if self.config.double_dqn:
                best = self.online(next_obs).argmax(1, keepdim=True)
                next_q = future.gather(1, best).squeeze(1)
            else:
                next_q = future.max(1).values
            target = td_target(reward, discount, next_q, terminated)
        error = F.smooth_l1_loss(q, target, reduction="none")
        loss = (error * torch.from_numpy(np.asarray(weights))).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        replay.update_priorities(indices, (target - q).detach().abs().numpy())
        return loss.item()
