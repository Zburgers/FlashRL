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
    # Above 0, the target network is a running average of the learning one instead of a copy made
    # every target_update_decisions, and the steadier average is what plays and is saved.
    averaging: float = 0.0
    # The learning rate falls in a straight line to this share of its first value.
    final_learning_rate: float = 1.0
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
        self.online = self.build_network()
        self.target = self.build_network()
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)

    def build_network(self) -> nn.Module:
        return StateDQN(OBS_SIZE, len(ACTION_NAMES), dueling=self.config.dueling)

    @property
    def player(self) -> nn.Module:
        return self.target if self.config.averaging else self.online

    @property
    def algorithm_id(self) -> str:
        cfg = self.config
        return algorithm_id(cfg.double_dqn, cfg.dueling, cfg.prioritized_replay, cfg.n_step)

    def policy(self, mode: str = "greedy", epsilon: float = 0.0) -> dict[str, Any]:
        network = self.player
        head = network.head
        # The state value shifts every action equally, so choosing needs only the advantages.
        if isinstance(head, DuelingHead):
            head = head.advantage
        last = list(head) if isinstance(head, nn.Sequential) else [head]
        return page_policy(
            [*network.body, *last], mode, epsilon, self.config.explore_run_probability
        )

    def state_dict(self) -> dict[str, Any]:
        return self.player.state_dict()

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
        replay = self.make_replay(len(chrome), seed)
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
            self.store(replay, rollouts)
            collected = cfg.steps_per_page * len(rollouts)
            decisions += collected
            done = min(1.0, decisions / cfg.total_decisions)
            for group in self.optimizer.param_groups:
                group["lr"] = cfg.learning_rate * (1 - done * (1 - cfg.final_learning_rate))
            losses = []
            if len(replay) >= max(cfg.warmup_decisions, cfg.batch_size):
                losses = [self._learn(replay) for _ in range(collected // cfg.train_every)]
            if not cfg.averaging and decisions >= next_target_update:
                self.target.load_state_dict(self.online.state_dict())
                next_target_update += cfg.target_update_decisions
            yield decisions, rollouts, float(np.mean(losses)) if losses else float("nan")

    def make_replay(self, pages: int, seed: int) -> Any:
        cfg = self.config
        self.waiting = [NStepBuffer(cfg.n_step, cfg.gamma) for _ in range(pages)]
        kind = PrioritizedReplayBuffer if cfg.prioritized_replay else ReplayBuffer
        return kind(cfg.replay_size, seed=seed)

    def store(self, replay: Any, rollouts: list[Rollout]) -> None:
        for buffer, rollout in zip(self.waiting, rollouts, strict=True):
            self._remember(replay, buffer, rollout)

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
        weights = torch.from_numpy(np.asarray(weights))
        loss, error = self._update(obs, action, reward, next_obs, discount, terminated, weights)
        replay.update_priorities(indices, error.numpy())
        return loss

    def _update(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_obs: torch.Tensor,
        discount: torch.Tensor,
        terminated: torch.Tensor,
        weights: torch.Tensor,
    ) -> tuple[float, torch.Tensor]:
        """One gradient step. Returns the loss and every sample's absolute error."""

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
        loss = (error * weights).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        if self.config.averaging:
            with torch.no_grad():
                for slow, fast in zip(self.target.parameters(), self.online.parameters()):
                    slow.lerp_(fast, self.config.averaging)
        return loss.item(), (target - q).detach().abs()
