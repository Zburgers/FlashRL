"""Single-file PPO. The page plays, this file learns."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from flashrl.agents.policy import page_policy
from flashrl.envs.chrome import OBS_SIZE, ChromeDino, Rollout
from flashrl.schemas import ACTION_NAMES


@dataclass
class PPOConfig:
    total_decisions: int = 3_000_000
    pages: int = 2
    steps_per_page: int = 4096
    learning_rate: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    epochs: int = 6
    batch_size: int = 512
    clip: float = 0.2
    entropy_bonus: float = 0.01
    value_weight: float = 0.5
    hidden: int = 128
    # Training only: this share of games starts at a random speed, and the empty first three
    # seconds are skipped. Selection and evaluation always use the normal start.
    random_speed_probability: float = 0.5
    jump_cost: float = 0.02
    # Start as a runner that jumps or ducks only now and then. A uniform start jumps nonstop,
    # is almost never on the ground, and so never discovers that waiting pays.
    initial_jump_probability: float = 0.015
    # Ducking in mid-air lands sooner, which back-to-back obstacles require.
    initial_duck_probability: float = 0.1


def network(outputs: int, hidden: int, final_gain: float) -> nn.Sequential:
    layers = nn.Sequential(
        nn.Linear(OBS_SIZE, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, outputs),
    )
    for index, gain in ((0, 2**0.5), (2, 2**0.5), (4, final_gain)):
        nn.init.orthogonal_(layers[index].weight, gain)
        nn.init.zeros_(layers[index].bias)
    return layers


def advantages(
    rollout: Rollout, values: np.ndarray, next_values: np.ndarray, gamma: float, lam: float
) -> np.ndarray:
    """Generalized advantage estimation. A crash ends the future; a time limit does not."""

    result = np.zeros_like(values)
    running = 0.0
    for t in reversed(range(len(values))):
        future = 0.0 if rollout.terminated[t] else next_values[t]
        delta = rollout.reward[t] + gamma * future - values[t]
        ended = rollout.terminated[t] or rollout.truncated[t]
        running = delta + (0.0 if ended else gamma * lam * running)
        result[t] = running
    return result


class PPO:
    algorithm_id = "ppo"

    def __init__(self, config: PPOConfig) -> None:
        self.config = config
        self.actor = network(len(ACTION_NAMES), config.hidden, 0.01)
        jump, duck = config.initial_jump_probability, config.initial_duck_probability
        with torch.no_grad():
            self.actor[-1].bias.copy_(torch.tensor([1 - jump - duck, jump, duck]).log())
        self.critic = network(1, config.hidden, 1.0)
        self.parameters = [*self.actor.parameters(), *self.critic.parameters()]
        self.optimizer = torch.optim.Adam(self.parameters, lr=config.learning_rate, eps=1e-5)

    def policy(self) -> dict[str, Any]:
        return page_policy(self.actor, "greedy")

    def state_dict(self) -> dict[str, Any]:
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])

    def train(self, chrome: ChromeDino, seed: int) -> Iterator[tuple[int, list[Rollout], float]]:
        """Yield (decisions so far, newest experience, loss) after every update."""

        cfg = self.config
        decisions = 0
        while decisions < cfg.total_decisions:
            for group in self.optimizer.param_groups:
                group["lr"] = cfg.learning_rate * (1 - decisions / cfg.total_decisions)
            rollouts = chrome.rollout(
                page_policy(self.actor, "sample"),
                cfg.steps_per_page,
                seed=seed,
                reward={"alive": 0.02, "crash": -1.0, "jump": -cfg.jump_cost},
                start={"probability": cfg.random_speed_probability, "skipIntro": True},
            )
            decisions += cfg.steps_per_page * len(rollouts)
            yield decisions, rollouts, self.learn(rollouts)

    def learn(self, rollouts: list[Rollout]) -> float:
        cfg = self.config
        gains, returns = [], []
        for rollout in rollouts:
            with torch.no_grad():
                values = self.critic(torch.from_numpy(rollout.obs.copy())).squeeze(1).numpy()
                following = self.critic(torch.from_numpy(rollout.next_obs.copy()))
            gain = advantages(
                rollout, values, following.squeeze(1).numpy(), cfg.gamma, cfg.gae_lambda
            )
            gains.append(gain)
            returns.append(gain + values)
        obs = torch.from_numpy(np.concatenate([r.obs for r in rollouts]))
        action = torch.from_numpy(np.concatenate([r.action for r in rollouts]))
        gain = torch.from_numpy(np.concatenate(gains))
        target = torch.from_numpy(np.concatenate(returns))
        with torch.no_grad():
            old = torch.log_softmax(self.actor(obs), 1).gather(1, action[:, None]).squeeze(1)

        losses = []
        for _ in range(cfg.epochs):
            for batch in torch.randperm(len(obs)).split(cfg.batch_size):
                log_probs = torch.log_softmax(self.actor(obs[batch]), 1)
                chosen = log_probs.gather(1, action[batch, None]).squeeze(1)
                ratio = (chosen - old[batch]).exp()
                scaled = gain[batch]
                scaled = (scaled - scaled.mean()) / (scaled.std() + 1e-8)
                clipped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
                policy_loss = -torch.min(ratio * scaled, clipped * scaled).mean()
                value_loss = (self.critic(obs[batch]).squeeze(1) - target[batch]).pow(2).mean()
                entropy = -(log_probs.exp() * log_probs).sum(1).mean()
                loss = policy_loss + cfg.value_weight * value_loss - cfg.entropy_bonus * entropy
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters, 0.5)
                self.optimizer.step()
                losses.append(loss.item())
        return float(np.mean(losses))
