#!/usr/bin/env python3
"""Train Stable-Baselines3's PPO on the same game, as an independent check on ours.

Needs ``pip install stable-baselines3``. It steps the game one decision at a time, so it is much
slower than ``flashrl train ppo``.
"""

from __future__ import annotations

import argparse
import json

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from flashrl.agents.policy import page_policy
from flashrl.agents.ppo import PPOConfig
from flashrl.envs.chrome import ChromeDino, ChromeDinoEnv
from flashrl.evaluation import play, summarize

TUNING_SEED = 100_000


class TrainingStart(gym.Wrapper):
    """The same random starting speeds and jump cost as our own training."""

    def __init__(self, env, ours):
        super().__init__(env)
        self.ours = ours

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.np_random = gym.utils.seeding.np_random(seed)[0]
        start = {"skipIntro": True}
        if self.np_random.random() < self.ours.random_speed_probability:
            start["speed"] = float(self.np_random.uniform(6, 13))
        game = int(self.np_random.integers(1_000_000_000, 2_000_000_000))
        self.grounded = True
        return self.env.reset(seed=game, options=start)

    def step(self, action):
        jumped = self.grounded and action == 1
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.grounded = obs[2] == 0
        return obs, reward - self.ours.jump_cost * jumped, terminated, truncated, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--options", default="{}", help="PPO settings as JSON")
    args = parser.parse_args()
    ours = PPOConfig(**json.loads(args.options))

    torch.set_num_threads(1)
    env = SubprocVecEnv([lambda: TrainingStart(ChromeDinoEnv(), ours)] * args.envs)
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=8192 // args.envs,
        batch_size=ours.batch_size,
        n_epochs=ours.epochs,
        learning_rate=lambda left: ours.learning_rate * left,
        gamma=ours.gamma,
        gae_lambda=ours.gae_lambda,
        ent_coef=ours.entropy_bonus,
        vf_coef=ours.value_weight,
        policy_kwargs={"net_arch": [ours.hidden, ours.hidden]},
        seed=args.seed,
        device="cpu",
    )
    jump, duck = ours.initial_jump_probability, ours.initial_duck_probability
    with torch.no_grad():
        model.policy.action_net.bias.copy_(torch.tensor([1 - jump - duck, jump, duck]).log())
    model.learn(args.decisions)
    env.close()

    layers = [*model.policy.mlp_extractor.policy_net, model.policy.action_net]
    with ChromeDino(2) as chrome:
        seeds = range(TUNING_SEED, TUNING_SEED + args.games)
        rows = play(chrome, page_policy(layers, "greedy"), seeds, {"policy": "sb3-ppo"})
    print(json.dumps({"decisions": model.num_timesteps} | summarize(rows), indent=2))


if __name__ == "__main__":
    main()
