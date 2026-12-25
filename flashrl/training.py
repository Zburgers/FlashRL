"""Train one agent on real Chrome Dino and leave a complete, traceable run behind."""

from __future__ import annotations

import csv
import random
import statistics
import subprocess
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from flashrl.agents.dqn.agent import DQN, DQNConfig
from flashrl.agents.dqn.pixels import PixelAgent, PixelDQNConfig
from flashrl.agents.ppo import PPO, PPOConfig
from flashrl.artifacts import RunManifest, atomic_write_json, sha256_file
from flashrl.checkpoints import load_checkpoint, save_checkpoint
from flashrl.envs.chrome import ChromeDino
from flashrl.identity import hyperparameter_hash

AGENTS = {"ppo": (PPO, PPOConfig), "dqn": (DQN, DQNConfig), "pixels": (PixelAgent, PixelDQNConfig)}
METRICS = ("decisions", "games", "train_score", "selection_score", "loss", "wall_clock_s")
SELECTION_SEED = 50_000


@dataclass
class TrainConfig:
    algorithm: str = "ppo"
    seed: int = 0
    run_id: str = ""
    output_dir: str = "runs"
    selection_every: int = 100_000
    selection_games: int = 20
    agent: dict[str, Any] = field(default_factory=dict)


def git(*arguments: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *arguments], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_agent(algorithm: str, options: dict[str, Any]) -> PPO | DQN:
    agent, config = AGENTS[algorithm]
    return agent(config(**options))


def load_agent(path: str | Path) -> tuple[PPO | DQN, dict[str, Any]]:
    checkpoint = load_checkpoint(path)
    agent = build_agent(checkpoint["algorithm"], checkpoint["agent_config"])
    agent.load_state_dict(checkpoint["model"])
    return agent, checkpoint


def mean_score(games: list[dict[str, Any]]) -> float:
    return statistics.fmean(game["score"] for game in games)


def train(config: TrainConfig) -> dict[str, Any]:
    """Train, keeping ``best.pt`` (chosen on selection games) and ``last.pt``."""

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    # Networks this small are fastest on one thread, and it keeps runs repeatable.
    torch.set_num_threads(1)

    agent = build_agent(config.algorithm, config.agent)
    agent_config = asdict(agent.config)
    started_at = datetime.now(timezone.utc)
    run_id = config.run_id or f"{config.algorithm}-{started_at:%Y%m%dT%H%M%SZ}-seed{config.seed}"
    run_dir = Path(config.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "algorithm": config.algorithm,
        "agent": agent_config,
        "selection_every": config.selection_every,
        "selection_games": config.selection_games,
    }
    digest = hyperparameter_hash(settings)
    selection_seeds = range(SELECTION_SEED, SELECTION_SEED + config.selection_games)
    best_score = float("-inf")
    decisions = games = 0
    recent: deque[float] = deque(maxlen=100)
    started = time.monotonic()

    with ChromeDino(agent.config.pages) as chrome:
        manifest = RunManifest(
            run_id=run_id,
            experiment_id=f"{agent.algorithm_id}-{digest}",
            algorithm_id=agent.algorithm_id,
            hyperparameter_hash=digest,
            training_seed=config.seed,
            training_git_commit=git("rev-parse", "HEAD"),
            git_dirty=bool(git("status", "--porcelain")),
            started_at=started_at.isoformat(),
            browser_version=chrome.browser_version,
            config=settings,
        )
        atomic_write_json(run_dir / "manifest.json", manifest.to_dict())

        def save(name: str, score: float) -> None:
            save_checkpoint(
                run_dir / name,
                {
                    "algorithm": config.algorithm,
                    "agent_config": agent_config,
                    "model": agent.state_dict(),
                    "run_id": run_id,
                    "experiment_id": manifest.experiment_id,
                    "algorithm_id": agent.algorithm_id,
                    "hyperparameter_hash": digest,
                    "training_seed": config.seed,
                    "training_git_commit": manifest.training_git_commit,
                    "train_decisions": decisions,
                    "selection_score": score,
                    "role": Path(name).stem,
                },
            )

        with (run_dir / "train_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            metrics = csv.DictWriter(handle, METRICS, lineterminator="\n")
            metrics.writeheader()
            next_selection = config.selection_every
            for decisions, rollouts, loss in agent.train(chrome, config.seed):
                for rollout in rollouts:
                    finished = rollout.score[rollout.terminated | rollout.truncated]
                    games += len(finished)
                    recent.extend(finished.tolist())
                if decisions < next_selection and decisions < agent.config.total_decisions:
                    continue
                next_selection += config.selection_every
                score = mean_score(chrome.evaluate(agent.policy(), selection_seeds))
                metrics.writerow(
                    {
                        "decisions": decisions,
                        "games": games,
                        "train_score": round(statistics.fmean(recent), 2) if recent else "",
                        "selection_score": round(score, 2),
                        "loss": round(loss, 6),
                        "wall_clock_s": round(time.monotonic() - started, 1),
                    }
                )
                handle.flush()
                if score > best_score:
                    best_score = score
                    save("best.pt", score)
                save("last.pt", score)

    manifest.status = "completed"
    manifest.train_decisions = decisions
    manifest.wall_clock_train_s = time.monotonic() - started
    manifest.completed_at = datetime.now(timezone.utc).isoformat()
    manifest.artifacts = {
        name: {"path": name, "sha256": sha256_file(run_dir / name)}
        for name in ("train_metrics.csv", "best.pt", "last.pt")
    }
    atomic_write_json(run_dir / "manifest.json", manifest.to_dict())
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "best_checkpoint": str(run_dir / "best.pt"),
        "train_decisions": decisions,
        "best_selection_score": best_score,
    }
