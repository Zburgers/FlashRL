"""Run a declared matrix of agents and seeds, then test each on the same held-out games."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flashrl.artifacts import RunManifest, atomic_write_json, sha256_file
from flashrl.envs.chrome import ChromeDino
from flashrl.evaluation import BASELINES, EVALUATION_SEED, play, write_games
from flashrl.training import AGENTS, SELECTION_SEED, TrainConfig, git, load_agent, train


class ExperimentConfigurationError(ValueError):
    """Raised when an experiment matrix is ambiguous or invalid."""


@dataclass(frozen=True)
class Job:
    """One learned run, or one baseline when ``config`` is None."""

    run_id: str
    run_dir: Path
    seeds: range
    config: TrainConfig | None = None
    baseline: str = ""


def load_experiment(path: str | Path) -> list[Job]:
    try:
        return expand(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as error:
        raise ExperimentConfigurationError(f"Cannot load experiment: {error}") from error


def expand(spec: dict[str, Any]) -> list[Job]:
    """Turn variants x seeds, plus baselines, into jobs in declaration order."""

    missing = {"name", "seeds", "variants"} - set(spec)
    unknown = set(spec) - {
        "name", "seeds", "variants", "baselines", "output_dir", "evaluation_games",
        "evaluation_seed", "selection_every", "selection_games",
    }  # fmt: skip
    if missing or unknown:
        raise ExperimentConfigurationError(f"Missing {sorted(missing)}, unknown {sorted(unknown)}")
    if len(set(spec["seeds"])) != len(spec["seeds"]):
        raise ExperimentConfigurationError("Duplicate training seed")
    names = [variant["name"] for variant in spec["variants"]]
    if len(set(names)) != len(names):
        raise ExperimentConfigurationError("Duplicate variant")
    root = Path(spec.get("output_dir", "runs")) / spec["name"]
    # Tuning studies must set their own evaluation_seed, so the final games stay unseen.
    first = spec.get("evaluation_seed", EVALUATION_SEED)
    evaluation = range(first, first + spec.get("evaluation_games", 100))
    selection_games = spec.get("selection_games", 20)
    if SELECTION_SEED + selection_games > first:
        raise ExperimentConfigurationError("Selection games overlap the evaluation games")

    jobs = []
    for variant in spec["variants"]:
        algorithm = variant.get("algorithm")
        if algorithm not in AGENTS:
            raise ExperimentConfigurationError(f"Unknown algorithm: {algorithm}")
        options = variant.get("agent", {})
        extra = set(options) - {field.name for field in fields(AGENTS[algorithm][1])}
        if extra:
            raise ExperimentConfigurationError(f"Unknown {algorithm} option: {sorted(extra)}")
        for seed in spec["seeds"]:
            run_id = f"{variant['name']}-seed{seed}"
            config = TrainConfig(
                algorithm=algorithm,
                seed=seed,
                run_id=run_id,
                output_dir=str(root),
                selection_every=spec.get("selection_every", 100_000),
                selection_games=selection_games,
                agent=options,
            )
            jobs.append(Job(run_id, root / run_id, evaluation, config))
    for baseline in spec.get("baselines", []):
        if baseline not in BASELINES:
            raise ExperimentConfigurationError(f"Unknown baseline: {baseline}")
        run_id = f"{baseline}-baseline"
        jobs.append(Job(run_id, root / run_id, evaluation, baseline=baseline))
    return jobs


def is_complete(run_dir: Path) -> bool:
    manifest = run_dir / "manifest.json"
    return (run_dir / "eval_results.jsonl").is_file() and (
        json.loads(manifest.read_text(encoding="utf-8")).get("status") == "completed"
    )


def evaluate_run(run_dir: Path, seeds: range) -> None:
    """Play the held-out games with a finished run's selected checkpoint."""

    agent, checkpoint = load_agent(run_dir / "best.pt")
    identity = {
        "training_run_id": checkpoint["run_id"],
        "experiment_id": checkpoint["experiment_id"],
        "algorithm_id": checkpoint["algorithm_id"],
        "training_seed": checkpoint["training_seed"],
        "checkpoint_sha256": sha256_file(run_dir / "best.pt"),
    }
    with ChromeDino(2) as chrome:
        rows = play(chrome, agent.policy(), seeds, identity)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    for path in write_games(rows, run_dir):
        manifest["artifacts"][path.name] = {"path": path.name, "sha256": sha256_file(path)}
    atomic_write_json(run_dir / "manifest.json", manifest)


def evaluate_baseline(job: Job) -> None:
    started = datetime.now(timezone.utc).isoformat()
    identity = {
        "training_run_id": job.run_id,
        "experiment_id": job.run_id,
        "algorithm_id": job.baseline,
        "training_seed": 0,
        "checkpoint_sha256": "",
    }
    with ChromeDino(2) as chrome:
        rows = play(chrome, {"kind": job.baseline}, job.seeds, identity)
        browser_version = chrome.browser_version
    manifest = RunManifest(
        run_id=job.run_id,
        experiment_id=job.run_id,
        algorithm_id=job.baseline,
        hyperparameter_hash="",
        training_seed=0,
        training_git_commit=git("rev-parse", "HEAD"),
        git_dirty=bool(git("status", "--porcelain")),
        started_at=started,
        browser_version=browser_version,
        status="completed",
        completed_at=datetime.now(timezone.utc).isoformat(),
        artifacts={
            path.name: {"path": path.name, "sha256": sha256_file(path)}
            for path in write_games(rows, job.run_dir)
        },
    )
    atomic_write_json(job.run_dir / "manifest.json", manifest.to_dict())


def run_job(job: Job, resume: bool = False) -> str:
    """Run one job. A run that was cut off starts again from the beginning."""

    if resume and is_complete(job.run_dir):
        return f"{job.run_id}: already complete"
    if job.config is None:
        evaluate_baseline(job)
    else:
        train(job.config)
        evaluate_run(job.run_dir, job.seeds)
    return f"{job.run_id}: done"


def run_experiment(jobs: list[Job], *, resume: bool = False, workers: int = 1) -> None:
    if workers == 1:
        for job in jobs:
            print(run_job(job, resume), flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for message in pool.map(run_job, jobs, [resume] * len(jobs)):
            print(message, flush=True)
