import json

import pytest
import torch

from flashrl.artifacts import atomic_write_json, sha256_file
from flashrl.checkpoints import CheckpointCompatibilityError, load_checkpoint, save_checkpoint
from flashrl.experiments import ExperimentConfigurationError, expand, run_job
from flashrl.training import load_agent

SPEC = {
    "name": "tiny",
    "seeds": [1],
    "evaluation_games": 2,
    "selection_every": 200,
    "selection_games": 2,
    "baselines": ["random"],
    "variants": [
        {
            "name": "ppo",
            "algorithm": "ppo",
            "agent": {"total_decisions": 400, "steps_per_page": 100, "batch_size": 50},
        },
        {
            "name": "dqn",
            "algorithm": "dqn",
            "agent": {
                "total_decisions": 400, "steps_per_page": 100, "batch_size": 8,
                "warmup_decisions": 50,
            },
        },
    ],
}  # fmt: skip


def test_experiment_trains_evaluates_and_leaves_traceable_runs(chrome, tmp_path):
    jobs = expand(SPEC | {"output_dir": str(tmp_path)})
    assert [job.run_id for job in jobs] == ["ppo-seed1", "dqn-seed1", "random-baseline"]
    for job in jobs:
        run_job(job)
        manifest = json.loads((job.run_dir / "manifest.json").read_text())
        assert manifest["status"] == "completed"
        assert manifest["browser_version"] == chrome.browser_version
        assert len((job.run_dir / "eval_results.jsonl").read_text().splitlines()) == 2
        for name, artifact in manifest["artifacts"].items():
            assert artifact["sha256"] == sha256_file(job.run_dir / name)
        assert "already complete" in run_job(job, resume=True)
    assert load_agent(jobs[0].run_dir / "best.pt")[1]["train_decisions"] in {200, 400}


def test_training_twice_with_one_seed_gives_the_same_network(chrome, tmp_path):
    models = []
    for name in ("a", "b"):
        job = expand(SPEC | {"output_dir": str(tmp_path / name)})[0]
        run_job(job)
        models.append(load_checkpoint(job.run_dir / "last.pt")["model"]["actor"])
    assert all(torch.equal(models[0][key], models[1][key]) for key in models[0])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"seeds": [1, 1]}, "Duplicate training seed"),
        ({"baselines": ["oracle"]}, "Unknown baseline"),
        ({"typo": 1}, "typo"),
        ({"variants": [{"name": "x", "algorithm": "sarsa"}]}, "Unknown algorithm"),
        ({"variants": [{"name": "x", "algorithm": "ppo", "agent": {"lr": 1}}]}, "lr"),
        ({"selection_games": 150_001}, "overlap"),
    ],
)
def test_bad_experiments_are_rejected_before_any_training(change, message):
    with pytest.raises(ExperimentConfigurationError, match=message):
        expand(SPEC | change)


def test_checkpoints_from_the_old_simulator_are_rejected(tmp_path):
    save_checkpoint(tmp_path / "new.pt", {"model": {}})
    assert load_checkpoint(tmp_path / "new.pt")["model"] == {}
    save_checkpoint(tmp_path / "old.pt", {"environment_version": 2})
    with pytest.raises(CheckpointCompatibilityError, match="environment"):
        load_checkpoint(tmp_path / "old.pt")
    assert not list(tmp_path.glob("*.tmp"))


def test_manifest_write_is_atomic(tmp_path):
    atomic_write_json(tmp_path / "deep" / "manifest.json", {"run_id": "one"})
    assert json.loads((tmp_path / "deep" / "manifest.json").read_text()) == {"run_id": "one"}
    assert len(list((tmp_path / "deep").iterdir())) == 1
