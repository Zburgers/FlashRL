import json

import pytest

from flashrl import __version__
from flashrl.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as ending:
        main(["--version"])
    assert ending.value.code == 0
    assert capsys.readouterr().out.strip() == f"flashrl {__version__}"


def test_published_experiment_plan(capsys):
    assert main(["experiment", "experiments/chrome_v3.json", "--dry-run"]) == 0
    runs = capsys.readouterr().out.split()
    assert sum(run.startswith("ppo-") for run in runs) == 5
    assert sum(run.startswith("dqn-") for run in runs) == 5
    assert runs[-3:] == ["noop-baseline", "random-baseline", "rule-baseline"]


def test_evaluate_and_doctor_use_real_chrome(chrome, capsys, tmp_path):
    main(["evaluate", "noop", "--games", "3"])
    assert json.loads(capsys.readouterr().out)["mean_score"] < 60
    main(["doctor", "--artifact-dir", str(tmp_path)])
    assert json.loads(capsys.readouterr().out)["chrome_version"] == chrome.browser_version
