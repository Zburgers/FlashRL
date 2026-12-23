"""Play held-out games and record one traceable row per game."""

from __future__ import annotations

import csv
import json
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from flashrl.envs.chrome import FRAME_SKIP, FRAMES_PER_SECOND, TEN_MINUTES, ChromeDino
from flashrl.schemas import ENVIRONMENT_VERSION

EVALUATION_SEED = 200_000
BASELINES = ("noop", "random", "rule")


def play(
    chrome: ChromeDino,
    policy: dict[str, Any],
    seeds: Sequence[int],
    identity: dict[str, Any],
    max_frames: int = TEN_MINUTES,
) -> list[dict[str, Any]]:
    return [
        identity
        | {
            "environment_version": ENVIRONMENT_VERSION,
            "browser_version": chrome.browser_version,
            "episode_seed": game["seed"],
            "score": game["score"],
            "survival_time_s": round(game["frames"] / FRAMES_PER_SECOND, 2),
            "decisions": -(-game["frames"] // FRAME_SKIP),
            "obstacles_cleared": game["cleared"],
            "final_speed": round(game["speed"], 3),
            "survived": not game["crashed"],
            "ending_reason": game["killer"] if game["crashed"] else "time_limit",
        }
        for game in chrome.evaluate(policy, seeds, max_frames=max_frames)
    ]


def write_games(rows: list[dict[str, Any]], directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    table, lines = directory / "eval_results.csv", directory / "eval_results.jsonl"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), "utf-8")
    return [table, lines]


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    scores = [row["score"] for row in rows]
    return {
        "games": len(rows),
        "mean_score": statistics.fmean(scores),
        "median_score": statistics.median(scores),
        "min_score": min(scores),
        "max_score": max(scores),
        "survived_to_time_limit": sum(row["survived"] for row in rows),
    }
