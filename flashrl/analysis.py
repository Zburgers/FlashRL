"""Small, deterministic statistics for FlashRL experiment reports."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from flashrl.artifacts import sha256_file
from flashrl.evaluation import BASELINES


def area_under_curve(points: Sequence[tuple[int, float]]) -> float:
    """Integrate a learning curve over decisions."""

    if len(points) < 2:
        return 0.0
    ordered = sorted(points)
    if len({frame for frame, _ in ordered}) != len(ordered):
        raise ValueError("Learning-curve points must be unique")
    return float(
        sum(
            (right_frame - left_frame) * (left_value + right_value) / 2
            for (left_frame, left_value), (right_frame, right_value) in zip(ordered, ordered[1:])
        )
    )


def bootstrap_ci(
    values: Sequence[float], samples: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """Return a seeded percentile confidence interval for the sample mean."""

    if not values:
        raise ValueError("At least one value is required")
    if samples <= 0:
        raise ValueError("samples must be positive")
    source = np.asarray(values, dtype=np.float64)
    if len(source) == 1:
        return float(source[0]), float(source[0])
    rng = np.random.default_rng(seed)
    means = rng.choice(source, size=(samples, len(source)), replace=True).mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def standardized_effect_size(candidate: Sequence[float], baseline: Sequence[float]) -> float:
    """Compute pooled-standard-deviation Cohen's d."""

    if len(candidate) < 2 or len(baseline) < 2:
        raise ValueError("Each group requires at least two observations")
    candidate_variance = statistics.variance(candidate)
    baseline_variance = statistics.variance(baseline)
    pooled = math.sqrt(
        ((len(candidate) - 1) * candidate_variance + (len(baseline) - 1) * baseline_variance)
        / (len(candidate) + len(baseline) - 2)
    )
    difference = statistics.fmean(candidate) - statistics.fmean(baseline)
    if pooled == 0:
        return math.copysign(float("inf"), difference) if difference else 0.0
    return float(difference / pooled)


def failure_taxonomy(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, float | int]]:
    """Count and normalize terminal failure reasons."""

    reasons = [str(row.get("ending_reason", "unknown")) for row in rows]
    if not reasons:
        return {}
    counts = Counter(reasons)
    return {
        reason: {"count": count, "rate": count / len(reasons)}
        for reason, count in sorted(counts.items())
    }


def select_representative_runs(
    runs: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Select the lower-median and best run by held-out mean score."""

    if not runs:
        raise ValueError("At least one run is required")
    ordered = sorted(runs, key=lambda run: (float(run["mean_score"]), str(run["training_run_id"])))
    return {"median": ordered[(len(ordered) - 1) // 2], "best": ordered[-1]}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _training_curve(path: Path) -> list[tuple[int, float]]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [(0, 0.0)] + [(int(row["decisions"]), float(row["selection_score"])) for row in rows]


def _collect_runs(run_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    for manifest_path in sorted(run_dir.glob("*/manifest.json")):
        child = manifest_path.parent
        eval_path = child / "eval_results.jsonl"
        metrics_path = child / "train_metrics.csv"
        if not eval_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "completed":
            continue
        evaluation = _load_jsonl(eval_path)
        if not evaluation:
            continue
        if metrics_path.is_file():
            curve = _training_curve(metrics_path)
        else:
            curve = [(0, 0.0)]
        scores = [float(row["score"]) for row in evaluation]
        checkpoint_hash = manifest.get("artifacts", {}).get("best.pt", {}).get("sha256", "")
        run = {
            "experiment_id": manifest["experiment_id"],
            "algorithm_id": manifest["algorithm_id"],
            "environment_version": manifest["environment_version"],
            "hyperparameter_hash": manifest["hyperparameter_hash"],
            "training_run_id": manifest["run_id"],
            "training_seed": manifest["training_seed"],
            "train_decisions": manifest.get("train_decisions", curve[-1][0]),
            "wall_clock_train_s": manifest.get("wall_clock_train_s", 0.0),
            "evaluation_episodes": len(scores),
            "mean_score": statistics.fmean(scores),
            "median_score": statistics.median(scores),
            "standard_deviation": statistics.stdev(scores) if len(scores) > 1 else 0.0,
            "best_score": max(scores),
            "survived": sum(row.get("ending_reason") == "time_limit" for row in evaluation),
            "learning_auc": area_under_curve(curve),
            "checkpoint_sha256": checkpoint_hash,
            "manifest_sha256": sha256_file(manifest_path),
            "manifest_path": str(manifest_path),
        }
        runs.append(run)
        details[manifest["run_id"]] = {
            "evaluation": evaluation,
            "curve": curve,
        }
    if not runs:
        raise ValueError(f"No completed evaluated runs found in {run_dir}")
    versions = {run["environment_version"] for run in runs}
    if len(versions) > 1:
        raise ValueError(f"Runs from different environment versions cannot be compared: {versions}")
    return runs, details


def _summarize_runs(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        grouped[str(run["experiment_id"])].append(run)
    summaries: list[dict[str, Any]] = []
    for experiment_id in sorted(grouped):
        group = grouped[experiment_id]
        means = [float(run["mean_score"]) for run in group]
        low, high = bootstrap_ci(means, samples=10_000)
        summaries.append(
            {
                "experiment_id": experiment_id,
                "algorithm_id": group[0]["algorithm_id"],
                "hyperparameter_hash": group[0]["hyperparameter_hash"],
                "training_runs": len(group),
                "evaluation_episodes": sum(int(run["evaluation_episodes"]) for run in group),
                "survived": sum(int(run["survived"]) for run in group),
                "mean_score": statistics.fmean(means),
                "median_run_score": statistics.median(means),
                "run_standard_deviation": (statistics.stdev(means) if len(means) > 1 else 0.0),
                "ci95_low": low,
                "ci95_high": high,
                "mean_learning_auc": statistics.fmean(float(run["learning_auc"]) for run in group),
                "mean_wall_clock_train_s": statistics.fmean(
                    float(run["wall_clock_train_s"]) for run in group
                ),
            }
        )
    return summaries


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _svg_document(title: str, body: str) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="520" '
        'viewBox="0 0 960 520" role="img">'
        f"<title>{title}</title>"
        '<rect width="960" height="520" fill="#101216"/>'
        "<style>text{font-family:ui-monospace,monospace;fill:#d9d5ca}"
        ".axis{stroke:#555b62;stroke-width:1}.label{font-size:13px}"
        ".title{font-size:22px;font-weight:700}</style>"
        f'<text x="56" y="42" class="title">{title}</text>{body}</svg>\n'
    )


def _write_figures(
    figure_dir: Path, runs: Sequence[dict[str, Any]], details: Mapping[str, Any]
) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    palette = ["#4dc9b0", "#ff7a45", "#73a8ff", "#d28bff", "#f0c75e", "#e8668a"]
    learned_runs = [run for run in runs if int(run["train_decisions"]) > 0]
    algorithms = sorted({str(run["algorithm_id"]) for run in learned_runs})
    colors = {name: palette[index % len(palette)] for index, name in enumerate(algorithms)}
    curves = [(run, details[str(run["training_run_id"])]["curve"]) for run in learned_runs]
    last = max(decisions for _, curve in curves for decisions, _ in curve) or 1
    top = max(score for _, curve in curves for _, score in curve) or 1.0
    learning = (
        '<line x1="90" y1="450" x2="920" y2="450" class="axis"/>'
        '<line x1="90" y1="90" x2="90" y2="450" class="axis"/>'
        '<text x="90" y="474" class="label">0</text>'
        f'<text x="920" y="474" class="label" text-anchor="end">{last:,} decisions</text>'
        f'<text x="82" y="95" class="label" text-anchor="end">{top:,.0f}</text>'
        '<text x="82" y="454" class="label" text-anchor="end">0</text>'
    )
    for index, name in enumerate(algorithms):
        learning += (
            f'<rect x="{90 + index * 300}" y="60" width="16" height="4" fill="{colors[name]}"/>'
            f'<text x="{112 + index * 300}" y="67" class="label">{name}</text>'
        )
    for run, curve in curves:
        coordinates = " ".join(
            f"{90 + decisions / last * 830:.1f},{450 - score / top * 360:.1f}"
            for decisions, score in curve
        )
        learning += (
            f'<polyline points="{coordinates}" fill="none" '
            f'stroke="{colors[str(run["algorithm_id"])]}" stroke-width="2" opacity=".75"/>'
        )
    (figure_dir / "learning_curves.svg").write_text(
        _svg_document("Checkpoint score while training, one line per seed", learning),
        encoding="utf-8",
    )

    evaluation = [
        row for run in learned_runs for row in details[str(run["training_run_id"])]["evaluation"]
    ]
    taxonomy = failure_taxonomy(evaluation)
    failures = ""
    for index, (reason, values) in enumerate(taxonomy.items()):
        y = 90 + index * 52
        width = float(values["rate"]) * 700
        failures += (
            f'<text x="70" y="{y + 20}" class="label">{reason}</text>'
            f'<rect x="220" y="{y}" width="{width:.1f}" height="28" fill="#ff7a45"/>'
            f'<text x="{230 + width:.1f}" y="{y + 20}" class="label">'
            f"{float(values['rate']):.1%}</text>"
        )
    (figure_dir / "failure_taxonomy.svg").write_text(
        _svg_document("How unseen games ended, all trained agents", failures), encoding="utf-8"
    )

    distributions = ""
    maximum_mean = max(float(run["mean_score"]) for run in runs) or 1.0
    slot = min(130.0, 840 / len(runs))
    for index, run in enumerate(runs):
        learned = int(run["train_decisions"]) > 0
        name = str(run["algorithm_id"])
        x = 70 + index * slot
        height = float(run["mean_score"]) / maximum_mean * 310
        label = f"s{run['training_seed']}" if learned else name
        middle = x + slot * 0.4
        distributions += (
            f'<rect x="{x:.1f}" y="{450 - height:.1f}" width="{slot * 0.8:.1f}" '
            f'height="{height:.1f}" fill="{colors.get(name, "#7b828a")}"/>'
            f'<text x="{middle:.1f}" y="{442 - height:.1f}" class="label" '
            f'text-anchor="middle">{float(run["mean_score"]):.0f}</text>'
            f'<text x="{middle:.1f}" y="472" class="label" text-anchor="middle">{label}</text>'
        )
    for index, name in enumerate(algorithms):
        distributions += (
            f'<rect x="{70 + index * 300}" y="60" width="16" height="10" fill="{colors[name]}"/>'
            f'<text x="{94 + index * 300}" y="70" class="label">{name}</text>'
        )
    (figure_dir / "score_distributions.svg").write_text(
        _svg_document("Mean score on unseen games", distributions),
        encoding="utf-8",
    )


def generate_report(
    run_dir: str | Path,
    *,
    out: str | Path,
    publish_data: str | Path | None = None,
) -> dict[str, Any]:
    """Generate traceable Markdown, CSV, and dependency-free SVG evidence."""

    run_dir = Path(run_dir)
    out = Path(out)
    runs, details = _collect_runs(run_dir)
    summaries = _summarize_runs(runs)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# FlashRL experiment report",
        "",
        f"Source directory: `{run_dir}`",
        "",
        "## Method",
        "",
        "Only finalized manifests with held-out per-episode results are included. "
        "Scores are averaged within each trained policy first, then independent "
        "training-run means are summarized across seeds. The 95% interval is a "
        "seeded 10,000-sample percentile bootstrap over those run means.",
        "",
        "Training sample cost is indexed by decisions. Learning-curve "
        "area uses the same axis, and every published run row carries its "
        "manifest path and selected checkpoint SHA-256.",
        "",
        "## Held-out results",
        "",
        "| Algorithm | Runs | Games | Reached time limit | Mean | 95% CI |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in summaries:
        lines.append(
            f"| {summary['algorithm_id']} | {summary['training_runs']} | "
            f"{summary['evaluation_episodes']} | {summary['survived']} | "
            f"{summary['mean_score']:.2f} | "
            f"[{summary['ci95_low']:.2f}, {summary['ci95_high']:.2f}] |"
        )
    candidates = [summary for summary in summaries if summary["algorithm_id"] not in BASELINES]
    baselines = {
        str(summary["algorithm_id"]): summary
        for summary in summaries
        if summary["algorithm_id"] in BASELINES
    }
    if candidates and baselines:
        selected = max(candidates, key=lambda summary: float(summary["mean_score"]))
        lines.extend(["", "## Baseline comparisons", ""])
        for name in BASELINES:
            if name not in baselines:
                continue
            baseline = baselines[name]
            candidate_mean = float(selected["mean_score"])
            baseline_mean = float(baseline["mean_score"])
            difference = candidate_mean - baseline_mean
            relative = difference / baseline_mean * 100 if baseline_mean else float("inf")
            outcome = "beats" if difference > 0 else "does not beat"
            lines.append(
                f"- `{selected['algorithm_id']}` {outcome} {name}: "
                f"{candidate_mean:.2f} vs {baseline_mean:.2f} "
                f"({difference:+.2f}, {relative:+.1f}%)."
            )
        lines.extend(
            [
                "",
                "Confidence intervals above resample independent training-run means. "
                "A baseline point inside the learned interval is not evidence of a "
                "reliable learned-policy advantage over that baseline.",
            ]
        )
    if candidates:
        selected = max(candidates, key=lambda summary: float(summary["mean_score"]))
        selected_runs = [run for run in runs if run["experiment_id"] == selected["experiment_id"]]
        selected_details = [
            row
            for run in selected_runs
            for row in details[str(run["training_run_id"])]["evaluation"]
        ]
        taxonomy = failure_taxonomy(selected_details)
        representatives = select_representative_runs(selected_runs)
        lines.extend(
            [
                "",
                "## Failure taxonomy",
                "",
                "Ending reasons across all held-out episodes for the selected learned "
                "configuration:",
                "",
                "| Ending reason | Count | Rate |",
                "| --- | ---: | ---: |",
            ]
        )
        for reason, values in taxonomy.items():
            lines.append(f"| {reason} | {values['count']} | {float(values['rate']):.1%} |")
        lines.extend(["", "## Representative learned runs", ""])
        for role in ("median", "best"):
            run = representatives[role]
            lines.append(
                f"- **{role.title()}:** `{run['training_run_id']}` "
                f"(mean {float(run['mean_score']):.2f}, seed {run['training_seed']}, "
                f"checkpoint `{str(run['checkpoint_sha256'])[:12]}`)."
            )
        lines.extend(
            [
                "",
                "Episode scores are averaged within each trained policy before "
                "independent training-run means are summarized. Learning AUC uses "
                "decisions on the x-axis. Checkpoint and manifest identities "
                "below make every value traceable.",
            ]
        )
    lines.extend(
        [
            "",
            "## Run provenance",
            "",
            "| Run | Seed | Mean | Decisions | Checkpoint SHA-256 | Manifest SHA-256 / path |",
            "| --- | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for run in runs:
        lines.append(
            f"| {run['training_run_id']} | {run['training_seed']} | "
            f"{run['mean_score']:.2f} | {run['train_decisions']} | "
            f"`{str(run['checkpoint_sha256'])[:12]}` | "
            f"`{str(run['manifest_sha256'])[:12]}` / `{run['manifest_path']}` |"
        )
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")

    if publish_data is not None:
        publish_dir = Path(publish_data)
        prefix = out.stem.removesuffix("_report")
        _write_csv(publish_dir / f"{prefix}_runs.csv", runs)
        _write_csv(publish_dir / f"{prefix}_summary.csv", summaries)
        _write_figures(publish_dir / "figures", runs, details)
    print(f"wrote {out}")
    return {"runs": len(runs), "experiments": len(summaries), "report": str(out)}
