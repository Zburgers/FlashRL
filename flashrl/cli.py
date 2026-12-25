"""Command-line interface for FlashRL."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from flashrl import __version__
from flashrl.evaluation import BASELINES, EVALUATION_SEED


def _train(args: argparse.Namespace) -> None:
    from flashrl.training import TrainConfig, train

    options = json.loads(args.options)
    if args.decisions:
        options["total_decisions"] = args.decisions
    config = TrainConfig(
        algorithm=args.algorithm, seed=args.seed, output_dir=args.output_dir, agent=options
    )
    print(json.dumps(train(config), indent=2))


def _evaluate(args: argparse.Namespace) -> None:
    from flashrl.envs.chrome import ChromeDino
    from flashrl.evaluation import play, summarize
    from flashrl.training import load_agent

    policy = load_agent(args.policy)[0].policy() if args.policy not in BASELINES else None
    late = {} if args.late is None else {"late": [args.late, args.late]}
    with ChromeDino(args.pages) as chrome:
        rows = play(
            chrome,
            (policy or {"kind": args.policy}) | late,
            range(args.seed, args.seed + args.games),
            {"policy": args.policy},
        )
    print(json.dumps(summarize(rows), indent=2))


def _watch(args: argparse.Namespace) -> None:
    from flashrl.envs.chrome import ChromeDino
    from flashrl.training import load_agent

    policy = load_agent(args.policy)[0].policy() if args.policy not in BASELINES else None
    with ChromeDino(live=True, headless=False) as chrome:
        for _ in range(args.games):
            result = chrome.watch(policy or {"kind": args.policy}, seconds=args.minutes * 60)
            print(json.dumps(result), flush=True)


def _experiment(args: argparse.Namespace) -> None:
    from flashrl.experiments import load_experiment, run_experiment

    jobs = load_experiment(args.configuration)
    if args.dry_run:
        print("\n".join(job.run_id for job in jobs))
    else:
        run_experiment(jobs, resume=args.resume, workers=args.workers)


def _analyze(args: argparse.Namespace) -> None:
    from flashrl.analysis import generate_report

    generate_report(args.run_dir, out=args.out, publish_data=args.publish_data)


def _doctor(args: argparse.Namespace) -> None:
    from flashrl.doctor import collect_diagnostics

    print(json.dumps(collect_diagnostics(args.artifact_dir), indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flashrl", description="Reinforcement learning on Chrome's own Dino game."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train one agent on real chrome://dino")
    train.add_argument("algorithm", choices=["ppo", "dqn", "pixels"])
    train.add_argument("--decisions", type=int, help="how many decisions to train for")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--options", default="{}", help='agent settings as JSON: {"gamma": 0.98}')
    train.add_argument("--output-dir", default="runs")
    train.set_defaults(handler=_train)

    evaluate = commands.add_parser("evaluate", help="score a checkpoint or a baseline")
    evaluate.add_argument("policy", help=f"a best.pt file, or one of {', '.join(BASELINES)}")
    evaluate.add_argument("--games", type=int, default=20)
    evaluate.add_argument("--seed", type=int, default=EVALUATION_SEED)
    evaluate.add_argument("--pages", type=int, default=2)
    evaluate.add_argument(
        "--late",
        type=int,
        choices=range(3),
        help="make every key press this many frames late; by default pixel agents get the random "
        "delays they trained with, and everyone else is on time",
    )
    evaluate.set_defaults(handler=_evaluate)

    watch = commands.add_parser(
        "watch", help="watch an agent play in a normal Chrome window, at normal speed"
    )
    watch.add_argument("policy", help=f"a best.pt file, or one of {', '.join(BASELINES)}")
    watch.add_argument("--games", type=int, default=1)
    watch.add_argument("--minutes", type=float, default=10, help="stop each game after this long")
    watch.set_defaults(handler=_watch)

    experiment = commands.add_parser("experiment", help="run a matrix of agents and seeds")
    experiment.add_argument("configuration", type=Path)
    experiment.add_argument("--dry-run", action="store_true")
    experiment.add_argument("--resume", action="store_true", help="skip finished runs")
    experiment.add_argument("--workers", type=int, default=1)
    experiment.set_defaults(handler=_experiment)

    analyze = commands.add_parser("analyze", help="write a report from finished runs")
    analyze.add_argument("run_dir", type=Path)
    analyze.add_argument("--out", type=Path, default=Path("reports/experiment.md"))
    analyze.add_argument("--publish-data", type=Path)
    analyze.set_defaults(handler=_analyze)

    doctor = commands.add_parser("doctor", help="check that this machine can run FlashRL")
    doctor.add_argument("--artifact-dir", type=Path, default=Path("runs"))
    doctor.set_defaults(handler=_doctor)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.handler(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
