from __future__ import annotations

import argparse
from pathlib import Path

from .data import fetch, prepare, registry


def main():
    parser = argparse.ArgumentParser(description="01A reproducible public-data analysis")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("fetch")
    download.add_argument("--dataset", choices=["all", "tsst", "academic4", "mast"], default="all")
    commands.add_parser("prepare")
    run = commands.add_parser("benchmark")
    run.add_argument("--dataset", choices=["tsst", "academic4"], required=True)
    run.add_argument("--model", choices=["elasticnet", "xgboost"], default="elasticnet")
    run.add_argument("--outer", type=int, default=5)
    run.add_argument("--inner", type=int, default=3)
    run.add_argument("--seed", type=int, default=20261207)
    run.add_argument("--bootstraps", type=int, default=1000)
    run.add_argument("--run-dir", type=Path, default=Path("runs/initial"))
    mixed = commands.add_parser("mixed")
    mixed.add_argument("--output", type=Path, default=Path("runs/initial/mixed"))
    report = commands.add_parser("report")
    report.add_argument("--run-dir", type=Path, default=Path("runs/initial"))
    report.add_argument("--output", type=Path, default=Path("reports/initial"))
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "fetch":
        for name in registry(root) if args.dataset == "all" else [args.dataset]:
            print(fetch(root, name))
    elif args.command == "prepare":
        audit = prepare(root)
        for name in registry(root):
            print(name, audit[name]["subjects"], "participants;", audit[name]["observations"], "observations")
    elif args.command == "benchmark":
        from .benchmark import evaluate
        if args.outer < 2 or args.inner < 2 or args.bootstraps < 100:
            parser.error("Use at least 2 outer/inner folds and 100 bootstrap draws")
        evaluate(root, args.dataset, root / args.run_dir / f"{args.dataset}_{args.model}", args.model,
                 args.outer, args.inner, args.seed, args.bootstraps)
    elif args.command == "mixed":
        from .analysis import mixed_effects
        print(mixed_effects(root, root / args.output))
    elif args.command == "report":
        from .analysis import aggregate_report, figures
        aggregate_report(root / args.run_dir, root / args.output)
        figures(root, root / args.run_dir, root / args.output)


if __name__ == "__main__":
    main()
