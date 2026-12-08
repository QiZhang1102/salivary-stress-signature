"""Run the three public-data analyses with isolated logs and explicit failures."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys


TRACKS = ("saliva", "sleep", "skin")


def commands_for(track: str) -> list[list[str]]:
    commands = []
    if track == "saliva":
        commands.extend([
            [sys.executable, "-m", "salivary_stress.cli", "fetch"],
            [sys.executable, "-m", "salivary_stress.cli", "prepare"],
        ])
    command = [sys.executable, f"scripts/{track}_round2.py"]
    if track == "sleep":
        command.append("--fetch")
    commands.append(command)
    return commands


def run_track(root: Path, track: str, commands: list[list[str]]) -> dict:
    log = root / "runs/round2/orchestration" / f"{track}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env["MPLBACKEND"] = "Agg"
    result = {"track": track, "started_utc": datetime.now(timezone.utc).isoformat(),
              "log": str(log.relative_to(root)), "commands": [], "exit_code": 0}
    with log.open("w") as handle:
        for command in commands:
            try:
                run = subprocess.run(command, cwd=root, env=env, stdout=handle,
                                     stderr=subprocess.STDOUT, check=False)
                code = run.returncode
            except OSError as error:
                handle.write(f"Could not start command: {error}\n")
                code = 127
            result["commands"].append({"argv": command, "exit_code": code})
            if code:
                result["exit_code"] = code
                break
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    return result


def run_tracks(root: Path, commands: dict[str, list[list[str]]], workers: int) -> dict:
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(run_track, root, name, steps): name
                for name, steps in commands.items()}
        for job in as_completed(jobs):
            result = job.result()
            results[result["track"]] = result
            print(f"{result['track']}: exit {result['exit_code']}; {result['log']}", flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", nargs="+", choices=TRACKS, default=list(TRACKS))
    parser.add_argument("--serial", action="store_true", help="Run one track at a time")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    tracks = list(dict.fromkeys(args.tracks))
    results = run_tracks(root, {name: commands_for(name) for name in tracks},
                         1 if args.serial else len(tracks))
    manifest = root / "runs/round2/orchestration/status.json"
    manifest.write_text(json.dumps(results, indent=2) + "\n")
    return int(any(result["exit_code"] for result in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
