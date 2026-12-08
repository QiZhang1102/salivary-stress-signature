"""A failed analysis must not hide failure or cancel independent analyses."""
import importlib.util
from pathlib import Path
import sys


spec = importlib.util.spec_from_file_location(
    "round2_runner", Path(__file__).parents[1] / "scripts/run_round2.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_parallel_failure_is_reported_and_other_track_finishes(tmp_path):
    commands = {
        "failed": [[sys.executable, "-c", "raise SystemExit(7)"],
                   [sys.executable, "-c", "from pathlib import Path; Path('wrong').touch()"]],
        "independent": [[sys.executable, "-c",
                          "from pathlib import Path; Path('finished').write_text('ok')"]],
    }
    results = runner.run_tracks(tmp_path, commands, workers=2)
    assert results["failed"]["exit_code"] == 7
    assert len(results["failed"]["commands"]) == 1
    assert results["independent"]["exit_code"] == 0
    assert (tmp_path / "finished").read_text() == "ok"
    assert not (tmp_path / "wrong").exists()
