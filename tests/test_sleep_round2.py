"""Safeguards for clock alignment, physiological signal preservation and leakage."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyedflib")
spec = importlib.util.spec_from_file_location("sleep_round2", Path(__file__).parents[1] / "scripts/sleep_round2.py")
sleep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sleep)


def test_midnight_event_alignment_and_non_target_annotation(tmp_path):
    assert sleep.relative_event_seconds("00:01:05", "23:59:05") == 120
    p = tmp_path / "events.txt"
    p.write_text("00:00:10  APNEA-O           20       90\n"
                 "00:00:40  POSSIBLE           6       90\n"
                 "00:00:50  PB EVENT  PB      15\n")
    events, kinds = sleep.read_events(p, "23:59:50", 120)
    confirmed, uncertain = sleep.event_masks(events, 120)
    assert confirmed.sum() == 20
    assert confirmed[20:40].all()
    assert uncertain.sum() == 21
    assert kinds["POSSIBLE"] == 1
    with pytest.raises(ValueError, match="outside"):
        sleep.read_events(p, "23:59:50", 10)


def test_stable_spo2_and_low_spo2_alone_are_preserved():
    t = np.arange(60)
    x = np.column_stack([np.full(60, 96), 60 + np.sin(t / 3), np.sin(t), np.sin(t + .3), np.sin(t - .3)])
    assert not any(sleep.quality_flags(x).values())
    x[:, 0] = 75
    assert not any(sleep.quality_flags(x).values())
    x[:, 0] = 40
    assert not any(sleep.quality_flags(x).values())
    x[:, 1] = 3
    assert sleep.quality_flags(x)["coupled_low"]
    x[:, 0] = 0
    assert sleep.quality_flags(x)["invalid_oximetry"]


def test_held_subject_labels_do_not_change_own_predictions():
    rng = np.random.default_rng(91)
    df = pd.DataFrame({"subject": np.repeat(np.arange(6), 8), "target": np.tile([0, 1], 24), "feature": rng.normal(size=48)})
    pred, prior = sleep.grouped_predictions(df, ["feature"])
    changed = df.copy()
    changed.loc[changed.subject.eq(0), "target"] = 1 - changed.loc[changed.subject.eq(0), "target"]
    changed_pred, changed_prior = sleep.grouped_predictions(changed, ["feature"])
    np.testing.assert_allclose(pred[:8], changed_pred[:8])
    np.testing.assert_allclose(prior[:8], changed_prior[:8])


def test_time_shift_keeps_each_subject_event_burden():
    df = pd.DataFrame({"subject": np.repeat(["a", "b"], 100), "target": np.r_[np.ones(20), np.zeros(80), np.ones(50), np.zeros(50)], "uncertain_seconds": 0})
    df.loc[[15, 40, 120, 180], "uncertain_seconds"] = 10
    shifted, known = sleep.circular_shift_labels(df, np.random.default_rng(11))
    assert shifted[:100].sum() == 20
    assert shifted[100:].sum() == 50
    assert not np.array_equal(shifted, df.target)
    assert known[:100].sum() == 98
    assert known[100:].sum() == 98
    assert shifted[:100][known[:100]].sum() == 19
    assert shifted[100:][known[100:]].sum() == 49
    assert not np.array_equal(known, df.uncertain_seconds.eq(0))
