"""Guard pairing and treatment allocation, rather than snapshotting source numbers."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("skin_round2", Path(__file__).parents[1] / "scripts/skin_round2.py")
skin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(skin)


def raw_frame():
    return pd.DataFrame({
        "subject": ["one", "two"], "active_side": ["left", "right"],
        "before_left": [10., 20.], "before_right": [8., 18.],
        "after_left": [13., 21.], "after_right": [9., 22.],
    })


def test_contralateral_mapping_preserves_pairs_when_active_side_switches():
    result = skin.paired_changes(raw_frame())
    np.testing.assert_allclose(result.delta_active, [3, 4])
    np.testing.assert_allclose(result.delta_vehicle, [1, 1])
    np.testing.assert_allclose(result.paired_difference, [2, 3])


@pytest.mark.parametrize("problem", ["duplicate", "unknown_side", "missing"])
def test_ambiguous_pairs_fail_instead_of_silent_repair(problem):
    frame = raw_frame()
    if problem == "duplicate": frame.loc[1, "subject"] = "one"
    if problem == "unknown_side": frame.loc[1, "active_side"] = "unknown"
    if problem == "missing": frame.loc[1, "after_right"] = np.nan
    with pytest.raises(ValueError):
        skin.paired_changes(frame)


def test_constant_paired_effect_has_degenerate_bootstrap_interval():
    summary = skin.bootstrap_summary(np.repeat(2., 8), 1000, 17)
    assert summary["ci95"] == [2., 2.]
    assert summary["median_ci95"] == [2., 2.]


def test_sign_flip_includes_observed_and_is_reproducible():
    first, draws = skin.sign_flip_test(np.array([-1., 1., -2., 2.]), 1000, 8)
    second, other = skin.sign_flip_test(np.array([-1., 1., -2., 2.]), 1000, 8)
    assert first == second
    np.testing.assert_array_equal(draws, other)
    assert first["two_sided_pvalue"] == 1.
