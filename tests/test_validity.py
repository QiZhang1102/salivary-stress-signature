import numpy as np
import pandas as pd
import pytest

from salivary_stress.benchmark import SelectColumns, bootstrap_intervals, design, model_pipeline, split_by_subject
from salivary_stress.data import condition_code, log_positive, tsst_table


def test_nested_splits_never_share_subjects():
    groups = np.repeat(np.arange(36), 5)
    y = np.repeat(np.arange(36) % 2, 5)
    x = pd.DataFrame({"x": np.arange(len(y))})
    outer = split_by_subject(x, y, groups, True, 3, 7)
    seen = []
    for train, test in outer:
        assert not set(groups[train]) & set(groups[test])
        seen.extend(test)
        for itr, iva in split_by_subject(x.iloc[train], y[train], groups[train], True, 3, 8):
            assert not set(groups[train][itr]) & set(groups[train][iva])
            assert not set(groups[train][itr]) & set(groups[test])
    assert sorted(seen) == list(range(len(y)))


def test_imputer_and_scaler_only_learn_training_data():
    train = pd.DataFrame({"x": [1., 3., np.nan, 5., 2., 4.]})
    pipe, _ = model_pipeline(("x",), False, "elasticnet", 1)
    pipe.fit(train, [1., 2., 2., 3., 1., 3.])
    median = pipe.named_steps["impute"].statistics_.copy()
    center = pipe.named_steps["scale"].mean_.copy()
    pipe.predict(pd.DataFrame({"x": [1e10, np.nan]}))
    np.testing.assert_equal(median, [3.])
    np.testing.assert_equal(pipe.named_steps["scale"].mean_, center)


@pytest.mark.parametrize("forbidden", ["subject", "target"])
def test_identifiers_and_labels_cannot_be_features(forbidden):
    with pytest.raises(ValueError, match="cannot"):
        SelectColumns((forbidden,)).fit(pd.DataFrame({forbidden: [1]}))


def test_log_does_not_invent_detection_limit_values():
    out = log_positive(pd.Series([0, -2, None, "bad", 1, np.inf]))
    assert out.isna().tolist() == [True, True, True, True, False, True]
    assert out.iloc[4] == 0


def test_unknown_group_is_not_silently_made_control():
    with pytest.raises(ValueError):
        condition_code(pd.Series(["Stress", "unknown"]))


def test_future_values_cannot_change_earlier_features(monkeypatch):
    raw = pd.DataFrame({"VPN": [1], "Condition": ["Stress"], "Sex": ["Female"],
                        "Age": [25], "Wakeup_Time": ["08:30:00"]})
    for slot in [1, 2, 3, 4, 5, 8, 9]:
        raw[f"Sv{slot}_Cort"] = float(slot + 1)
        raw[f"Sv{slot}_Amylase"] = float(slot + 2)
    monkeypatch.setattr("salivary_stress.data.read_table", lambda *args: raw.copy())
    before = tsst_table(None)
    raw["Sv9_Cort"] = 1e9
    after = tsst_table(None)
    pd.testing.assert_frame_equal(before.loc[before.visit < 7], after.loc[after.visit < 7])
    assert before.source_slot.tolist() == [1, 2, 3, 4, 5, 8, 9]
    assert before.loc[before.visit == 2, "delta_cortisol"].item() == 0
    model_frame, covariates, marker_features, panels = design(before, "tsst")
    assert model_frame.visit.tolist() == [3, 4, 5, 6, 7]
    assert "target" not in covariates


def test_paired_bootstrap_identical_models_have_zero_improvement():
    y = np.repeat([0, 1, 0, 1, 0, 1], 3)
    pred = .2 + y * .5
    groups = np.repeat(np.arange(6), 3)
    result = bootstrap_intervals(y, pred, groups, True, 100, 42, reference=pred.copy())
    assert result["improvement_vs_cortisol_ci95"] == [0., 0.]


def test_cross_sectional_panel_search_uses_whole_markers():
    frame = pd.DataFrame({"subject": ["a"], "target": [40], "female": [1]})
    _, _, features, panels = design(frame, "academic4")
    assert len(panels["selected_2"]) == 6
    assert len(panels["selected_3"]) == 4
    assert all(len(p) == 2 for p in panels["selected_2"])
    assert set(features) == {"cortisol", "il1b", "crp", "iga"}
