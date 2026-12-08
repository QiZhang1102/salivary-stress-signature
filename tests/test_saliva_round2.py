"""Check the additional block structure and full-pipeline permutation invariants."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_path = Path(__file__).resolve().parents[1] / "scripts/saliva_round2.py"
_spec = importlib.util.spec_from_file_location("saliva_round2", _path)
analysis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analysis)


def sample():
    # Unequal date sizes, two repeated samples per person, pure date labels.
    rows = []
    for date in range(24):
        for person in range(2 + date % 3):
            for visit in range(2):
                rows.append({"date_group": f"d{date:02d}", "subject": f"p{date}_{person}",
                             "visit": visit, "target": date % 2,
                             "x": date % 2 + .2 * visit + .01 * person})
    return pd.DataFrame(rows)


def test_nested_date_blocks_keep_people_together_and_both_labels_present():
    frame = sample(); y = frame.target.to_numpy(); g = frame.date_group.to_numpy()
    splits = analysis.group_splits(frame, y, g, True, 5, 41)
    assert sorted(np.concatenate([b for _, b in splits]).tolist()) == list(range(len(frame)))
    for tr, te in splits:
        assert not set(g[tr]) & set(g[te])
        assert not set(frame.subject.iloc[tr]) & set(frame.subject.iloc[te])
        assert set(y[te]) == {0, 1}
        for a, b in analysis.group_splits(frame.iloc[tr], y[tr], g[tr], True, 3, 42):
            assert not set(g[tr[a]]) & set(g[tr[b]])
            assert not set(g[tr[a]]) & set(g[te])


def test_permutation_preserves_whole_date_and_participant_trajectories():
    frame = sample()
    result = analysis.permute_group_labels(frame, "date_group", np.random.default_rng(7))
    assert not np.array_equal(result, frame.target)
    joined = frame.assign(permuted=result)
    assert joined.groupby("date_group").permuted.nunique().max() == 1
    assert joined.groupby("subject").permuted.nunique().max() == 1
    before = frame.drop_duplicates("date_group").target.value_counts().to_dict()
    after = joined.drop_duplicates("date_group").permuted.value_counts().to_dict()
    assert before == after


def test_mixed_condition_blocks_are_rejected():
    frame = sample(); frame.loc[0, "target"] = 1
    with pytest.raises(ValueError, match="inconsistent"):
        analysis.permute_group_labels(frame, "date_group", np.random.default_rng(1))
    with pytest.raises(ValueError, match="multiple"):
        analysis.group_splits(frame, frame.target.to_numpy(), frame.date_group.to_numpy(), True, 5, 1)


def test_nested_predictions_cover_every_row_and_use_override_labels():
    frame = sample()
    rec, predictions, warnings = analysis.nested(frame, {"train_prevalence": [()]}, True, "date_group", 1)
    override = 1 - frame.target.to_numpy()
    rec2, predictions2, _ = analysis.nested(frame, {"train_prevalence": [()]}, True, "date_group", 1, override)
    assert len(predictions["train_prevalence"]) == len(frame)
    assert np.isfinite(predictions["train_prevalence"]).all()
    assert len(rec["train_prevalence"]["fold_metrics"]) == 5
    # Override affects both training means and the splitter; it is not ignored.
    assert not np.array_equal(predictions["train_prevalence"], predictions2["train_prevalence"])
