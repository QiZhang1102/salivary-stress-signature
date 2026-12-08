import json

import numpy as np
import pandas as pd

from salivary_stress.benchmark import evaluate


def test_complete_nested_panel_benchmark(tmp_path):
    rng = np.random.default_rng(2026)
    frame = pd.DataFrame({"subject": [f"person{i}" for i in range(36)], "female": rng.integers(0, 2, 36)})
    for marker in ["cortisol", "il1b", "crp", "iga"]:
        frame[f"log_{marker}"] = rng.normal(size=36)
    frame["target"] = 45 + 4 * frame.log_cortisol + rng.normal(size=36)
    source = tmp_path / "data/processed"
    source.mkdir(parents=True)
    frame.to_csv(source / "academic4.csv", index=False)
    out = tmp_path / "run"
    result = evaluate(tmp_path, "academic4", out, outer=3, inner=2, bootstraps=100)
    predictions = pd.read_csv(out / "oof_predictions.csv")
    assert len(predictions) == 36
    assert not predictions.isna().any().any()
    for fold in json.loads((out / "splits.json").read_text()):
        assert set(fold["train_subjects"]).isdisjoint(fold["test_subjects"])
    for chosen in result["results"]["selected_2"]["selection"]:
        assert len(chosen["markers"]) == 2
    assert result["results"]["all_4"]["mae"] < result["results"]["covariates"]["mae"]
