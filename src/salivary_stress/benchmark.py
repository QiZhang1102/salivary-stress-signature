"""Nested, subject-disjoint prediction and inner-loop panel selection."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class SelectColumns(TransformerMixin, BaseEstimator):
    def __init__(self, columns=()):
        self.columns = columns

    def fit(self, X, y=None):
        if "target" in self.columns or "subject" in self.columns:
            raise ValueError("Labels and identifiers cannot be model features")
        return self

    def transform(self, X):
        return X.loc[:, list(self.columns)]


def split_by_subject(X, y, groups, classification, folds, seed):
    if len(np.unique(groups)) < folds:
        raise ValueError("Too few subjects for the requested folds")
    splitter = (StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
                if classification else GroupKFold(folds, shuffle=True, random_state=seed))
    splits = list(splitter.split(X, y, groups))
    for train, test in splits:
        if set(groups[train]) & set(groups[test]):
            raise AssertionError("Participant leakage")
        if classification and (len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2):
            raise ValueError("One class in a fold; reduce fold count")
    return splits


def model_pipeline(columns, classification, model, seed):
    if model == "elasticnet":
        estimator = (LogisticRegression(penalty="elasticnet", solver="saga", max_iter=10000, random_state=seed)
                     if classification else ElasticNet(max_iter=20000, random_state=seed))
        grid = ({"model__C": [0.01, 0.1, 1.0, 10.0], "model__l1_ratio": [0.25, 0.75]}
                if classification else {"model__alpha": [0.01, 0.1, 1.0, 10.0], "model__l1_ratio": [0.25, 0.75]})
    elif model == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor
        cls = XGBClassifier if classification else XGBRegressor
        estimator = cls(n_estimators=100, learning_rate=0.05, n_jobs=1, random_state=seed,
                        reg_lambda=10, subsample=1, colsample_bytree=1)
        grid = {"model__max_depth": [1, 2], "model__min_child_weight": [5, 15]}
    else:
        raise ValueError(model)
    pipe = Pipeline([
        ("select", SelectColumns(columns)),
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()), ("model", estimator),
    ])
    return pipe, grid


def metrics(y, prediction, classification):
    if classification:
        return {"auroc": float(roc_auc_score(y, prediction)),
                "balanced_accuracy": float(balanced_accuracy_score(y, prediction >= 0.5)),
                "brier": float(brier_score_loss(y, prediction))}
    return {"mae": float(mean_absolute_error(y, prediction)), "r2": float(r2_score(y, prediction))}


def bootstrap_intervals(y, prediction, groups, classification, repeats, seed, reference=None):
    """Resample subjects, retaining their full trajectories and paired predictions.

    These intervals condition on already fitted outer-fold models; they do NOT
    include retraining/selection uncertainty or constitute external validation.
    """
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    indices = {g: np.flatnonzero(groups == g) for g in unique}
    scores = []
    deltas = []
    primary = "auroc" if classification else "mae"
    for _ in range(repeats):
        picked = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([indices[g] for g in picked])
        if classification and len(np.unique(y[index])) < 2:
            continue
        score = (roc_auc_score(y[index], prediction[index]) if classification
                 else mean_absolute_error(y[index], prediction[index]))
        scores.append(score)
        if reference is not None:
            ref_score = (roc_auc_score(y[index], reference[index]) if classification
                         else mean_absolute_error(y[index], reference[index]))
            # Positive means improvement for both task types.
            deltas.append(score - ref_score if classification else ref_score - score)
    if not scores:
        raise ValueError("No valid bootstrap draws")
    result = {f"{primary}_ci95": np.quantile(scores, [0.025, 0.975]).tolist(), "valid_bootstrap_draws": len(scores)}
    if deltas:
        result["improvement_vs_cortisol_ci95"] = np.quantile(deltas, [0.025, 0.975]).tolist()
    return result


def design(data, dataset):
    frame = data.copy()
    if dataset == "academic4":
        covariates = ["female"]
        marker_features = {m: [f"log_{m}"] for m in ["cortisol", "il1b", "crp", "iga"]}
        panels = {"covariates": [()], "cortisol": [("cortisol",)]}
        for size in [1, 2, 3]:
            panels[f"selected_{size}"] = list(combinations(marker_features, size))
        panels["all_4"] = [tuple(marker_features)]
    elif dataset == "tsst":
        # Original hormone script labels visit 3 task, 4-5 early, 6-7 late.
        # Both pre-task baseline visits are excluded from classification.
        frame = frame.loc[frame.visit >= 3].reset_index(drop=True)
        covariates = ["age", "female", "wake_hours"]
        for visit in [4, 5, 6, 7]:
            name = f"visit_{visit}"
            frame[name] = (frame.visit == visit).astype(float)
            covariates.append(name)
        marker_features = {m: [f"log_{m}", f"delta_{m}"] for m in ["cortisol", "saa"]}
        panels = {"covariates": [()], "cortisol": [("cortisol",)], "cortisol_saa": [("cortisol", "saa")]}
    else:
        raise ValueError("MAST is prepared and audited, not silently pooled or treated as a four-marker validation set")
    return frame, covariates, marker_features, panels


def evaluate(root: Path, dataset: str, output: Path, model="elasticnet", outer=5, inner=3, seed=20261207, bootstraps=1000):
    source = pd.read_csv(root / "data/processed" / f"{dataset}.csv")
    frame, covariates, marker_features, panel_specs = design(source, dataset)
    y = frame.target.to_numpy()
    groups = frame.subject.to_numpy()
    classification = dataset == "tsst"
    outer_splits = split_by_subject(frame, y, groups, classification, outer, seed)
    output.mkdir(parents=True, exist_ok=True)
    result = {"dataset": dataset, "model": model, "seed": seed, "outer_folds": outer, "inner_folds": inner,
              "subjects": int(frame.subject.nunique()), "observations": len(frame),
              "endpoint": "experimental_condition_task_and_recovery" if classification else "SISCO_stress_percentage",
              "interval_scope": "95% subject-bootstrap intervals conditional on fitted OOF models; no multiplicity adjustment",
              "results": {}}
    predictions = {}
    split_records = []
    for fold, (train, test) in enumerate(outer_splits):
        split_records.append({"fold": fold, "train_subjects": sorted(set(groups[train])), "test_subjects": sorted(set(groups[test]))})
    (output / "splits.json").write_text(json.dumps(split_records, indent=2))
    for panel_name, candidates in panel_specs.items():
        oof = np.full(len(frame), np.nan)
        chosen = []
        for fold, (train, test) in enumerate(outer_splits):
            inner_splits = split_by_subject(frame.iloc[train], y[train], groups[train], classification, inner, seed + fold + 1)
            candidates_columns = [tuple(covariates + [f for m in panel for f in marker_features[m]]) for panel in candidates]
            pipe, grid = model_pipeline(candidates_columns[0], classification, model, seed + fold)
            grid["select__columns"] = candidates_columns
            search = GridSearchCV(pipe, grid, scoring="roc_auc" if classification else "neg_mean_absolute_error",
                                  cv=inner_splits, n_jobs=1, error_score="raise", refit=True)
            search.fit(frame.iloc[train], y[train])
            oof[test] = (search.predict_proba(frame.iloc[test])[:, 1] if classification else search.predict(frame.iloc[test]))
            columns = search.best_params_["select__columns"]
            selected = [m for m, features in marker_features.items() if any(f in columns for f in features)]
            chosen.append({"fold": fold, "markers": selected, "parameters": search.best_params_,
                           "inner_score": float(search.best_score_), "test_metrics": metrics(y[test], oof[test], classification)})
        if not np.isfinite(oof).all():
            raise AssertionError("Missing outer-fold predictions")
        predictions[panel_name] = oof
        result["results"][panel_name] = {**metrics(y, oof, classification), "selection": chosen,
            "marker_selection_frequency": {m: count / outer for m, count in Counter(m for x in chosen for m in x["markers"]).items()}}
        print(f"{dataset}/{model}/{panel_name}: {metrics(y, oof, classification)}", flush=True)
    for panel_name, prediction in predictions.items():
        result["results"][panel_name].update(bootstrap_intervals(y, prediction, groups, classification, bootstraps, seed,
                                                                reference=predictions["cortisol"]))
        primary = "auroc" if classification else "mae"
        baseline = result["results"]["cortisol"][primary]
        score = result["results"][panel_name][primary]
        result["results"][panel_name]["improvement_vs_cortisol"] = score - baseline if classification else baseline - score
    detail = pd.DataFrame({"subject": groups, "target": y})
    if "visit" in frame:
        detail["visit"] = frame.visit
    for name, values in predictions.items():
        detail[name] = values
    detail.to_csv(output / "oof_predictions.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(result, indent=2))
    return result
