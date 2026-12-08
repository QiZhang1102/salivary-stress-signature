#!/usr/bin/env python3
"""Reproduce the second public-data saliva analysis; no participant data are published.

Run from the repository root after `saliva fetch && saliva prepare`.
All selected features, imputation, scaling and hyperparameters stay inside training.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
from itertools import combinations
import json
from pathlib import Path
import platform
import sys
import time
import urllib.request
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score, mean_absolute_error
from sklearn.model_selection import GridSearchCV, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from salivary_stress.benchmark import (design, metrics, model_pipeline,
                                      split_by_subject, bootstrap_intervals)
from salivary_stress.data import digest, read_table, registry, prepare

SEEDS = [20261207, 20261224, 20261248, 20261286, 20261344]
RAW_MAST = {
    "filename": "MAST_371_20261204_Raw.xlsx",
    "url": "https://osf.io/download/6b12ceb07a80d26b1f5a7438/",
    "sha256": "5bd99607215a2c2312676f12b7ef9f3947586a51c1a1a3dcc3c2479959c0ad46",
}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def permute_group_labels(frame, group_column, rng):
    """One label per exchangeability block; entire participant trajectories stay together."""
    if frame.groupby(group_column).target.nunique().max() != 1:
        raise ValueError("Permutation blocks contain inconsistent labels")
    labels = frame.groupby(group_column, sort=True).target.first()
    mapping = dict(zip(labels.index, rng.permutation(labels.to_numpy())))
    return frame[group_column].map(mapping).to_numpy()


def group_splits(frame, y, groups, classification, folds, seed):
    """Stratify homogeneous label blocks first, then expand whole blocks to rows.

    TSST labels are constant within participant/date. Splitting unique blocks
    directly avoids single-class folds from approximate row-weighted SGKF.
    """
    if not classification:
        return split_by_subject(frame, y, groups, False, folds, seed)
    block = pd.DataFrame({"group": groups, "label": y})
    if block.groupby("group").label.nunique().max() != 1:
        raise ValueError("Classification group has multiple target labels")
    unique = block.drop_duplicates("group").sort_values("group")
    if unique.label.value_counts().min() < folds:
        raise ValueError("Too few label blocks for stratification")
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    result = []
    for tr, te in splitter.split(unique.group, unique.label):
        train = np.flatnonzero(np.isin(groups, unique.group.iloc[tr]))
        test = np.flatnonzero(np.isin(groups, unique.group.iloc[te]))
        if set(groups[train]) & set(groups[test]):
            raise AssertionError("Overlapping classification blocks")
        result.append((train, test))
    return result


def nested(frame, panels, classification, grouping, seed, y_override=None):
    frame = frame.reset_index(drop=True)
    y = frame.target.to_numpy() if y_override is None else np.asarray(y_override)
    groups = frame[grouping].to_numpy()
    outer = group_splits(frame, y, groups, classification, 5, seed)
    predictions, records = {}, {}
    warning_count = 0
    for name, choices in panels.items():
        pred = np.full(len(frame), np.nan)
        selected = []
        for fold, (tr, te) in enumerate(outer):
            if set(frame.subject.iloc[tr]) & set(frame.subject.iloc[te]):
                raise AssertionError("A participant crosses the outer split")
            if name in ("train_mean", "train_median", "train_prevalence"):
                pred[te] = np.median(y[tr]) if name == "train_median" else np.mean(y[tr])
                continue
            inner = group_splits(frame.iloc[tr], y[tr], groups[tr], classification, 3, seed + fold + 1)
            for a, b in inner:
                if set(frame.subject.iloc[tr[a]]) & set(frame.subject.iloc[tr[b]]):
                    raise AssertionError("A participant crosses the inner split")
            pipe, grid = model_pipeline(choices[0], classification, "elasticnet", seed + fold)
            grid["select__columns"] = choices
            search = GridSearchCV(pipe, grid, cv=inner, scoring="roc_auc" if classification else "neg_mean_absolute_error",
                                  n_jobs=1, error_score="raise")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                search.fit(frame.iloc[tr], y[tr])
            warning_count += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
            pred[te] = search.predict_proba(frame.iloc[te])[:, 1] if classification else search.predict(frame.iloc[te])
            chosen = search.best_params_.copy()
            coefficients = search.best_estimator_.named_steps["model"].coef_.reshape(-1)
            chosen["nonzero_features"] = [c for c, v in zip(chosen["select__columns"], coefficients) if abs(v) > 1e-10]
            selected.append({"fold": fold, "parameters": chosen})
        if not np.isfinite(pred).all():
            raise AssertionError("Incomplete held-out predictions")
        predictions[name] = pred
        fold_metrics = [metrics(y[te], pred[te], classification) for _, te in outer]
        records[name] = {**metrics(y, pred, classification), "selection": selected,
                         "fold_metrics": fold_metrics,
                         "mean_fold_metrics": {k:float(np.mean([v[k] for v in fold_metrics])) for k in fold_metrics[0]}}
    return records, predictions, warning_count


def save_private(frame, predictions, destination):
    columns = [c for c in ("subject", "date_group", "visit", "target") if c in frame]
    output = frame[columns].copy()
    for name, values in predictions.items():
        output[name] = values
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)


def source_checks(root):
    checks = {}
    for name, item in registry(root).items():
        path = root / "data/raw" / item["filename"]
        observed = digest(path)
        if observed != item["sha256"]:
            raise ValueError(f"Source checksum changed: {name}")
        checks[name] = {"sha256": observed, "url": item["download"]}
    return checks


def add_dates(frame, root):
    raw = read_table(root / "data/raw/tsst.xlsx", "Mastersheet", "VPN")
    mapping = dict(zip("tsst:" + raw.VPN.astype(str), pd.to_datetime(raw.Date).dt.strftime("%Y-%m-%d")))
    out = frame.copy()
    out["date_group"] = out.subject.map(mapping)
    if out.date_group.isna().any():
        raise ValueError("Missing source date")
    return out


def tsst_analysis(root, out, private, seeds, permutations):
    source = pd.read_csv(root / "data/processed/tsst.csv")
    frame, cov, features, _ = design(source, "tsst")
    frame = add_dates(frame, root)
    panels = {
        "train_prevalence": [()],
        "covariates": [tuple(cov)],
        "cortisol": [tuple(cov + features["cortisol"])],
        "cortisol_saa": [tuple(cov + features["cortisol"] + features["saa"])],
    }
    subject_rows = frame.drop_duplicates("subject")
    result = {"subjects": int(frame.subject.nunique()), "observations": len(frame),
              "date_audit": {"dates": int(subject_rows.date_group.nunique()),
                             "date_size_counts": {str(k): int(v) for k, v in subject_rows.groupby("date_group").size().value_counts().items()},
                             "mixed_condition_dates": int((subject_rows.groupby("date_group").target.nunique() > 1).sum()),
                             "condition_date_counts": {str(k): int(v) for k, v in subject_rows.drop_duplicates("date_group").target.value_counts().items()},
                             "meaning": "Date is an observed session/batch proxy, not a verified randomization identifier."},
              "missing_features": {c: int(frame[c].isna().sum()) for c in set(sum([list(x[0]) for x in panels.values()], []))},
              "repeated_nested": {}, "phase_results": [], "sensitivity": {}, "convergence_warnings": 0}
    selected_pred = None
    for grouping in ("subject", "date_group"):
        repeated = []
        for seed in seeds:
            cache = private / f"tsst_{grouping}_{seed}.json"
            pred_path = private / f"tsst_{grouping}_{seed}.csv"
            if cache.exists() and pred_path.exists():
                saved = json.loads(cache.read_text()); rec = saved["records"]; nwarn = saved["warnings"]
                savedpred = pd.read_csv(pred_path); pred = {p: savedpred[p].to_numpy() for p in panels}
            else:
                rec, pred, nwarn = nested(frame, panels, True, grouping, seed)
                dump(cache, {"records": rec, "warnings": nwarn})
                save_private(frame, pred, pred_path)
            result["convergence_warnings"] += nwarn
            repeated.append({"seed": seed, "models": rec,
                             "dual_auroc_gain": rec["cortisol_saa"]["auroc"] - rec["cortisol"]["auroc"]})
            print("TSST", grouping, seed, {k: round(v["auroc"], 4) for k, v in rec.items()}, flush=True)
            if seed == seeds[0] and grouping == "date_group":
                selected_pred = pred
        result["repeated_nested"][grouping] = repeated
    primary = result["repeated_nested"]["date_group"][0]["models"]
    for model, pred in selected_pred.items():
        primary[model].update(bootstrap_intervals(frame.target.to_numpy(), pred, frame.date_group.to_numpy(), True, 2000,
                                                seeds[0], reference=selected_pred["cortisol"]))
    for visit, subset in frame.groupby("visit", sort=True):
        idx = subset.index.to_numpy()
        rec = {"visit": int(visit), "phase": subset.phase.iloc[0], "subjects": len(subset), "models": {}}
        for model in ("cortisol", "cortisol_saa"):
            rec["models"][model] = {**metrics(subset.target, selected_pred[model][idx], True),
                **bootstrap_intervals(subset.target.to_numpy(), selected_pred[model][idx], subset.date_group.to_numpy(), True,
                                      1000, seeds[0], reference=selected_pred["cortisol"][idx])}
        result["phase_results"].append(rec)
    all_cols = list(panels["cortisol_saa"][0])
    row_complete = frame[all_cols].notna().all(axis=1)
    complete_subjects = frame.loc[row_complete].groupby("subject").size()
    complete_subjects = set(complete_subjects[complete_subjects == 5].index)
    sensitivity_cases = {
        "complete_rows": (frame.loc[row_complete].reset_index(drop=True), panels),
        "complete_trajectories": (frame.loc[frame.subject.isin(complete_subjects)].reset_index(drop=True), panels),
        "absolute_markers_only": (frame, {"cortisol": [tuple(cov + ["log_cortisol"])],
                                          "cortisol_saa": [tuple(cov + ["log_cortisol", "log_saa"])]}),
        "without_demographics": (frame, {"cortisol": [tuple([x for x in cov if x.startswith("visit_")] + features["cortisol"])],
                                          "cortisol_saa": [tuple([x for x in cov if x.startswith("visit_")] + features["cortisol"] + features["saa"])]}),
    }
    for name, (sub, spec) in sensitivity_cases.items():
        rec, pred, nwarn = nested(sub, spec, True, "date_group", seeds[0])
        save_private(sub, pred, private / f"tsst_sensitivity_{name}.csv")
        result["sensitivity"][name] = {"subjects": int(sub.subject.nunique()), "rows": len(sub), "models": rec,
            "dual_auroc_gain": rec["cortisol_saa"]["auroc"] - rec["cortisol"]["auroc"]}
        result["convergence_warnings"] += nwarn
        print("TSST sensitivity", name, result["sensitivity"][name]["dual_auroc_gain"], flush=True)
    result["permutation"] = permutation_test(frame, {"cortisol_saa": panels["cortisol_saa"]}, True,
                                              "date_group", seeds[0], permutations, primary["cortisol_saa"]["auroc"], private / "tsst_permutation.json")
    return result, frame, panels


def permutation_test(frame, panels, classification, grouping, seed, n, observed, cache):
    model = next(iter(panels))
    rng = np.random.default_rng(seed + 90210)
    cached = json.loads(cache.read_text()) if cache.exists() else []
    values = []
    warnings_total = 0
    for b in range(n):
        y = permute_group_labels(frame, grouping, rng)
        if b < len(cached):
            score = cached[b]["score"]; nwarn = cached[b]["warnings"]
        else:
            rec, _, nwarn = nested(frame, panels, classification, grouping, seed, y_override=y)
            score = rec[model]["auroc" if classification else "mae"]
            cached.append({"iteration": b, "score": score, "warnings": nwarn})
            dump(cache, cached)
        values.append(score); warnings_total += nwarn
        if (b + 1) % 10 == 0 or b + 1 == n:
            print("permutation", grouping, b + 1, "/", n, flush=True)
    extreme = int(sum(v >= observed if classification else v <= observed for v in values))
    return {"observed": observed, "null_scores": values, "permutations": n, "extreme": extreme,
            "p_plus_one": (extreme + 1) / (n + 1), "minimum_resolvable_p": 1 / (n + 1),
            "null_tail_probability_binomial_ci95": list(binomtest(extreme, n).proportion_ci()),
            "exchangeability_unit": grouping, "entire_nested_pipeline_refit": True,
            "convergence_warnings": warnings_total,
            "interpretation": "Exploratory omnibus predictive association under block exchangeability; not a conditional sAA incremental test or a verified randomization test."}


def academic_analysis(root, out, private, seeds, permutations):
    frame = pd.read_csv(root / "data/processed/academic4.csv")
    marker = ["log_cortisol", "log_il1b", "log_crp", "log_iga"]
    panels = {"train_mean": [()], "train_median": [()], "covariates": [("female",)],
              "cortisol": [("female", "log_cortisol")],
              "selected_2": [tuple(["female", *c]) for c in combinations(marker, 2)],
              "all_4": [tuple(["female", *marker])]}
    result = {"subjects": len(frame), "repeated_nested": [], "convergence_warnings": 0}
    for seed in seeds:
        cache = private / f"academic_{seed}.json"; pred_path = private / f"academic_{seed}.csv"
        if cache.exists() and pred_path.exists():
            saved = json.loads(cache.read_text()); rec = saved["records"]; nwarn = saved["warnings"]
            savedpred = pd.read_csv(pred_path); pred = {p: savedpred[p].to_numpy() for p in panels}
        else:
            rec, pred, nwarn = nested(frame, panels, False, "subject", seed)
            dump(cache, {"records": rec, "warnings": nwarn}); save_private(frame, pred, pred_path)
        result["convergence_warnings"] += nwarn
        result["repeated_nested"].append({"seed": seed, "models": rec})
        print("academic", seed, {k: round(v["mae"], 3) for k, v in rec.items()}, flush=True)
        if seed == seeds[0]:
            for model in ("cortisol", "selected_2", "all_4"):
                rec[model].update(bootstrap_intervals(frame.target.to_numpy(), pred[model], frame.subject.to_numpy(), False,
                                                     2000, seed, reference=pred["cortisol"]))
    result["permutation"] = permutation_test(frame, {"all_4": panels["all_4"]}, False, "subject", seeds[0], permutations,
                                              result["repeated_nested"][0]["models"]["all_4"]["mae"], private / "academic_permutation.json")
    return result


def mast_audit(root):
    path = root / "data/raw/round2" / RAW_MAST["filename"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        request = urllib.request.Request(RAW_MAST["url"], headers={"User-Agent": "salivary-stress-signature/0.2"})
        with urllib.request.urlopen(request, timeout=90) as response:
            path.write_bytes(response.read())
    if digest(path) != RAW_MAST["sha256"]:
        raise ValueError("MAST raw source changed")
    raw = read_table(path, "Sheet1", "SubID").set_index("SubID").sort_index()
    recoded = read_table(root / "data/raw/mast.xlsx", "Sheet 1", "SubID").set_index("SubID").sort_index()
    if not raw.index.equals(recoded.index):
        raise ValueError("Raw and recoded identities differ")
    mapped = raw.Group.map({1: "Stress", 2: "Control"})
    group_mismatch = int((mapped != recoded.Group).sum())
    numerical = {}
    for column in ["BMI", *[f"Cortisol_{n:02d}" for n in range(1, 6)], *[f"LogCortisol_{n:02d}" for n in range(1, 6)]]:
        delta = (raw[column] - recoded[column]).abs()
        numerical[column] = {"max_absolute_difference": float(delta.max()), "different_cells": int((delta > 0).sum())}
    counts = {str(k): int(v) for k, v in mapped.value_counts().items()}
    return {"raw_source": RAW_MAST, "raw_recoded_group_mismatches": group_mismatch,
            "counts": counts, "paper_counts": {"Stress": 241, "Control": 130},
            "numeric_comparison": numerical, "raw_and_recoded_agree_in_groups": group_mismatch == 0,
            "resolution": "Both current author files agree on 240/131; original paper discrepancy remains unexplained. Labels are not edited."}, raw


def transfer_analysis(root, tsst, private, seed):
    audit, raw = mast_audit(root)
    mast = pd.read_csv(root / "data/processed/mast.csv")
    mast = mast.loc[mast.visit >= 3].reset_index(drop=True)
    specifications = {"covariates": ("age", "female"),
                      "absolute_cortisol": ("age", "female", "log_cortisol"),
                      "baseline_corrected_cortisol": ("age", "female", "log_cortisol", "delta_cortisol")}
    result = {"source_subjects": int(tsst.subject.nunique()), "target_subjects": int(mast.subject.nunique()),
              "target_rows": len(mast), "audit": audit,
              "design": "Phase-agnostic TSST task/recovery visits 3-7 train -> MAST post-task visits 3-5 test; no target tuning, recentering or prevalence correction.",
              "endpoint": "Experimental stress versus control assignment in two different tasks; not disease or everyday stress.",
              "models": {}, "convergence_warnings": 0}
    models, preds = {}, {}
    y = tsst.target.to_numpy()
    cv = group_splits(tsst, y, tsst.date_group.to_numpy(), True, 5, seed)
    for name, columns in specifications.items():
        pipe, grid = model_pipeline(columns, True, "elasticnet", seed)
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=1, error_score="raise")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            search.fit(tsst, y)
        result["convergence_warnings"] += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        # All target outcomes remain outside the source fit/tune procedure.
        pred = search.predict_proba(mast)[:, 1]; models[name] = search; preds[name] = pred
        result["models"][name] = {**metrics(mast.target, pred, True),
            **bootstrap_intervals(mast.target.to_numpy(), pred, mast.subject.to_numpy(), True, 2000, seed),
            "source_only_hyperparameters": search.best_params_,
            "by_visit": {str(v): metrics(g.target, pred[g.index], True) for v, g in mast.groupby("visit")}}
    const = np.full(len(mast), tsst.target.mean())
    result["models"]["source_prevalence"] = metrics(mast.target, const, True)
    for name in ("absolute_cortisol", "baseline_corrected_cortisol"):
        interval = bootstrap_intervals(mast.target.to_numpy(), preds[name], mast.subject.to_numpy(), True,
                                       2000, seed, reference=preds["covariates"])
        result["models"][name]["auroc_gain_vs_covariates"] = result["models"][name]["auroc"] - result["models"]["covariates"]["auroc"]
        result["models"][name]["auroc_gain_vs_covariates_ci95"] = interval["improvement_vs_cortisol_ci95"]
    # Explore the published-count discrepancy without selecting an altered dataset.
    base = preds["baseline_corrected_cortisol"]
    ranges = []
    for subject in mast.loc[mast.target == 0, "subject"].unique():
        changed = mast.target.to_numpy().copy(); changed[mast.subject.to_numpy() == subject] = 1
        ranges.append(roc_auc_score(changed, base))
    result["single_control_to_stress_flip_sensitivity"] = {
        "scenarios": len(ranges), "auroc_min": float(min(ranges)), "auroc_max": float(max(ranges)),
        "meaning": "All possible single-control relabelings to match the paper totals; not corrections or additional estimates."}
    # Repeat prediction with full-precision raw assay values; no model refit.
    precise = mast.copy()
    for visit, index in precise.groupby("visit").groups.items():
        ids = precise.loc[index, "subject"].str.split(":").str[-1].astype(int)
        current = raw.loc[ids, f"Cortisol_{int(visit):02d}"].to_numpy()
        baseline = raw.loc[ids, "Cortisol_02"].to_numpy()
        precise.loc[index, "log_cortisol"] = np.log(current)
        precise.loc[index, "delta_cortisol"] = np.log(current) - np.log(baseline)
    p = models["baseline_corrected_cortisol"].predict_proba(precise)[:, 1]
    result["full_precision_target_sensitivity"] = metrics(precise.target, p, True)
    lod = precise.copy()
    missing = lod.log_cortisol < np.log(1.5)
    # Baseline censoring also makes the log-change unavailable.
    baseline_log = lod.log_cortisol - lod.delta_cortisol
    lod.loc[missing, "log_cortisol"] = np.nan
    lod.loc[missing | (baseline_log < np.log(1.5)), "delta_cortisol"] = np.nan
    p = models["baseline_corrected_cortisol"].predict_proba(lod)[:, 1]
    result["reported_1_5_nmol_L_sensitivity"] = {**metrics(lod.target, p, True),
        "current_rows_below": int(missing.sum()), "delta_rows_unavailable": int(lod.delta_cortisol.isna().sum()),
        "handling": "Set values below the paper-reported assay sensitivity to missing; use only source-fitted medians, no target fitting."}
    save_private(mast, preds, private / "mast_transfer.csv")
    return result


def figures(result, out):
    seed_count = len(result["tsst"]["repeated_nested"]["subject"])
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 140, "savefig.dpi": 180})
    colors = {"cortisol": "#386cb0", "cortisol_saa": "#00897b", "covariates": "#8c8c8c"}
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.7), constrained_layout=True)
    for i, grouping in enumerate(("subject", "date_group")):
        rows = result["tsst"]["repeated_nested"][grouping]
        for name in colors:
            vals = [r["models"][name]["auroc"] for r in rows]
            ax[0].scatter(np.arange(len(vals)) * .028 + i - .055, vals, color=colors[name], s=34, label=name if i == 0 else None)
            ax[0].plot([i-.12, i+.12], [np.mean(vals)]*2, color=colors[name], lw=2)
        gains = [r["dual_auroc_gain"] for r in rows]
        ax[1].scatter(np.arange(len(gains)) * .028 + i - .055, gains, color="#00897b", s=40)
        ax[1].plot([i-.12, i+.12], [np.mean(gains)]*2, color="#00897b", lw=2)
    for a in ax:
        a.set_xticks([0, 1], ["Held-out people", "Held-out dates"])
        a.set_xlim(-.4, 1.4); a.grid(axis="y", alpha=.2)
    ax[0].axhline(.5, ls="--", color="#999", lw=1); ax[0].set_ylabel("Out-of-fold AUROC"); ax[0].legend(frameon=False, fontsize=9)
    ax[1].axhline(0, ls="--", color="#999", lw=1); ax[1].set_ylabel("AUROC gain: cortisol + sAA minus cortisol")
    fig.suptitle(f"TSST | Repeated nested validation ({seed_count} seeds)\nDots are split sensitivity, not independent confidence intervals", fontsize=12)
    fig.savefig(out / "tsst_split_stability.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    phases = result["tsst"]["phase_results"]
    for name in ("cortisol", "cortisol_saa"):
        vals = np.array([r["models"][name]["auroc"] for r in phases])
        ci = np.array([r["models"][name]["auroc_ci95"] for r in phases])
        xx = np.arange(len(vals)) + (-.08 if name == "cortisol" else .08)
        ax[0].errorbar(xx, vals, yerr=np.maximum(0, np.vstack((vals-ci[:,0], ci[:,1]-vals))), marker="o", capsize=3,
                       color=colors[name], label=name)
    ax[0].set_xticks(range(5), ["Task", "Early 1", "Early 2", "Late 1", "Late 2"])
    ax[0].set_ylabel("Held-out-date AUROC"); ax[0].axhline(.5, color="#999", ls="--"); ax[0].legend(frameon=False)
    cases = result["tsst"]["sensitivity"]
    labels = ["Complete rows", "Complete trajectories", "Absolute only", "No demographics"]
    vals = [v["dual_auroc_gain"] for v in cases.values()]
    ax[1].barh(labels, vals, color="#00897b"); ax[1].axvline(0, color="#666", lw=1)
    ax[1].set_xlabel("AUROC gain over cortisol (same retained sample)")
    ax[1].invert_yaxis()
    fig.suptitle("TSST | Phase and feature/missingness sensitivity\nPhase intervals: conditional date-block bootstrap, not retraining uncertainty", fontsize=12)
    fig.savefig(out / "tsst_phase_sensitivity.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.7), constrained_layout=True)
    specs = [("tsst", "Held-out-date TSST", "AUROC"), ("academic4", "Academic four-marker", "MAE (SISCO points)")]
    for a, (key, title, label) in zip(ax, specs):
        p = result[key]["permutation"]
        a.hist(p["null_scores"], bins=15, color="#b7cadf", edgecolor="white")
        a.axvline(p["observed"], color="#c75a38", lw=2, label=f"Observed; p={p['p_plus_one']:.3f}")
        a.set_title(title); a.set_xlabel(label); a.set_ylabel("Permutation count"); a.legend(frameon=False)
    fig.suptitle("Full nested-pipeline label permutations\nExploratory overall association; not a test of sAA's conditional incremental value", fontsize=12)
    fig.savefig(out / "permutation_checks.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    names = ["train_median", "covariates", "cortisol", "selected_2", "all_4"]
    pretty = ["Train median", "Sex only", "Cortisol", "Selected 2", "All 4"]
    for j, name in enumerate(names):
        vals = [r["models"][name]["mae"] for r in result["academic4"]["repeated_nested"]]
        ax[0].scatter(np.arange(len(vals))*.025+j-.05, vals, color="#386cb0", s=30)
        ax[0].plot([j-.15,j+.15], [np.mean(vals)]*2, color="#386cb0", lw=2)
    ax[0].set_xticks(range(5), pretty, rotation=20); ax[0].set_ylabel("Held-out MAE (SISCO percentage points)")
    ax[0].set_title(f"Academic data | {seed_count} nested splits")
    trans = result["transfer"]["models"]
    names2 = ["covariates", "absolute_cortisol", "baseline_corrected_cortisol"]
    vals = [trans[k]["auroc"] for k in names2]
    cis = np.array([trans[k]["auroc_ci95"] for k in names2])
    ax[1].errorbar(vals, range(3), xerr=np.maximum(0,np.vstack((np.array(vals)-cis[:,0],cis[:,1]-np.array(vals)))),fmt="o",color="#00897b",capsize=4)
    ax[1].set_yticks(range(3), ["Age + sex", "+ current cortisol", "+ baseline change"]); ax[1].invert_yaxis()
    ax[1].axvline(.5,color="#999",ls="--"); ax[1].set_xlabel("MAST AUROC | source-trained frozen model")
    ax[1].set_title("Exploratory TSST -> MAST transfer\nTarget labels retain unresolved paper-count mismatch")
    fig.suptitle("Saliva | Simple baselines and cross-task transport", fontsize=13)
    fig.savefig(out / "academic_and_transfer.png"); plt.close(fig)


def report(result, out):
    t = result["tsst"]; a = result["academic4"]; x = result["transfer"]
    seed_count = len(t["repeated_nested"]["subject"])
    def range_string(values):
        return f"{np.mean(values):.3f}（范围 {min(values):.3f}–{max(values):.3f}）"
    rows=[]
    for group, label in [("subject", "按受试者"), ("date_group", "按实验日期")]:
        r=t["repeated_nested"][group]
        rows.append(f"| {label} | {range_string([v['models']['cortisol']['auroc'] for v in r])} | {range_string([v['models']['cortisol_saa']['auroc'] for v in r])} | {range_string([v['dual_auroc_gain'] for v in r])} |")
    primary=t["repeated_nested"]["date_group"][0]["models"]
    gain_ci=primary["cortisol_saa"]["improvement_vs_cortisol_ci95"]
    fold_means={key:np.mean([r["models"][key]["mean_fold_metrics"]["auroc"] for r in t["repeated_nested"]["date_group"]])
                for key in ("cortisol", "cortisol_saa")}
    sr=[f"| {name} | {v['subjects']} | {v['rows']} | {v['dual_auroc_gain']:+.4f} |" for name,v in t["sensitivity"].items()]
    transfer_gain=x["models"]["baseline_corrected_cortisol"]["auroc_gain_vs_covariates"]
    transfer_ci=x["models"]["baseline_corrected_cortisol"]["auroc_gain_vs_covariates_ci95"]
    ar=[]
    for key in ["train_mean","train_median","covariates","cortisol","selected_2","all_4"]:
        values=[r["models"][key] for r in a["repeated_nested"]]
        ar.append(f"| {key} | {range_string([v['mae'] for v in values])} | {range_string([v['r2'] for v in values])} |")
    xr=[]
    for key, val in x["models"].items():
        xr.append(f"| {key} | {val['auroc']:.3f} | {val['brier']:.3f} | {val['balanced_accuracy']:.3f} |")
    text=f'''# 01A 第二轮公开数据验证

运行日期：2026-12-07（America/Los_Angeles）。本轮为已见数据上的探索性复核，没有预注册或独立临床验证。

## 本轮完成的验证

- TSST：{seed_count} 个固定种子的 5 折外层／3 折内层 Elastic Net；按人及按实验日期分别拆分。
- TSST：阶段分层、共同完整样本／完整轨迹、去除基线校正／去除人口学变量敏感性分析。
- TSST：{t['permutation']['permutations']} 次按日期置换，完整重训嵌套流程；Academic4：{a['permutation']['permutations']} 次按人置换。
- Academic4：训练集均值／中位数、性别、cortisol、内层选 2 项和全部 4 项的重复验证。
- MAST：核对作者最新 raw / recoded 工作簿；实际执行仅用 TSST 调参训练的冻结 cortisol 分支迁移、原始精度／检测灵敏度／单标签变动敏感性。

## 最重要的新发现：按日期隔离

TSST 原表有 144 人、42 个日期，每日 2–4 人；42 天均只有一个实验条件，20 天 stress、22 天 control。日期不是输入特征，而是额外的会话／批次代理分组。原先按人评估仍有效描述“新受试者”，但可能共享实验日，因此本轮同时要求新日期。不能仅凭日期字段断定原始随机化单位，日期置换也是探索性的可交换性假设。

分类拆分先在唯一受试者／日期组上按条件分层，再展开该组的全部行，每折保证两类且同人轨迹完全隔离。该实现与初始报告的逐行 StratifiedGroupKFold 不同，初始报告数值保留作为历史结果。本轮所有观察与置换都使用同一套组级分层规则。

| 拆分方式 | cortisol AUROC，{seed_count} 次均值与范围 | cortisol+sAA AUROC，{seed_count} 次均值与范围 | 双指标增益，{seed_count} 次均值与范围 |
|---|---|---|---|
{chr(10).join(rows)}

表中先合并每次外层留出预测计算 pooled-OOF AUROC，再汇总种子。为检验折间概率尺度差异，另保存每折 AUROC；按日期的 mean-fold AUROC 均值分别为 {fold_means['cortisol']:.3f} / {fold_means['cortisol_saa']:.3f}，与 pooled 口径不混用。

主种子（{SEEDS[0]}）的按日期双指标增益条件 bootstrap 95% 区间为 [{gain_ci[0]:.3f}, {gain_ci[1]:.3f}]。该区间按日期重采样、固定已有 OOF 模型；{seed_count} 次重训的范围是拆分敏感性，均不是包含全部数据选择过程的确证区间。重复拆分共享同一数据，不把它们当成独立实验。

![拆分稳定性](tsst_split_stability.png)

阶段结果由同一组按日期留出预测分层，不额外拟合每阶段模型。完整样本比较让两个 panel 使用同一批观测；删除缺失可能产生选择偏差，因此与插补结果并列。

| 按日期敏感性 | 人数 | 观测行 | 双指标 AUROC 增益 |
|---|---|---|---|
{chr(10).join(sr)}

![阶段和敏感性](tsst_phase_sensitivity.png)

## 置换结果代表什么

TSST 双指标模型的总体关联检验：p=(extreme+1)/(B+1)={t['permutation']['p_plus_one']:.3f}；Academic4 全四项：p={a['permutation']['p_plus_one']:.3f}。每次重新执行全部内层调参和外层预测；最小可分辨 p 为 {t['permutation']['minimum_resolvable_p']:.3f}，有限次数的 Monte Carlo 尾概率区间另存 metrics.json。

**总体可预测关联不等于 sAA 在 cortisol 条件下的独立增益。** TSST 标签置换破坏所有特征与条件的关联，不能作为增量价值的确证检验。多个敏感性／终点比较未做多重性校正。

![置换检查](permutation_checks.png)

## 四指标学业压力：必须超过简单预测

| 模型 | MAE，{seed_count} 次均值与范围（SISCO 百分点） | R²，{seed_count} 次均值与范围 |
|---|---|---|
{chr(10).join(ar)}

该数据仅 81 人、单次测量，且是作者处理后的补充表。内层选择了一个指标不代表其最终系数非零；metrics.json 同时记录被选特征与非零系数特征。负 R² 保留原值。

## TSST → MAST 探索性迁移

新的 raw 与 recoded 文件都为 240 stress／131 control，分组没有一处不一致；皮质醇与 BMI 差异为小数舍入量级。论文仍为 241／130，原因尚未获得作者解释。未为了匹配论文而改标签。

训练：TSST 任务及恢复阶段 3–7，使用不含阶段指示、起床时刻或 sAA 的共同特征；仅在 TSST 日期分组的 5 折验证中选择参数，然后全部源数据拟合。测试：MAST 任务后 3–5。两研究时间表不完全相同，因此这是**不使用精确时间对齐的跨任务迁移检查**，不是原双指标模型或同一采样协议的外部验证。没有用 MAST 标签重调参数、做目标域中心化、校准或挑选最好时点。

| 冻结源模型 | MAST AUROC | Brier | balanced accuracy（阈值 0.5） |
|---|---|---|---|
{chr(10).join(xr)}

基线校正 cortisol 相对同样源域训练的 age+sex 模型 AUROC 增益为 {transfer_gain:.3f}，配对受试者 bootstrap 95% 区间 [{transfer_ci[0]:.3f}, {transfer_ci[1]:.3f}]，仍条件于冻结源模型。这个跨任务 cortisol 信号与 TSST 中 sAA 的增量是两个不同问题。

将每一个 control 分别假设改为 stress 来达到论文人数时，基线校正模型 AUROC 范围为 {x['single_control_to_stress_flip_sensitivity']['auroc_min']:.3f}–{x['single_control_to_stress_flip_sensitivity']['auroc_max']:.3f}；这是所有单标签情景的界限，不是标签更正。使用 raw 全精度值 AUROC={x['full_precision_target_sensitivity']['auroc']:.3f}。将论文报告的 1.5 nmol/L 以下值设为缺失、只用源训练中位数插补时 AUROC={x['reported_1_5_nmol_L_sensitivity']['auroc']:.3f}（当前值涉及 {x['reported_1_5_nmol_L_sensitivity']['current_rows_below']} 行）。源／目标 assay、时序、性别分布和条件比例差异仍限制解释。

![四指标与迁移](academic_and_transfer.png)

## 如何复现

```bash
python -m pip install -e '.[dev]'
saliva fetch
saliva prepare
python scripts/saliva_round2.py --permutations 99
pytest -q tests/test_saliva_round2.py
```

默认全部 5 次拆分，本报告实际使用 {seed_count} 次；重训随机种子和来源 SHA-256 见 provenance.json。脚本每次从固定哈希 raw 重建 processed CSV，并记录处理代码和 CSV 哈希。另下载已固定哈希的 MAST raw 版本；遇上游变更直接停止。中间缓存、逐人／逐日期预测保存在 Git 忽略的 `runs/round2/saliva/`；公开目录只有汇总和图。脚本使用单线程 BLAS。移除私有缓存后可完整重训；恢复运行会复用同一配置缓存。

## 可支持的决策与剩余限制

本轮应以按日期结果、简单基线和全部敏感性联合判断是否值得增加检测。MAST 迁移只说明 cortisol 分支在另一个实验条件标签上的可迁移程度；它不能验证 sAA，更不能替代四指标独立重复采样。现有结果不支持直接推出日常压力诊断产品。

无法从现有工作簿补出的字段包括逐样本准确时刻、流率、真实 assay 批次与个体采样质控；不能把缺失字段通过模型补造出来。原始 TSST 论文给出下午实验窗口，不能等价成每个样本精确的昼夜节律校正。

来源：[TSST 论文](https://doi.org/10.1016/j.dib.2021.107245)、[TSST OSF](https://osf.io/6mvq7/)、[Academic4 数据](https://plos.figshare.com/articles/dataset/_p_Analyzed_data_p_/31105899)、[MAST 论文](https://doi.org/10.1038/s41597-025-06362-1)、[MAST OSF](https://osf.io/jbecx/)。
'''
    (out / "RESULTS.md").write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--permutations", type=int, default=99)
    parser.add_argument("--seed-count", type=int, default=5, choices=range(1, 6), help="Use 5 for the reported full analysis")
    args = parser.parse_args()
    if args.permutations < 1:
        parser.error("permutations must be positive")
    start = time.time(); root=args.root.resolve()
    out = root / "reports/round2/saliva"; out.mkdir(parents=True, exist_ok=True)
    private=root / "runs/round2/saliva"; private.mkdir(parents=True,exist_ok=True)
    checks=source_checks(root)
    # Always rebuild from hash-pinned raw files; never trust an existing CSV.
    prepare(root)
    processed_hashes={name:digest(root / "data/processed" / f"{name}.csv") for name in checks}
    # Config-specific caches avoid silently mixing experiments.
    config={"script_sha256":digest(Path(__file__)),"source_hashes":checks,"processed_sha256":processed_hashes,
            "processing_code_sha256":digest(root / "src/salivary_stress/data.py"),
            "benchmark_code_sha256":digest(root / "src/salivary_stress/benchmark.py"),
            "seeds":SEEDS[:args.seed_count],"permutations":args.permutations}
    cache_dir=private / hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:12]
    cache_dir.mkdir(exist_ok=True)
    tsst,frame,_=tsst_analysis(root,out,cache_dir,SEEDS[:args.seed_count],args.permutations)
    academic=academic_analysis(root,out,cache_dir,SEEDS[:args.seed_count],args.permutations)
    transfer=transfer_analysis(root,frame,cache_dir,SEEDS[0])
    result={"tsst":tsst,"academic4":academic,"transfer":transfer,
            "analysis_scope":"Exploratory public-data reanalysis; no confirmatory clinical validation", "config":config}
    dump(out / "metrics.json",result)
    figures(result,out);report(result,out)
    provenance={**config,"extra_source":RAW_MAST,"python":platform.python_version(),
                "packages":{p:importlib.metadata.version(p) for p in ["numpy","pandas","scikit-learn","scipy","matplotlib","openpyxl"]},
                "completed_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":time.time()-start,
                "command":f"python scripts/saliva_round2.py --permutations {args.permutations} --seed-count {args.seed_count}",
                "private_cache_directory":str(cache_dir.relative_to(root)),"source_protocol_checked_date":"2026-12-07"}
    dump(out / "provenance.json",provenance)
    print("Completed",out,"seconds",round(time.time()-start),flush=True)


if __name__ == "__main__":
    main()
