#!/usr/bin/env python3
"""Reproduce the UCDDB public-data audit and exploratory validation.

Raw records and per-window predictions stay in ignored data/ and runs/.
Published reports contain only aggregate results. Requires the ``sleep`` extra.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import time
from urllib.request import urlopen
import warnings

os.environ.setdefault("MPLCONFIGDIR", "/tmp/salivary-sleep-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyedflib
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://physionet.org/files/ucddb/1.0.0/"
MANIFEST_SHA = "c844fb0eb8bc35936d7a5b07cecab895e29d9a2c93dac3a23465e799e00385a1"
RECORDS_SHA = "1f74753cc5af759b42d4bb6fff518e9c9ea773bccf93c27179aad60755afde1e"
CHANNELS = ["SpO2", "Pulse", "Flow", "ribcage", "abdo"]
SEED = 20261207
EVENT_RE = re.compile(r"^(\d{2}:\d{2}:\d{2})\s+(APNEA-[OCM]|HYP-[OCM]|POSSIBLE|PB EVENT)\s+(?:(?:PB|CS)\s+)?(\d+)")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def download_one(root, name, digest=None):
    path = root / name
    if path.exists() and (digest is None or sha256(path) == digest):
        return
    for attempt in range(5):
        try:
            suffix = "?download=1" if attempt % 2 else ""
            with urlopen(BASE + name + suffix, timeout=180) as response:
                blob = response.read()
            if digest and hashlib.sha256(blob).hexdigest() != digest:
                raise ValueError(f"Source hash changed: {name}")
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(blob)
            tmp.replace(path)
            return
        except Exception:
            if attempt == 4:
                raise
            time.sleep(attempt + 1)


def prepare_sources(raw, fetch):
    raw.mkdir(parents=True, exist_ok=True)
    for name, digest in [("SHA256SUMS.txt", MANIFEST_SHA), ("RECORDS", RECORDS_SHA)]:
        if fetch:
            download_one(raw, name, digest)
        if not (raw / name).exists() or sha256(raw / name) != digest:
            raise ValueError(f"Missing/changed pinned manifest: {name}; run with --fetch")
    expected = {line.split()[-1]: line.split()[0] for line in (raw / "SHA256SUMS.txt").read_text().splitlines()}
    records = [line.removesuffix(".rec") for line in (raw / "RECORDS").read_text().splitlines() if line.endswith(".rec")]
    if len(records) != 25 or len(set(records)) != 25:
        raise ValueError("Expected the complete 25-record UCDDB PSG cohort")
    files = [r + ext for r in records for ext in [".rec", "_respevt.txt", "_stage.txt"]]
    if fetch:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda n: download_one(raw, n, expected[n]), files))
    for name in files:
        if not (raw / name).exists() or sha256(raw / name) != expected[name]:
            raise ValueError(f"Missing/changed source file: {name}")
    return records, [{"file": n, "url": BASE + n, "sha256": expected[n], "bytes": (raw / n).stat().st_size} for n in files]


def clock_seconds(value):
    h, m, s = map(int, value.replace(".", ":").split(":"))
    return h * 3600 + m * 60 + s


def relative_event_seconds(clock, start_clock):
    """Align time-of-day events to the same PSG recording, across midnight."""
    return (clock_seconds(clock) - clock_seconds(start_clock)) % 86400


def read_events(path, start_clock, duration):
    events, audit = [], Counter()
    for line in Path(path).read_text().splitlines():
        if not re.match(r"^\d{2}:\d{2}:\d{2}", line):
            continue
        match = EVENT_RE.match(line)
        if not match:
            raise ValueError(f"Unparsed event in {path.name}: {line}")
        clock, kind, length = match.groups()
        onset, length = relative_event_seconds(clock, start_clock), int(length)
        audit[kind] += 1
        if onset >= duration or length <= 0:
            raise ValueError(f"Event outside same PSG time axis: {path.name} {clock}")
        events.append({"onset": onset, "duration": length, "kind": kind})
    return events, dict(audit)


def event_masks(events, duration):
    """Confirmed apnea/hypopnea only; uncertain/PB windows are excluded from ML."""
    confirmed = np.zeros(duration, bool)
    uncertain = np.zeros(duration, bool)
    for event in events:
        sl = slice(event["onset"], min(duration, event["onset"] + event["duration"]))
        if event["kind"].startswith(("APNEA-", "HYP-")):
            confirmed[sl] = True
        else:
            uncertain[sl] = True
    return confirmed, uncertain


def quality_flags(x):
    """Fixed 60-second review rules. They are not validated quality labels.

    x has rows=seconds and columns=SpO2, Pulse, Flow, ribcage, abdo.
    Low SpO2 alone and a stable, quantized SpO2 trace are not reasons to fail.
    """
    spo2, pulse = x[:, 0], x[:, 1]
    invalid = np.mean(~np.isfinite(spo2) | (spo2 <= 0) | (spo2 > 100))
    coupled_low = np.mean((spo2 < 50) & (pulse < 20))
    nonfinite = np.mean(~np.isfinite(x), axis=0).max()
    all_frozen = bool(np.all(np.nanstd(x, axis=0) < 1e-10))
    return {"invalid_oximetry": bool(invalid >= .1), "coupled_low": bool(coupled_low >= .1),
            "nonfinite": bool(nonfinite >= .1), "all_channels_frozen": all_frozen}


def window_features(x):
    features = {}
    for j, name in enumerate(CHANNELS):
        z = x[:, j].copy()
        if name == "SpO2":
            z[(z <= 0) | (z > 100)] = np.nan
        if name == "Pulse":
            z[(z <= 0) | (z > 250)] = np.nan
        finite = z[np.isfinite(z)]
        if len(finite):
            q = np.quantile(finite, [.05, .5, .95])
            features.update({f"{name}_median": q[1], f"{name}_std": float(np.std(finite)),
                             f"{name}_q05": q[0], f"{name}_q95": q[2],
                             f"{name}_diff_std": float(np.nanstd(np.diff(z)))})
        else:
            features.update({f"{name}_{s}": np.nan for s in ["median", "std", "q05", "q95", "diff_std"]})
    features["SpO2_below90_fraction"] = float(np.mean((x[:, 0] > 0) & (x[:, 0] < 90)))
    for j in [3, 4]:
        valid = np.isfinite(x[:, 2]) & np.isfinite(x[:, j])
        a, b = x[valid, 2], x[valid, j]
        features[f"flow_{CHANNELS[j]}_correlation"] = float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else np.nan
    return features


def extract_cohort(raw, records, cache):
    rows, audits, night_stats, synthetic = [], [], [], []
    for record in records:
        print(f"Extracting {record}", flush=True)
        with pyedflib.EdfReader(str(raw / (record + ".rec"))) as edf:
            labels = [s.strip() for s in edf.getSignalLabels()]
            duration = int(edf.file_duration)
            start = edf.getStartdatetime().strftime("%H:%M:%S")
            channels = []
            audit = {"record": record, "duration_seconds": duration, "psg_start_clock": start, "channels": []}
            for name in CHANNELS:
                j = labels.index(name)
                fs = edf.getSampleFrequency(j)
                if fs != int(fs):
                    raise ValueError("Non-integer sampling frequency needs an explicit resampling implementation")
                signal = edf.readSignal(j)
                digital = edf.readSignal(j, digital=True)
                if len(signal) != duration * int(fs):
                    raise ValueError("Incomplete channel")
                # Median within each second: a fixed retrospective preprocessing rule.
                channels.append(np.median(signal.reshape(duration, int(fs)), axis=1))
                dmin, dmax = edf.getDigitalMinimum(j), edf.getDigitalMaximum(j)
                audit["channels"].append({"name": name, "fs": fs, "unit": edf.getPhysicalDimension(j),
                    "samples": len(signal), "physical_min": edf.getPhysicalMinimum(j), "physical_max": edf.getPhysicalMaximum(j),
                    "nonfinite_samples": int((~np.isfinite(signal)).sum()),
                    "digital_outside_header_count": int(((digital < dmin) | (digital > dmax)).sum())})
        x = np.column_stack(channels)
        events, kinds = read_events(raw / (record + "_respevt.txt"), start, duration)
        confirmed, uncertain = event_masks(events, duration)
        stages = np.loadtxt(raw / (record + "_stage.txt"), dtype=int).reshape(-1)
        stage_seconds = np.repeat(stages, 30)
        audit.update({"annotation_types": kinds, "stage_epochs": len(stages), "stage_codes": dict(Counter(map(str, stages))),
                      "assumed_stage_epoch_seconds": 30, "stage_duration_difference_seconds": duration - len(stage_seconds),
                      "event_time_axis": "event clock minus same PSG EDF start, modulo 24h"})
        n = duration // 60
        flag_per_sec = np.zeros(duration, bool)
        for i in range(n):
            sl = slice(i * 60, (i + 1) * 60)
            z = x[sl]
            flags = quality_flags(z)
            review = any(flags.values())
            flag_per_sec[sl] = review
            row = {"subject": record, "window": i, "event_seconds": int(confirmed[sl].sum()),
                   "uncertain_seconds": int(uncertain[sl].sum()), "review_flag": review, **flags, **window_features(z)}
            row["target"] = int(row["event_seconds"] >= 10)
            rows.append(row)
            if i % 20 == 0 and not review:
                # Constructed sensor corruptions are a separate software stress test.
                variants = {"missing_all": np.full_like(z, np.nan), "oximetry_zero": z.copy(),
                            "all_frozen": np.broadcast_to(z[0], z.shape).copy(), "stable_spo2": z.copy(),
                            "low_spo2_only": z.copy()}
                variants["oximetry_zero"][:, 0] = 0
                variants["stable_spo2"][:, 0] = 96
                variants["low_spo2_only"][:, 0] = 75
                variants["low_spo2_only"][:, 1] = 60
                for kind, corrupted in variants.items():
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        detected = any(quality_flags(corrupted).values())
                    synthetic.append({"subject": record, "kind": kind, "flagged": detected})
        actual_events = [e for e in events if e["kind"].startswith(("APNEA-", "HYP-"))]
        intersect = sum(bool(flag_per_sec[e["onset"]:min(duration, e["onset"] + e["duration"])].any()) for e in actual_events)
        night_stats.append({"subject": record, "seconds": duration, "full_window_seconds": n * 60,
            "review_seconds": int(flag_per_sec.sum()), "event_seconds": int(confirmed.sum()),
            "review_event_seconds": int((confirmed & flag_per_sec).sum()), "events": len(actual_events),
            "events_intersecting_review": intersect, "uncertain_or_pb_events": len(events) - len(actual_events)})
        audits.append(audit)
    df, ns = pd.DataFrame(rows), pd.DataFrame(night_stats)
    cache.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache / "windows.pkl")
    ns.to_json(cache / "night_audit.json", orient="records", indent=2)
    json_write(cache / "edf_audit.json", audits)
    pd.DataFrame(synthetic).to_csv(cache / "synthetic_stress.csv", index=False)
    return df, ns, audits, pd.DataFrame(synthetic)


def grouped_predictions(df, features, y=None):
    target = df.target.to_numpy() if y is None else np.asarray(y)
    groups = df.subject.to_numpy()
    pred = np.full(len(df), np.nan)
    prior = np.full(len(df), np.nan)
    for train, test in LeaveOneGroupOut().split(df, target, groups):
        assert not set(groups[train]) & set(groups[test])
        model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                              LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000))
        model.fit(df.iloc[train][features], target[train])
        pred[test] = model.predict_proba(df.iloc[test][features])[:, 1]
        prior[test] = target[train].mean()
    if not np.isfinite(pred).all():
        raise ValueError("Missing held-subject predictions")
    return pred, prior


def score(y, pred):
    return {"auroc": float(roc_auc_score(y, pred)), "auprc": float(average_precision_score(y, pred)),
            "brier": float(brier_score_loss(y, pred))}


def subject_bootstrap(df, predictions, iterations, seed):
    rng = np.random.default_rng(seed)
    subjects = sorted(df.subject.unique())
    indices = {s: np.flatnonzero(df.subject.to_numpy() == s) for s in subjects}
    y = df.target.to_numpy()
    draws = {name: [] for name in predictions}
    gain = []
    for _ in range(iterations):
        ix = np.concatenate([indices[s] for s in rng.choice(subjects, len(subjects), replace=True)])
        if len(np.unique(y[ix])) < 2:
            continue
        vals = {name: score(y[ix], p[ix]) for name, p in predictions.items()}
        for name, value in vals.items():
            draws[name].append(value)
        gain.append(vals["multichannel"]["auroc"] - vals["oximetry"]["auroc"])
    out = {name: {metric: list(map(float, np.quantile([v[metric] for v in values], [.025, .975])))
                  for metric in ["auroc", "auprc", "brier"]} for name, values in draws.items()}
    return out, list(map(float, np.quantile(gain, [.025, .975])))


def circular_shift_labels(df, rng):
    """Shift labels AND unknown mask together on each subject's full time axis."""
    out = np.zeros(len(df), dtype=int)
    known = np.zeros(len(df), dtype=bool)
    for _, positions in df.groupby("subject", sort=True).indices.items():
        if len(positions) < 61:
            raise ValueError("A recording must exceed 60 full minutes")
        shift = int(rng.integers(30, len(positions) - 29))
        out[positions] = np.roll(df.iloc[positions].target.to_numpy(), shift)
        original_known = df.iloc[positions].uncertain_seconds.eq(0).to_numpy()
        known[positions] = np.roll(original_known, shift)
        assert known[positions].sum() == original_known.sum()
        assert out[positions][known[positions]].sum() == df.iloc[positions].target.to_numpy()[original_known].sum()
    return out, known


def analyze(df, ns, audits, synthetic, args):
    # Exclude ambiguous/PB-containing windows rather than silently call them negative.
    eligible = df.uncertain_seconds.eq(0)
    ml = df.loc[eligible].reset_index(drop=True)
    feature_names = [c for c in df if any(c.startswith(n + "_") for n in CHANNELS) or c.startswith("flow_")]
    oximetry = [c for c in feature_names if c.startswith(("SpO2_", "Pulse_"))]
    predictions = {}
    for name, features in [("oximetry", oximetry), ("multichannel", feature_names)]:
        print(f"LOSO model: {name}", flush=True)
        predictions[name], prior = grouped_predictions(ml, features)
    predictions["training_prevalence"] = prior
    confidence, gain_ci = subject_bootstrap(ml, predictions, args.bootstrap, SEED)
    model_metrics = {}
    for name, pred in predictions.items():
        individual = [score(g.target, pred[g.index])["auroc"] for _, g in ml.groupby("subject") if g.target.nunique() == 2]
        model_metrics[name] = {**score(ml.target, pred), "conditional_subject_bootstrap_95ci": confidence[name],
                               "macro_subject_auroc": float(np.mean(individual)), "subjects_with_both_classes": len(individual)}
    y = ml.target.to_numpy()
    rng = np.random.default_rng(SEED + 71)
    null = []
    for b in range(args.permutations):
        shifted, known = circular_shift_labels(df, rng)
        control_df = df.loc[known].reset_index(drop=True)
        pred, _ = grouped_predictions(control_df, feature_names, shifted[known])
        null.append(float(roc_auc_score(shifted[known], pred)))
        print(f"Within-person circular-shift control {b + 1}/{args.permutations}", flush=True)
    totals = ns.drop(columns="subject").sum().to_dict()
    quality = {k: int(v) for k, v in totals.items()}
    quality.update({"review_window_fraction": float(df.review_flag.mean()),
                    "event_seconds_intersecting_review_fraction": float(ns.review_event_seconds.sum() / ns.event_seconds.sum()),
                    "events_intersecting_review_fraction": float(ns.events_intersecting_review.sum() / ns.events.sum()),
                    "night_review_fraction_median": float(np.median(ns.review_seconds / ns.full_window_seconds)),
                    "night_review_fraction_range": [float(v) for v in [min(ns.review_seconds / ns.full_window_seconds), max(ns.review_seconds / ns.full_window_seconds)]],
                    "flag_reason_window_counts": {c: int(df[c].sum()) for c in ["invalid_oximetry", "coupled_low", "nonfinite", "all_channels_frozen"]}})
    summary = {"cohort": {"subjects": int(df.subject.nunique()), "psg_hours": float(ns.seconds.sum() / 3600),
        "complete_60s_windows": len(df), "ml_windows": len(ml), "ambiguous_or_pb_windows_excluded": int((~eligible).sum()),
        "positive_windows": int(y.sum()), "positive_prevalence": float(y.mean()),
        "confirmed_event_count": int(ns.events.sum()), "annotation_kind_counts": dict(sum((Counter(a["annotation_types"]) for a in audits), Counter())),
        "stage_code_counts": dict(sum((Counter(a["stage_codes"]) for a in audits), Counter())),
        "stage_duration_differences_seconds": dict(Counter(str(a["stage_duration_difference_seconds"]) for a in audits))},
        "quality_review_rules": quality, "models": model_metrics,
        "paired_multichannel_minus_oximetry_auroc": {"estimate": model_metrics["multichannel"]["auroc"] - model_metrics["oximetry"]["auroc"], "conditional_95ci": gain_ci},
        "circular_shift_negative_control": {"iterations": len(null), "auroc_values": null,
            "observed_auroc": model_metrics["multichannel"]["auroc"],
            "monte_carlo_upper_tail_fraction": float((1 + sum(v >= model_metrics["multichannel"]["auroc"] for v in null)) / (len(null) + 1)) if null else None,
            "interpretation": "Exploratory temporal negative control, not an exact exchangeable permutation test. Confirmed labels and the POSSIBLE/PB unknown mask are shifted together; per-person eligible window counts and positive counts are exactly preserved. Models are refitted on the shifted known windows."},
        "synthetic_software_stress_test": synthetic.groupby("kind").flagged.agg(["count", "sum", "mean"]).to_dict(orient="index"),
        "design": {"validation": "leave-one-subject-out, 25 folds", "window_seconds": 60, "positive_label": "at least 10 seconds overlapping confirmed apnea/hypopnea",
            "features": feature_names, "oximetry_features": oximetry, "hyperparameters": "fixed L2 logistic regression C=1; no tuning", "bootstrap_iterations": args.bootstrap,
            "clinical_quality_labels_available": False, "prospective_workflow_validation": False,
            "training_prevalence_baseline_note": "Use Brier for this baseline. Its pooled LOSO AUROC is anticorrelated with held-person burden because excluding a high-burden person lowers the training prior; per-person AUROC is exactly 0.5."}}
    pd.DataFrame({"subject": ml.subject, "window": ml.window, "target": y, **predictions}).to_csv(args.cache / "oof_predictions.csv", index=False)
    return summary, ml, predictions


def figures(summary, ml, predictions, out):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 180})
    colors = {"oximetry": "#287e9b", "multichannel": "#d07925", "training_prevalence": "#8d969c"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for name in ["oximetry", "multichannel"]:
        fpr, tpr, _ = roc_curve(ml.target, predictions[name])
        axes[0].plot(fpr, tpr, color=colors[name], label=f"{name}: AUC {summary['models'][name]['auroc']:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Held-person event-window classification")
    axes[0].legend(loc="lower right", fontsize=9)
    names = ["oximetry", "multichannel"]
    for i, name in enumerate(names):
        result = summary["models"][name]
        low, high = result["conditional_subject_bootstrap_95ci"]["auroc"]
        axes[1].errorbar(result["auroc"], i, xerr=[[max(0, result["auroc"] - low)], [max(0, high - result["auroc"])]], fmt="o", capsize=4, color=colors[name])
    axes[1].set(yticks=range(len(names)), yticklabels=["Oximetry + pulse", "+ respiratory channels"], xlabel="AUROC (conditional subject bootstrap 95% CI)", xlim=(.45, .95), ylim=(-.6, 1.6))
    axes[1].axvline(.5, color="gray", ls="--", lw=1)
    fig.suptitle("UCDDB: 25-subject leave-one-person-out validation", fontsize=13)
    fig.tight_layout(); fig.savefig(out / "event_model_validation.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    q = summary["quality_review_rules"]
    values = [q["review_window_fraction"], q["event_seconds_intersecting_review_fraction"], q["events_intersecting_review_fraction"]]
    axes[0].barh(["Full windows flagged", "Event seconds overlapping flags", "Events touching any flag"], 100 * np.array(values), color=["#637d94", "#d07925", "#a34945"])
    for i, v in enumerate(values): axes[0].text(v * 100, i, f" {v * 100:.2f}%", va="center")
    axes[0].set(xlabel="Percent", title="Review rules: flags and event overlap", xlim=(0, max(.5, max(values) * 130)))
    stress = summary["synthetic_software_stress_test"]
    keys = list(stress)
    display_names = {"stable_spo2": "Stable SpO2 (96%)", "oximetry_zero": "SpO2 zero", "missing_all": "All missing", "low_spo2_only": "Low SpO2 (75%) only", "all_frozen": "All channels frozen"}
    axes[1].barh([display_names[k] for k in keys], [100 * stress[k]["mean"] for k in keys], color="#287e9b")
    axes[1].set(xlabel="Flagged constructed windows (%)", xlim=(0, 110), title="Synthetic software checks only")
    fig.suptitle("Quality flags are candidates for review, not validated ground truth", fontsize=12)
    fig.tight_layout(); fig.savefig(out / "quality_and_event_retention.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    bins = np.linspace(0, 1, 11)
    for name in ["oximetry", "multichannel"]:
        prob = predictions[name]; xx, yy = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            use = (prob >= lo) & (prob < hi)
            if use.sum() >= 10:
                xx.append(prob[use].mean()); yy.append(ml.target.to_numpy()[use].mean())
        axes[0].plot(xx, yy, "o-", color=colors[name], label=name)
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(xlabel="Mean predicted probability", ylabel="Observed event-window fraction", title="Out-of-person calibration (descriptive)", xlim=(0, 1), ylim=(0, 1)); axes[0].legend(fontsize=9)
    null = summary["circular_shift_negative_control"]["auroc_values"]
    if null: axes[1].hist(null, bins=min(10, len(null)), color="#8999a5", alpha=.85, label="Within-person time shifts")
    axes[1].axvline(summary["models"]["multichannel"]["auroc"], color=colors["multichannel"], lw=2, label="Observed")
    axes[1].set(xlabel="LOSO AUROC after refitting", ylabel="Control runs", title=f"Temporal negative control ({len(null)} shifts)", xlim=(.45, .92)); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "calibration_and_negative_control.png"); plt.close(fig)


def report(summary, out, args):
    c, q, models = summary["cohort"], summary["quality_review_rules"], summary["models"]
    a, b, baseline = models["oximetry"], models["multichannel"], models["training_prevalence"]
    gain = summary["paired_multichannel_minus_oximetry_auroc"]
    control = summary["circular_shift_negative_control"]
    null = control["auroc_values"]
    range_text = f"{min(null):.3f}–{max(null):.3f}" if null else "未执行"
    stress = summary["synthetic_software_stress_test"]
    stress_n = stress["all_frozen"]["count"]
    text = f'''# 呼吸暂停公开数据：第二轮实际结果

本报告由 `scripts/sleep_round2.py` 生成。分析方案日期：2026-12-07，具体运行时间见 provenance.json；本轮是探索性分析，未预注册，也未执行临床工作流试验。

**已完成完整 UCDDB 队列的波形审计、质量规则检查、事件保留评估和按人留出的事件窗口分类。多通道分类有计算增益；质量规则仍缺真实质控标签，不能据此声称减少重测或可靠排除坏数据。**

## 数据和标签

- [UCDDB v1.0.0 官方来源](https://physionet.org/content/ucddb/1.0.0/)，DOI `10.13026/C26C7D`；许可为 Open Data Commons Attribution License v1.0。使用时应引用数据提供者和 PhysioNet，原始记录不随代码分发。
- 全部 **{c['subjects']} 人／夜，{c['psg_hours']:.2f} 小时**；25 个 PSG `.rec` 与 50 个评分文件均通过固定官方 SHA-256 清单校验。[来源与文件摘要](provenance.json)
- 采用同一 PSG 内的 SpO2、Pulse、Flow、ribcage、abdo；标准 `pyedflib` 解码，每秒中位数后切为不重叠 60 秒窗口。未使用另一套 Holter 时间轴。
- 事件按“事件时钟减同一 PSG 起始时钟，跨午夜取模”对齐；所有事件起点均在对应记录范围内。呼吸暂停／低通气共 **{c['confirmed_event_count']:,} 个**。
- 全部 {c['complete_60s_windows']:,} 个完整窗口，含 POSSIBLE 或 PB 的 {c['ambiguous_or_pb_windows_excluded']} 个窗口排除，剩余 **{c['ml_windows']:,} 个**。标签为至少 10 秒与确证 apnea/hypopnea 重叠；阳性 {c['positive_windows']:,} 窗（{c['positive_prevalence']:.2%}）。这不是 AHI，也不是患者级诊断。
- 官方说明只定义阶段代码 0–7；实测有 **{c['stage_code_counts'].get('8', 0)} 个 code 8**，code 6/7 合计 {c['stage_code_counts'].get('6', 0) + c['stage_code_counts'].get('7', 0)} 个。没有把 code 8 猜成伪迹。阶段时长与波形的末尾差为 1–30 秒；按 30 秒阶段长度仅作审计，阶段代码没有作为模型输入或质量真值。[聚合审计](source_audit.json)
- 部分数字样本超出 EDF 头部量程声明，仍按标准库校准并记录；没有把这些数值直接当作削顶。此来源限制会影响向其他设备迁移的解释。

## 事件窗口模型：25 折 leave-one-subject-out

每次留出一个完整受试者，其所有窗口均不进入训练；插补和标准化只拟合训练人群。固定 L2 Logistic Regression，C=1，无超参数或指标选择。第一模型使用 SpO2 与脉搏的窗口统计，第二模型增加气流、胸腹努力和相关性特征。是离线整窗识别，不能称为未来事件预测。

| 模型 | 合并 AUROC | 按人 AUROC 均值 | AUPRC | Brier（低为佳） |
|---|---:|---:|---:|---:|
| SpO2 + Pulse | {a['auroc']:.4f} | {a['macro_subject_auroc']:.4f} | {a['auprc']:.4f} | {a['brier']:.4f} |
| 加入呼吸通道 | {b['auroc']:.4f} | {b['macro_subject_auroc']:.4f} | {b['auprc']:.4f} | {b['brier']:.4f} |
| 训练折阳性比例 | 不作排序基线解释 | 0.5000 | 不作排序基线解释 | {baseline['brier']:.4f} |

配对 AUROC 增益 **{gain['estimate']:+.4f}**，按人 bootstrap 的条件 95% 区间 **[{gain['conditional_95ci'][0]:+.4f}, {gain['conditional_95ci'][1]:+.4f}]**。多通道 AUROC 条件区间 [{b['conditional_subject_bootstrap_95ci']['auroc'][0]:.4f}, {b['conditional_subject_bootstrap_95ci']['auroc'][1]:.4f}]。{args.bootstrap:,} 次 bootstrap 对已有留出预测重采样，没有重训，不包含全部模型开发不确定性。

训练折阳性比例在同一测试人内为常数；合并 LOSO 排序会因排除高负担个体反向改变训练比例，故其合并 AUROC 不适合作为“随机水平”。原始数值仍保存在 metrics.json，主要用 Brier 比较该基线。PR 的总体参考阳性率是 {c['positive_prevalence']:.3f}。

![事件窗口分类及按人置信区间](event_model_validation.png)

## 质量规则和真实事件交叠

固定的 60 秒 **review flag** 条件为：SpO2 非有限或不在 (0,100] 的秒数 ≥10%；SpO2<50 且 Pulse<20 同时出现 ≥10%；任一通道非有限 ≥10%；或五个通道全部整窗冻结。阈值是本轮工程规则，未由真实质量标签验证。稳定 SpO2 台阶和低氧本身不会触发标记。

| 指标 | 实际结果 |
|---|---:|
| 标记完整窗口 | {q['review_seconds'] // 60} / {c['complete_60s_windows']:,}（{q['review_window_fraction']:.3%}） |
| 各夜标记率中位数 | {q['night_review_fraction_median']:.3%} |
| 各夜标记率范围 | {q['night_review_fraction_range'][0]:.3%}–{q['night_review_fraction_range'][1]:.3%} |
| 与标记重叠的确证事件时间 | {q['review_event_seconds']:,} / {q['event_seconds']:,} 秒（{q['event_seconds_intersecting_review_fraction']:.3%}） |
| 至少部分触及标记的确证事件 | {q['events_intersecting_review']} / {q['events']:,}（{q['events_intersecting_review_fraction']:.3%}） |

**若直接删掉全部标记窗口，会影响部分真正事件；本轮保留原波形并把标记作为复核候选。** 未标记也不代表信号已证实合格。没有真实逐通道质量标注，因此不报告质控 sensitivity/specificity、有效夜改善或重测节省。

构造性软件检查从未标记原窗口按固定间隔取 {stress_n} 个片段：全缺失 {stress['missing_all']['sum']}/{stress_n}、SpO2 归零 {stress['oximetry_zero']['sum']}/{stress_n}、五通道冻结 {stress['all_frozen']['sum']}/{stress_n} 被规则标记；SpO2 固定 96 有 {stress['stable_spo2']['sum']}/{stress_n}，仅降至 75 且脉搏正常有 {stress['low_spo2_only']['sum']}/{stress_n} 被标记。这些正是规则针对的构造模式，只检查程序行为，不代表真实故障检出率。

![质量标记、事件交叠与构造性检查](quality_and_event_retention.png)

## 稳健性：时移负对照和校准

每人的标签和 POSSIBLE/PB 未知掩码共同循环移动至少 30 分钟，再按移动后的已知窗口选择特征并完整重训 LOSO 模型；这样保持各人的可用窗口数和阳性数。共 {len(null)} 次，AUROC 为 **{range_text}**，观察值 {b['auroc']:.3f}。这支持模型利用了时间对齐的信息，且负对照仍保留个人事件负担带来的信号。

这是有限次数的探索性时移检验，睡眠信号非平稳，不能当成严格可交换的置换 p 值或确证检验。校准图为留出预测的描述性分箱；尚未执行独立队列再校准或阈值临床验证。

![校准与完整重训的时移负对照](calibration_and_negative_control.png)

## 能支持的下一步

可以继续开发以简单多通道特征为基线的离线研究原型。要验证产品定位，仍需真实 HSAT 的逐通道双人质控标签、原设备规则，以及独立设备／中心数据；公开 PSG 的事件分类增益不能替代这些证据。本轮没有使用 Apnea-ECG 或 SHHS，也没有训练深度模型。

## 复现和检查

```bash
python -m pip install -e '.[dev,sleep]'
python scripts/sleep_round2.py --fetch --bootstrap {args.bootstrap} --permutations {args.permutations}
pytest -q tests/test_sleep_round2.py
```

首次下载约 0.8 GB PSG 与标注；以后复跑核对同一官方清单并重新提取特征。逐人窗口、模型预测和细分审计留在 ignored `runs/sleep_round2/`；提交到 Git 的只有聚合指标、图、来源摘要与脚本。报告也由脚本重写，参数及版本见 provenance.json。

测试覆盖跨午夜对齐、未知事件排除、低氧／稳定台阶保留、留出人的标签不影响其预测，以及标签与未知掩码共同移位。本轮没有跨设备验证、前瞻性验证或医疗诊断结论。
'''
    (out / "RESULTS.md").write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing UCDDB PSG/annotation files (~750 MB) with pinned SHA checks")
    parser.add_argument("--raw", type=Path, default=ROOT / "data/sleep_round2/raw")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/sleep_round2")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/round2/sleep")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--permutations", type=int, default=20, help="Exploratory circular-shift refits (not an exact permutation p-value)")
    args = parser.parse_args()
    if args.bootstrap < 2 or args.permutations < 0: parser.error("bootstrap >= 2 and permutations >= 0 required")
    args.out.mkdir(parents=True, exist_ok=True); args.cache.mkdir(parents=True, exist_ok=True)
    records, sources = prepare_sources(args.raw, args.fetch)
    df, ns, audits, synthetic = extract_cohort(args.raw, records, args.cache)
    summary, ml, predictions = analyze(df, ns, audits, synthetic, args)
    json_write(args.out / "metrics.json", summary)
    # Source identities/hashes are public file provenance, never participant measurements.
    json_write(args.out / "provenance.json", {"run_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED,
        "source": "https://physionet.org/content/ucddb/1.0.0/", "dataset_doi": "10.13026/C26C7D",
        "license": "Open Data Commons Attribution License v1.0", "source_manifest_sha256": MANIFEST_SHA,
        "records_manifest_sha256": RECORDS_SHA, "sources": sources,
        "script_sha256": sha256(Path(__file__)), "command": f"python scripts/sleep_round2.py --fetch --bootstrap {args.bootstrap} --permutations {args.permutations}",
        "packages": {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "pyedflib"]},
        "decoder": "pyedflib.EdfReader.readSignal physical calibration; same-record PSG channels only",
        "cache_used": False})
    total_channel_counts = {name: {"records": 0, "samples": 0, "nonfinite_samples": 0, "digital_outside_header_count": 0} for name in CHANNELS}
    for record in audits:
        for ch in record["channels"]:
            dest = total_channel_counts[ch["name"]]; dest["records"] += 1
            for key in ["samples", "nonfinite_samples", "digital_outside_header_count"]: dest[key] += ch[key]
    json_write(args.out / "source_audit.json", {"all_75_files_verified_against_pinned_official_manifest": True,
        "selected_channels": total_channel_counts, "sampling_frequencies_hz": sorted({ch["fs"] for r in audits for ch in r["channels"]}),
        "stage_epoch_assumption": "30 seconds; no stage labels used as model inputs or quality ground truth",
        "per_record_audit_retained_locally": "runs/sleep_round2/edf_audit.json",
        "review_rule_note": "Out-of-header digital values are audited but are not called clipping; quantized/stable SpO2 and low SpO2 alone are not rejected."})
    figures(summary, ml, predictions, args.out)
    report(summary, args.out, args)
    print(json.dumps({"cohort": summary["cohort"], "models": summary["models"], "quality": summary["quality_review_rules"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
