"""Descriptive longitudinal analysis and aggregate research figures."""
from __future__ import annotations

import json
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd


def mixed_effects(root: Path, output: Path):
    import statsmodels.formula.api as smf
    data = pd.read_csv(root / "data/processed/tsst.csv")
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for marker in ["cortisol", "saa"]:
        column = f"log_{marker}"
        frame = data.dropna(subset=[column, "age", "female", "wake_hours"]).copy()
        formula = f"{column} ~ C(target) * C(visit) + age + female + wake_hours"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = smf.mixedlm(formula, frame, groups=frame.subject)
            fitted = model.fit(reml=False, method=["lbfgs", "powell"], maxiter=1000, disp=False)
        (output / f"mixed_{marker}.txt").write_text("\n".join(line.rstrip() for line in fitted.summary().as_text().splitlines()) + "\n")
        results[marker] = {"converged": bool(fitted.converged), "n": int(fitted.nobs),
                           "subjects": int(frame.subject.nunique()), "formula": formula,
                           "warnings": sorted(set(str(w.message) for w in caught)),
                           "interpretation": "Descriptive full-cohort model; exploratory unadjusted coefficient p-values, not prediction validation"}
    (output / "mixed_status.json").write_text(json.dumps(results, indent=2))
    return results


def figures(root: Path, run: Path, output: Path):
    cache = root / "runs/.mplconfig"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    data = pd.read_csv(root / "data/processed/tsst.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for ax, marker in zip(axes, ["cortisol", "saa"]):
        for group, label, color in [(0, "Control", "#59738b"), (1, "Stress", "#bf5839")]:
            summary = data.loc[data.target == group].groupby("visit")[f"log_{marker}"].agg(["median", lambda v: v.quantile(.25), lambda v: v.quantile(.75)])
            ax.plot(summary.index, summary.iloc[:, 0], "o-", color=color, label=label)
            ax.fill_between(summary.index, summary.iloc[:, 1], summary.iloc[:, 2], color=color, alpha=.12)
        ax.set(title=marker, xlabel="Observed visit (not elapsed minutes)", ylabel="Natural log concentration / activity")
        ax.legend(frameon=False)
    fig.suptitle("TSST: median and interquartile range; descriptive")
    fig.savefig(output / "tsst_trajectories.png", dpi=180)
    plt.close(fig)
    metric_files = sorted(run.glob("*/metrics.json"))
    if not metric_files:
        return
    ncols = min(2, len(metric_files))
    nrows = (len(metric_files) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.8 * nrows), squeeze=False, constrained_layout=True)
    for ax, path in zip(axes.flat, metric_files):
        result = json.loads(path.read_text())
        primary = "auroc" if result["dataset"] == "tsst" else "mae"
        names = list(result["results"])
        values = [result["results"][n][primary] for n in names]
        bounds = np.array([result["results"][n][f"{primary}_ci95"] for n in names])
        # CIs need not contain the original estimate; draw bounds directly.
        for i, (value, bound) in enumerate(zip(values, bounds)):
            ax.hlines(i, bound[0], bound[1], color="#59738b", linewidth=2)
            ax.plot(value, i, "o", color="#173e52")
        ax.set(yticks=range(len(names)), yticklabels=names, xlabel=primary.upper(), title=f"{result['dataset']} / {result['model']}")
        ax.invert_yaxis()
        if primary == "auroc":
            ax.axvline(.5, color="gray", linestyle=":")
    for ax in list(axes.flat)[len(metric_files):]:
        ax.set_visible(False)
    fig.suptitle("Nested CV: out-of-fold performance; conditional subject-bootstrap 95% intervals")
    fig.savefig(output / "model_comparison.png", dpi=180)
    plt.close(fig)
    academic = [json.loads(p.read_text()) for p in metric_files if json.loads(p.read_text())["dataset"] == "academic4"]
    if academic:
        fig, ax = plt.subplots(figsize=(6.5, 3.8), constrained_layout=True)
        for result in academic:
            keys = ["covariates", "selected_1", "selected_2", "selected_3", "all_4"]
            ax.plot(range(5), [result["results"][k]["mae"] for k in keys], "o-", label=result["model"])
        ax.set(xlabel="Number of assayed markers", ylabel="Out-of-fold MAE (SISCO percentage points)",
               title="Panel size: marker choice occurs inside inner CV", xticks=range(5))
        ax.legend(frameon=False)
        fig.savefig(output / "panel_size_performance.png", dpi=180)
        plt.close(fig)
        fig, axes = plt.subplots(1, len(academic), figsize=(5.5 * len(academic), 3.7), squeeze=False, constrained_layout=True)
        for ax, result in zip(axes.flat, academic):
            markers = ["cortisol", "il1b", "crp", "iga"]
            frequency = result["results"]["selected_2"]["marker_selection_frequency"]
            ax.bar(markers, [frequency.get(m, 0) for m in markers], color="#59738b")
            ax.set(ylim=(0, 1), title=result["model"], ylabel="Fraction of outer folds selected")
        fig.suptitle("Two-marker panel inclusion; included coefficients may shrink to zero")
        fig.savefig(output / "selection_stability.png", dpi=180)
        plt.close(fig)


def aggregate_report(run: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    lines = ["# Initial public-data benchmark", "", "Exploratory internal validation. No clinical or universal-stress claim.", "",
             "Intervals resample participants from existing out-of-fold predictions; they do not include model-refitting uncertainty. Multiple panel/model comparisons are exploratory.", ""]
    lines += ["Panel size counts included assays, not nonzero fitted coefficients. Regularization and tied inner scores can produce identical predictions across panels. Inclusion frequency alone does not establish biomarker value.", ""]
    for path in sorted(run.glob("*/metrics.json")):
        result = json.loads(path.read_text())
        primary = "auroc" if result["dataset"] == "tsst" else "mae"
        lines += [f"## {result['dataset']} / {result['model']}", "",
                  f"{result['subjects']} participants; {result['observations']} observations. {result['outer_folds']} outer / {result['inner_folds']} inner folds; seed {result['seed']}.", "",
                  f"| Panel | {primary.upper()} | Conditional 95% interval | Improvement vs cortisol | Paired interval |", "|---|---:|---|---:|---|"]
        for name, score in result["results"].items():
            lo, hi = score[f"{primary}_ci95"]
            dlo, dhi = score["improvement_vs_cortisol_ci95"]
            lines.append(f"| {name} | {score[primary]:.3f} | [{lo:.3f}, {hi:.3f}] | {score['improvement_vs_cortisol']:+.3f} | [{dlo:+.3f}, {dhi:+.3f}] |")
        lines += ["", "Positive improvement means higher AUROC or lower MAE. Panel identities are selected inside each outer training set, not on held-out people.", ""]
    (output / "INITIAL_RESULTS.md").write_text("\n".join(lines))
