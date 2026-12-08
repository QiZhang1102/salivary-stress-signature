#!/usr/bin/env python3
"""Audit and reanalyse public paired SkinUp measurements; never train on fake labels.

Only aggregate summaries and figures are exported. Participant values stay in data/.
The workbook is read without modification; its cached formulas are checked against
calculations from the four raw measurements per participant.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import tempfile
import urllib.request
from zoneinfo import ZoneInfo

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "skin-round2-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from scipy import stats
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
FILENAME = "42003_2026_10006_MOESM8_ESM.xlsx"
SOURCE_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs42003-026-10006-4/"
    f"MediaObjects/{FILENAME}"
)
PAPER_URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC13247230/"
SOURCE_SHA256 = "faf9d17616522af3a98b355d884724bf37467399094b6613bb1c38afe6bbc0e8"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".download")
        try:
            request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "salivary-stress-signature/round2"})
            with urllib.request.urlopen(request, timeout=60) as response:
                tmp.write_bytes(response.read())
            if digest(tmp) != SOURCE_SHA256:
                raise ValueError("Source bytes changed or download is not the audited workbook; inspect upstream version")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    if digest(path) != SOURCE_SHA256:
        raise ValueError("Workbook checksum differs from the audited public version; do not silently reuse it")


def paired_changes(frame: pd.DataFrame) -> pd.DataFrame:
    """Map measured left/right sides to active/vehicle using explicit panel labels."""
    required = ["before_left", "before_right", "after_left", "after_right"]
    if frame.subject.duplicated().any():
        raise ValueError("Duplicate participant IDs: pairing is ambiguous")
    if not frame.active_side.isin(["left", "right"]).all():
        raise ValueError("Unknown treatment-side allocation")
    if not np.isfinite(frame[required].to_numpy(dtype=float)).all():
        raise ValueError("Missing/nonfinite raw measurement; no implicit imputation")
    out = frame.copy()
    left = out.active_side.eq("left")
    for when in ["before", "after"]:
        out[f"{when}_active"] = np.where(left, out[f"{when}_left"], out[f"{when}_right"])
        out[f"{when}_vehicle"] = np.where(left, out[f"{when}_right"], out[f"{when}_left"])
    out["delta_active"] = out.after_active - out.before_active
    out["delta_vehicle"] = out.after_vehicle - out.before_vehicle
    out["paired_difference"] = out.delta_active - out.delta_vehicle
    return out


def read_workbook(path: Path) -> tuple[pd.DataFrame, dict]:
    book = openpyxl.load_workbook(path, data_only=True)
    formulas = openpyxl.load_workbook(path, data_only=False)
    try:
        if book.sheetnames != ["Sheet1"]:
            raise ValueError("Unexpected workbook sheets")
        s = book["Sheet1"]
        records, cached_deltas = [], []
        for id_col, side, delta_cols in [(1, "left", (7, 8)), (10, "right", (16, 17))]:
            for row in range(8, s.max_row + 1):
                sid = s.cell(row, id_col).value
                if sid is None:
                    continue
                if not isinstance(sid, (int, float)):
                    raise ValueError("Unexpected nonnumeric subject identifier in source panel")
                vals = [s.cell(row, id_col + j).value for j in range(1, 5)]
                records.append(dict(zip(
                    ["subject", "active_side", "before_left", "before_right", "after_left", "after_right"],
                    [str(int(sid)), side, *vals], strict=True,
                )))
                cached_deltas.append([s.cell(row, c).value for c in delta_cols])
        frame = paired_changes(pd.DataFrame(records))
        counts = frame.active_side.value_counts().to_dict()
        if len(frame) != 61 or counts != {"left": 31, "right": 30}:
            raise ValueError("Unexpected participant/panel counts; review source version")
        recomputed_lr = np.column_stack([
            frame.after_left - frame.before_left, frame.after_right - frame.before_right,
        ])
        cached_deltas = np.asarray(cached_deltas, dtype=float)
        statistical_block = np.array([[s.cell(r, 19).value, s.cell(r, 20).value] for r in range(8, 69)], dtype=float)
        recomputed_av = frame[["delta_active", "delta_vehicle"]].to_numpy()
        delta_error = float(np.max(np.abs(cached_deltas - recomputed_lr)))
        block_error = float(np.max(np.abs(statistical_block - recomputed_av)))
        source_p = float(s["S70"].value)
        calculated_p = float(stats.ttest_rel(frame.delta_active, frame.delta_vehicle).pvalue)
        if max(delta_error, block_error, abs(source_p - calculated_p)) > 1e-10:
            raise ValueError("Raw measurements disagree with cached/statistical workbook values")
        audit = {
            "sheet": "Sheet1", "worksheet_extent": "A1:U70",
            "raw_ranges": ["A8:E38", "J8:N37"],
            "statistical_block": "S8:T68", "source_p_cell": "S70",
            "participants": len(frame), "unique_participant_ids": int(frame.subject.nunique()),
            "raw_measurements": int(frame.shape[0] * 4), "missing_raw_measurements": 0,
            "allocation_counts": counts, "duplicate_participant_ids": 0,
            "id_is_age": False, "individual_ages_available": False,
            "unit": "SkinUp arbitrary units; not absolute water percentage",
            "source_formula_count": sum(c.data_type == "f" for row in formulas.active for c in row),
            "max_cached_delta_absolute_error": delta_error,
            "max_statistical_block_absolute_error": block_error,
            "source_paired_t_pvalue": source_p,
            "recomputed_paired_t_pvalue": calculated_p,
            "warnings": [
                "A2 caption says left/right n=16/17; actual raw panels contain 31/30, total 61.",
                "A2 calls allocation random; article Methods describes a systematic age-parity allocation.",
                "Workbook uses placebo; article calls the comparator vehicle. Analysis labels it vehicle.",
                "Supplementary Data 5 workbook title says Supplementary Table 1; identify by file/hash.",
                "IDs are not ages; no age subgroup reconstruction is justified by this workbook.",
            ],
            "target_sensor_data_available": {
                "within_person_before_after_skinup": True,
                "frequency_resolved_raw_impedance": False, "paired_corneometer": False,
                "mask_residue_pressure_temperature_labels": False, "electrode_batch": False,
            },
        }
        return frame, audit
    finally:
        book.close()
        formulas.close()


def bootstrap_summary(values: np.ndarray, n_boot: int, seed: int) -> dict:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Bootstrap requires at least two finite independent participant summaries")
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(n_boot, len(values)))]
    return {
        "mean": float(np.mean(values)),
        "ci95": np.quantile(draws.mean(axis=1), [.025, .975]).tolist(),
        "median": float(np.median(values)),
        "median_ci95": np.quantile(np.median(draws, axis=1), [.025, .975]).tolist(),
        "trimmed_mean_20pct": float(stats.trim_mean(values, .2)),
        "trimmed_mean_20pct_ci95": np.quantile(stats.trim_mean(draws, .2, axis=1), [.025, .975]).tolist(),
    }


def sign_flip_test(values: np.ndarray, n_permutations: int, seed: int) -> tuple[dict, np.ndarray]:
    """Monte Carlo symmetric-null sensitivity, not a design-based randomization test."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Sign-flip test requires a finite one-dimensional array")
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations)
    for start in range(0, n_permutations, 5000):
        size = min(5000, n_permutations - start)
        signs = rng.choice([-1, 1], size=(size, len(values)))
        null[start:start + size] = (signs * values).mean(axis=1)
    observed = float(values.mean())
    exceed = int(np.sum(np.abs(null) >= abs(observed) - 1e-12))
    pvalue = (exceed + 1) / (n_permutations + 1)
    return {
        "observed_mean": observed, "two_sided_pvalue": pvalue,
        "n_permutations": n_permutations, "extreme_draws": exceed,
        "monte_carlo_se": float(np.sqrt(pvalue * (1-pvalue) / n_permutations)),
        "assumption": "independent paired differences with sign exchangeability/symmetric null; allocation was not documented as random",
    }, null


def analyse(frame: pd.DataFrame, n_boot: int, n_perm: int, seed: int) -> tuple[dict, np.ndarray]:
    d = frame.paired_difference.to_numpy()
    boot = bootstrap_summary(d, n_boot, seed)
    t = stats.ttest_1samp(d, 0)
    tci = stats.t.interval(.95, len(d)-1, loc=d.mean(), scale=stats.sem(d))
    perm, null = sign_flip_test(d, n_perm, seed + 1)
    basic = {}
    for i, col in enumerate(["before_active", "after_active", "before_vehicle", "after_vehicle", "delta_active", "delta_vehicle"]):
        result = bootstrap_summary(frame[col].to_numpy(), n_boot, seed + 10 + i)
        basic[col] = {"mean": result["mean"], "ci95": result["ci95"], "sd": float(frame[col].std())}
    baseline_diff = (frame.before_active - frame.before_vehicle).to_numpy()
    post_diff = (frame.after_active - frame.after_vehicle).to_numpy()
    adjusted = sm.OLS(post_diff, sm.add_constant(baseline_diff)).fit(cov_type="HC3")
    side = {}
    for i, name in enumerate(["left", "right"]):
        subset = frame.loc[frame.active_side == name, "paired_difference"].to_numpy()
        b = bootstrap_summary(subset, n_boot, seed + 100 + i)
        side[name] = {"n": len(subset), "mean": b["mean"], "ci95": b["ci95"]}
    loo = (d.sum() - d) / (len(d) - 1)
    metrics = {
        "status": "public-paired-treatment-analysis-complete; target-sensor-validation-not-supported",
        "n_participants": len(frame), "endpoint": "(after-before) active minus (after-before) vehicle",
        "units": "SkinUp arbitrary units", "seed": seed,
        "bootstrap_replicates": n_boot, "bootstrap_unit": "participant; complete active/vehicle pair retained",
        "primary": {
            "mean_difference": float(d.mean()), "sd_difference": float(np.std(d, ddof=1)),
            "paired_t_ci95": [float(v) for v in tci], "paired_t_statistic": float(t.statistic),
            "paired_t_pvalue": float(t.pvalue), "paired_t_df": len(d)-1,
            "participant_bootstrap_ci95": boot["ci95"], "standardized_paired_effect_dz": float(d.mean()/np.std(d, ddof=1)),
        },
        "measurement_summaries": basic,
        "sensitivity": {
            "sign_flip": perm, "wilcoxon_two_sided_pvalue": float(stats.wilcoxon(d).pvalue),
            "median_difference": boot["median"], "median_bootstrap_ci95": boot["median_ci95"],
            "trimmed_mean_20pct": boot["trimmed_mean_20pct"], "trimmed_mean_20pct_bootstrap_ci95": boot["trimmed_mean_20pct_ci95"],
            "baseline_difference_mean": float(baseline_diff.mean()), "post_difference_mean": float(post_diff.mean()),
            "baseline_adjusted_post_difference": {
                "model": "post active-minus-vehicle = intercept + slope*(baseline active-minus-vehicle); HC3 covariance",
                "estimand": "expected post difference at zero baseline difference; exploratory, distinct from change-score estimand",
                "estimate": float(adjusted.params[0]), "ci95": adjusted.conf_int()[0].tolist(),
                "pvalue": float(adjusted.pvalues[0]), "baseline_slope": float(adjusted.params[1]),
            },
            "allocation_side": side,
            "leave_one_participant_out_mean_range": [float(loo.min()), float(loo.max())],
            "positive_difference_count": int(np.sum(d > 1e-10)),
            "negative_difference_count": int(np.sum(d < -1e-10)),
            "zero_difference_count": int(np.sum(np.abs(d) <= 1e-10)),
        },
        "interpretation": "The estimated incremental change is uncertain; no reliable superiority or sensor performance demonstrated.",
        "analysis_design": "Exploratory reanalysis after viewing the published results; not preregistered. Sensitivities unadjusted for multiplicity.",
    }
    return metrics, null


def figures(metrics: dict, null: np.ndarray, output: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 200})
    colors = {"active": "#236B8E", "vehicle": "#D48A36", "effect": "#75539B"}
    m = metrics["measurement_summaries"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for name, label, offset in [("active", "Bioester", -.035), ("vehicle", "Vehicle", .035)]:
        vals = np.array([m[f"before_{name}"]["mean"], m[f"after_{name}"]["mean"]])
        ci = np.array([m[f"before_{name}"]["ci95"], m[f"after_{name}"]["ci95"]])
        ax[0].errorbar(np.array([0,1])+offset, vals, yerr=np.vstack([vals-ci[:,0],ci[:,1]-vals]),
                       fmt="o-", capsize=4, color=colors[name], label=label)
    ax[0].set(xticks=[0,1], xticklabels=["Before", "After 30 days"], ylabel="SkinUp hydration (arbitrary units)",
              title="Raw scale: paired cohort means")
    ax[0].legend(frameon=False)
    p = metrics["primary"]
    rows = [("Bioester change", m["delta_active"]["mean"], m["delta_active"]["ci95"], colors["active"]),
            ("Vehicle change", m["delta_vehicle"]["mean"], m["delta_vehicle"]["ci95"], colors["vehicle"]),
            ("Incremental change\nBioester − vehicle", p["mean_difference"], p["participant_bootstrap_ci95"], colors["effect"])]
    for y, (label, val, ci, color) in enumerate(rows):
        ax[1].errorbar(val, y, xerr=[[val-ci[0]],[ci[1]-val]], fmt="o", capsize=4, color=color)
    ax[1].axvline(0,color="#888888",lw=1,ls="--")
    ax[1].set(yticks=range(3), yticklabels=[r[0] for r in rows], xlabel="Change (arbitrary units)", title="Within-participant comparison")
    ax[1].invert_yaxis()
    fig.suptitle("Public skin hydration reanalysis | 61 paired participants", fontsize=14)
    fig.supxlabel("Points: means. Bars: 95% participant bootstrap intervals. No raw impedance spectra supplied.", fontsize=10)
    fig.savefig(output / "hydration_effect.png")
    plt.close(fig)

    s = metrics["sensitivity"]
    adjusted = s["baseline_adjusted_post_difference"]
    rows = [
        ("Mean incremental change",p["mean_difference"],p["participant_bootstrap_ci95"]),
        ("20% trimmed mean",s["trimmed_mean_20pct"],s["trimmed_mean_20pct_bootstrap_ci95"]),
        ("Median incremental change",s["median_difference"],s["median_bootstrap_ci95"]),
        ("Bioester on left (n=31)",s["allocation_side"]["left"]["mean"],s["allocation_side"]["left"]["ci95"]),
        ("Bioester on right (n=30)",s["allocation_side"]["right"]["mean"],s["allocation_side"]["right"]["ci95"]),
        ("Baseline-adjusted post difference*",adjusted["estimate"],adjusted["ci95"]),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 5), layout="constrained")
    for y, (label, val, ci) in enumerate(rows):
        ax.errorbar(val, y, xerr=[[val-ci[0]],[ci[1]-val]], fmt="o", color=colors["effect"], capsize=4)
    ax.axvline(0, color="#888888",lw=1,ls="--")
    ax.set(yticks=range(len(rows)),yticklabels=[r[0] for r in rows], xlabel="Estimate and 95% interval (arbitrary units)",
           title="Sensitivity analyses remain inconclusive")
    ax.invert_yaxis()
    fig.supxlabel("*Different estimand: post difference at equal baseline (OLS, HC3 CI).\nOther intervals: participant bootstrap. Exploratory; no multiple-testing adjustment.", fontsize=10)
    fig.savefig(output / "sensitivity.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.hist(null, bins=55, color="#B8C9D4", edgecolor="white", linewidth=.4)
    for i, obs in enumerate([p["mean_difference"],-p["mean_difference"]]):
        ax.axvline(obs, color=colors["effect"], lw=1.7, ls="--",
                   label=f"Observed magnitude: ±{p['mean_difference']:.3f}" if i == 0 else None)
    ax.legend(frameon=False, fontsize=10)
    ax.set(xlabel="Mean incremental change under sign flips (arbitrary units)",ylabel="Monte Carlo draws",
           title=f"Paired sign-flip sensitivity | two-sided p = {s['sign_flip']['two_sided_pvalue']:.3f}")
    fig.supxlabel("Assumes sign exchangeability / symmetric paired differences.\nThis is not a design-based randomization test; allocation descriptions disagree.", fontsize=10)
    fig.savefig(output / "sign_flip_null.png")
    plt.close(fig)


def write_report(m: dict, audit: dict, output: Path) -> None:
    p,s = m["primary"],m["sensitivity"]
    c = p["participant_bootstrap_ci95"]
    a = s["baseline_adjusted_post_difference"]
    analysis_date = datetime.now(ZoneInfo("America/Los_Angeles")).date().isoformat()
    text = f"""# 皮肤水合：第二轮公开数据验证

执行日期：{analysis_date}（America/Los_Angeles）。**61 人的公开配对读数已完成复算。增量水合变化估计为 {p['mean_difference']:.3f} 单位，95% 按人 bootstrap 区间 [{c[0]:.3f}, {c[1]:.3f}]，尚不能确认 bioester 优于 vehicle。** 这批数据支持处理前后比较，不包含目标柔性传感器的输入，因而不构成面膜传感器验证。

## 数据及审计

来源：[Camillo-Andrade et al., Communications Biology 2026](https://doi.org/10.1038/s42003-026-10006-4)，[Supplementary Data 5 原始文件]({SOURCE_URL})。论文为 CC BY 4.0；本仓库只保存重算后的聚合结果和代码，原工作簿由下载脚本从原站取得并保持不变。

- `Sheet1!A8:E38`：31 位 bioester 在左侧的受试者；`J8:N37`：30 位在右侧的受试者。共 61 个独立 ID、244 个原始读数、无缺失或重复 ID。
- 同一人两前臂、处理前后配对。数据为 SkinUp 仪器任意单位，不是绝对含水百分比；论文描述为 30 天处理，样本限女性、20–80 岁。原表不含年龄列，ID 不能当年龄。
- 两块原始数据重算的变化与缓存 Δ、`S8:T68` 统计区完全一致；`S70` 的配对 t 检验也被独立重现。
- **说明文字有矛盾：** A2 写两组 16/17 人，实际为 31/30；A2 写随机分配，而正文 Methods 写按年龄奇偶系统分配。我们保留表中明确的左右处理映射，不把它当作已证实随机试验。
- 没有原始多频阻抗、同次 Corneometer、面膜残留／压力／温度标签或电极批次。因此无法训练或评估拟议的抗干扰水合预测器；也不能借用论文引用的另一项 SkinUp–Corneometer 验证作为本队列的配对真值。

完整审计见 [data_audit.json](data_audit.json)，来源哈希、软件版本和分析参数见 [provenance.json](provenance.json)。

## 实际结果

主要终点为每人的 `(after−before) bioester − (after−before) vehicle`。受试者是独立分析单位，四个读数保持完整配对；没有把 244 个读数当作 244 个独立样本。

| 估计 | 结果 |
|---|---|
| Bioester 平均变化 | {m['measurement_summaries']['delta_active']['mean']:.3f} 单位 |
| Vehicle 平均变化 | {m['measurement_summaries']['delta_vehicle']['mean']:.3f} 单位 |
| 主要配对增量 | {p['mean_difference']:.3f} 单位 |
| 配对 t 的 95% 区间 | [{p['paired_t_ci95'][0]:.3f}, {p['paired_t_ci95'][1]:.3f}] |
| 配对 t 检验 | t({p['paired_t_df']})={p['paired_t_statistic']:.3f}，双侧 p={p['paired_t_pvalue']:.5f} |
| 按人 bootstrap 95% 区间 | [{c[0]:.3f}, {c[1]:.3f}]，{m['bootstrap_replicates']:,} 次 |
| 对称性假设下 sign-flip 敏感性 | 双侧 p={s['sign_flip']['two_sided_pvalue']:.4f}，{s['sign_flip']['n_permutations']:,} 次；Monte Carlo SE={s['sign_flip']['monte_carlo_se']:.4f} |
| 中位配对差 | {s['median_difference']:.3f} 单位 |
| Wilcoxon signed-rank | 双侧 p={s['wilcoxon_two_sided_pvalue']:.4f} |
| 左／右处理分组的平均配对差 | {s['allocation_side']['left']['mean']:.3f} / {s['allocation_side']['right']['mean']:.3f} 单位 |
| 每次删去一人的平均差范围 | [{s['leave_one_participant_out_mean_range'][0]:.3f}, {s['leave_one_participant_out_mean_range'][1]:.3f}] |

原论文的均值和 p≈0.17 可以重现。论文还以相对变化比例描述优势；我们优先呈现单位差和区间，因为较小的 vehicle 平均变化会放大百分比，而且不能改变区间跨零这一事实。当前结果不是证明无效，也不足以确认具有可靠增量效用。

![公开配对数据的均值和增量](hydration_effect.png)

## 稳健性与解释边界

基线 active−vehicle 平均差为 {s['baseline_difference_mean']:.3f}，处理后为 {s['post_difference_mean']:.3f}。探索性模型 `post 差 ~ 截距 + baseline 差` 得到基线相等时预期 post 差 {a['estimate']:.3f}，HC3 95% 区间 [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}]。它回答的是不同于变化分数的问题；不能挑选其中更好的结果作为结论。该敏感性提示基线差异对变化分数的解释有影响，现有数据仍无法排除回归均值或分配相关偏差。

20% trimmed mean、中位数、分配侧别和基线调整均作为探索性敏感性；未经多重性校正。sign-flip 需要配对差在零假设下可交换符号／对称，**不能称为由本研究随机分配保证的 exact randomization test**。样本来自一个研究，外推到面部、面膜覆盖期、其他设备或人群均未验证。

![稳健性和分配侧别分析](sensitivity.png)

![符号翻转零分布](sign_flip_null.png)

## 对本项目的决策

本轮已经完成可获得公开水合表的独立审计、配对统计与图表。没有适当输入和参考标签，所以没有用照片、年龄或处理时间虚构传感器预测任务；也没有用模拟分数替代人体结果。

下一阶段继续条件是获得同人、同位置／明确时间差的“多频原始信号＋参考水合＋表面液体／压力／温度＋电极批次”配对数据。可先做标准化前后测量与台架干扰分离，再评估覆盖期间连续监测。当前证据不支持宣称面膜有效、闭环护肤有效或目标传感器已经达到某准确率。

## 复现

在仓库根目录、安装项目依赖后运行：

```bash
python scripts/skin_round2.py
pytest -q tests/test_skin_round2.py
```

默认 seed={m['seed']}，bootstrap={m['bootstrap_replicates']:,}，sign-flip={s['sign_flip']['n_permutations']:,}。脚本自动下载或校验原文件、拒绝未知哈希，并导出聚合结果。运行 `python scripts/skin_round2.py --help` 查看参数。逐人数据留在被 Git 忽略的 `data/skin_round2/`。

本分析在阅读论文结果后开展，不是预注册或独立采集的重复实验；是公开数据的独立计算复核。
"""
    (output / "RESULTS.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/skin_round2" / FILENAME)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/round2/skin")
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--permutations", type=int, default=100000)
    args = parser.parse_args()
    if args.bootstrap < 100 or args.permutations < 100:
        parser.error("Use at least 100 bootstrap/sign-flip replicates")
    fetch(args.data)
    frame, audit = read_workbook(args.data)
    metrics, null = analyse(frame, args.bootstrap, args.permutations, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(), "source": PAPER_URL,
        "download_url": SOURCE_URL, "source_filename": FILENAME, "source_sha256": digest(args.data),
        "source_bytes": args.data.stat().st_size,
        "source_license": "Article CC BY 4.0; supplementary workbook linked by the article",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "script_sha256": digest(Path(__file__)), "python": platform.python_version(),
        "packages": {name: version(name) for name in ["numpy", "pandas", "scipy", "statsmodels", "matplotlib", "openpyxl"]},
        "seed": args.seed, "bootstrap": args.bootstrap, "sign_flip_permutations": args.permutations,
        "raw_workbook_modified": False, "export_contains_individual_records": False,
        "download_note": "PMC binary endpoint returned a preparation HTML page; the audited workbook was obtained from the publisher's official static-content.springer.com endpoint.",
    }
    for name, obj in [("metrics.json", metrics), ("data_audit.json", audit), ("provenance.json", provenance)]:
        (args.output / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    figures(metrics, null, args.output)
    write_report(metrics, audit, args.output)
    print(json.dumps({"participants": len(frame), "primary": metrics["primary"], "output": str(args.output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
