# 第二轮公开数据验证：三方向结果

执行日期：2026-12-07（America/Los_Angeles）。三个方向并行开展；本轮完成实际公开数据计算，包含 3 份结果报告、10 张图、可复现脚本及来源／软件版本记录。未采集新人体数据，未执行产品或临床工作流验证。

## 结果与项目决策

| 方向 | 数据和验证 | 实际结果 | 可支持的决策 |
|---|---|---|---|
| [01A 唾液](saliva/RESULTS.md) | TSST 144 人／42 日期：5 次按人和按日期嵌套验证；TSST、81 人 Academic4 各 99 次全流程置换；371 人 MAST 冻结迁移 | TSST 按日期 cortisol→双指标的 AUROC 五次均值 0.587→0.620；主种子增益区间 [-0.060, 0.068]。Academic4 全四项平均 MAE 9.752，训练均值基线 9.720。MAST cortisol 分支 AUROC 0.720，条件 95% 区间 [0.674, 0.765] | 多指标增量仍不稳健；cortisol 的跨任务信号值得保留，但不能外推为多指标或日常压力诊断验证 |
| [呼吸暂停](sleep/RESULTS.md) | UCDDB 全 25 人、173.36 小时，75 个文件校验；25 折留一人事件窗口模型、质量规则审计及时间移位负对照 | SpO2+Pulse→增加气流／胸腹努力，AUROC 0.800→0.849；配对增益约 0.050，条件区间 [0.025, 0.076]。质量规则标记 1.665% 完整窗口，并与 1.946% 的事件秒重叠 | 可继续发展复核提示原型；已有事件窗口识别证据，尚无真实质量标签或减少失败采集的证据 |
| [皮肤水合](skin/RESULTS.md) | 61 人、244 个配对前后读数；20,000 次按人 bootstrap、100,000 次 sign-flip 敏感性 | Bioester−vehicle 的变化差 0.595 SkinUp 单位，95% bootstrap 区间 [-0.200, 1.454]，配对 t 检验 p=0.171 | 公开表可复算，但未确立可靠增益；缺少目标器件原始频谱、参考水合和干扰标签，不能训练抗干扰传感模型 |

三个任务的终点和指标不同，不按 AUROC／效应量横向排名。模型性能的置信区间基于固定已拟合模型的留出预测，不包含完整重训不确定性；重复拆分共享同一数据。水合 sign-flip 依赖对称／符号交换假设，并非已验证随机分配保证的试验检验。

## 唾液验证

关键新增控制是**按实验日期隔离**：同一天只有一种条件，按人拆分可能共享会话／批次。按日期后结果下降；完整轨迹和去除人口学变量时，双指标增益接近零。MAST 原始和重编码文件分组一致，论文人数差异仍未解释；迁移报告同时给出原始精度、检测灵敏度和所有单标签更改情景的敏感性。

![TSST 按人和按日期的重复验证](saliva/tsst_split_stability.png)

更多图：[阶段与敏感性](saliva/tsst_phase_sensitivity.png)、[全流程置换](saliva/permutation_checks.png)、[四指标与迁移](saliva/academic_and_transfer.png)。

## 呼吸暂停验证

模型预测的是**60 秒窗口中是否与确证 apnea/hypopnea 至少重叠 10 秒**。原始 POSSIBLE / PB 标注窗口从主分析排除；负对照同时平移标签及已知／未知掩码。该模型使用回顾性整段特征，不能解释为提前预测、整夜 AHI 或临床诊断性能。

![按人留出的事件窗口模型](sleep/event_model_validation.png)

更多图：[质量规则与事件重叠、合成软件测试](sleep/quality_and_event_retention.png)、[校准与时间移位负对照](sleep/calibration_and_negative_control.png)。真实质量标签缺失，因此人工复核比例、误放行及重测收益仍须实际 HSAT 数据验证。

## 皮肤水合验证

主要比较保持同人的两侧与前后配对。原表人数说明及处理分配描述存在矛盾，实际数据与已发表均值／配对检验可复现。基线调整、稳健均值、中位数和左右分组分析仍未确立增量。

![61 人公开水合数据的配对效应](skin/hydration_effect.png)

更多图：[稳健性和基线调整](skin/sensitivity.png)、[符号翻转敏感性](skin/sign_flip_null.png)。这里使用的是前臂 30 天处理读数，未验证面部面膜覆盖期间的连续测量。

## 复现与文件

从仓库根目录，在已安装依赖的环境运行：

```bash
python -m pip install -e '.[dev,sleep]'
python scripts/run_round2.py
pytest -q
```

并行入口会准备唾液数据、校验／下载睡眠与水合来源；一个任务失败仍完成其他独立任务，最终返回非零状态。日志及退出状态位于 `runs/round2/orchestration/`。可使用 `--tracks saliva`、`--tracks sleep skin` 或 `--serial`。

逐项执行同样的完整分析：

```bash
saliva fetch
saliva prepare
python scripts/saliva_round2.py --permutations 99 --seed-count 5
python scripts/sleep_round2.py --fetch --bootstrap 1000 --permutations 20
python scripts/skin_round2.py --bootstrap 20000 --permutations 100000
```

固定环境见仓库根目录 `requirements-round2-lock.txt`。UCDDB 下载约 750 MB；各脚本拒绝来源哈希不一致的数据。首轮代码及结果保留在 `src/salivary_stress/` 和 `reports/initial/`，本轮代码在 `scripts/`。

每条路线目录包含 `metrics.json`、`provenance.json`、`RESULTS.md` 与 PNG；睡眠另有 `source_audit.json`，水合另有 `data_audit.json`。来源、许可、参数和软件版本在各报告及 provenance 中。原始文件、逐人／逐夜特征和预测不随 GitHub 代码分发。

## 后续实验所缺的数据

- 唾液：同人多指标重复采样、精确采样时间、流率和 assay 批次／质控；现有迁移不能验证 sAA 或完整 panel。
- 呼吸暂停：真实 HSAT 的逐通道故障标注、设备原有质量输出、专家裁决和最终检查流程；当前规则不能替代这些标签。
- 水合：同人原始多频信号、配对参考仪器、液体／压力／温度标签及电极批次；公开处理表无法补齐。

这些是下一阶段的数据需求，不是本轮已经实现的结果。市场、funding 和后续台架／人体方案见[三方向规划](../../docs/portfolio/README.md)。
