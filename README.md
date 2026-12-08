# 公开数据验证｜唾液、呼吸暂停与皮肤水合

三个方向的第二轮计算已完成，包含可复现脚本、数据审计、聚合结果和 **10 张图**。完整结论见[第二轮结果总览](reports/round2/README.md)。

**讨论入口：[三方向市场竞品 × stand out × 实验规划对照表](docs/portfolio/DISCUSSION_MATRIX.md)。** 横向对比现有产品、首版客户与交付、已有证据、分阶段实验、关键对照和继续／停止条件。

**下一轮建议：呼吸暂停 > 01A 唾液 > 皮肤水合，研究工时暂按 50% / 35% / 15% 分配。** 依据是现有证据、数据可得性和下一步验证成本；不同任务的分数不横向比较。[优先级、具体数据入口、模型改进、6 周实验与继续／停止条件](docs/portfolio/NEXT_ROUND_PLAN.md)已更新。新计划尚未执行，当前仍先做公开数据计算。

| 方向 | 本轮实证 | 主要结果 |
|---|---|---|
| [01A 唾液](reports/round2/saliva/RESULTS.md) | TSST / Academic4 重复嵌套验证、整块置换、冻结 TSST→MAST 迁移 | 按日期留出双指标 AUROC 五次均值 0.620，增益不稳健；cortisol 分支在 MAST 的探索性迁移 AUROC 0.720 |
| [呼吸暂停](reports/round2/sleep/RESULTS.md) | 完整 UCDDB 25 人、173.36 小时；按人留出事件窗口模型与质量规则审计 | 多通道事件模型 AUROC 0.849；质量规则触及真实事件，不能作为自动删段依据 |
| [皮肤水合](reports/round2/skin/RESULTS.md) | 61 人公开配对读数、稳健性与分配说明审计 | 增量变化 0.595 仪器单位，95% 按人 bootstrap 区间 [-0.200, 1.454]；尚不能确认优于 vehicle |

这些结果分别回答实验压力条件判别、呼吸事件窗口判别和配对水合变化；它们不是日常压力诊断、真实 HSAT 质控准确率或面膜传感器准确率。

## 并行复现第二轮

Python 3.12，在仓库根目录运行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,sleep]'
python scripts/run_round2.py
pytest -q
```

统一入口并行运行三个方向，记录各自退出状态与日志；一个方向失败不取消其余方向。原始睡眠文件约 750 MB，首次运行需要网络。原始／逐人数据和预测保留在被 Git 忽略的 `data/`、`runs/`，GitHub 只包含代码、来源信息、汇总与图。

固定复现环境用 `python -m pip install -r requirements-round2-lock.txt`，再执行 `python -m pip install --no-deps -e .`。单独运行方式、参数和计算边界见[第二轮报告](reports/round2/README.md)。

## 01A 既有计算模块

用公开数据检验：**经过个体基线校正，精简的唾液指标组合，能否在未见过的受试者上提供超出 cortisol-only 的预测价值？**

项目包含可运行的数据下载、数据质量审计、纵向分析、嵌套交叉验证与指标组合筛选。研究结论以实际结果为准，不预设“多指标一定更好”。

## 三个方向的项目规划

新增[市场、差异化、funding 与实验规划总览](docs/portfolio/README.md)，覆盖：

- [01A 唾液多标志物发现](docs/portfolio/01A_SALIVA.md)：已有计算结果、竞品、候选组合与后续验证。
- [呼吸暂停家庭检测](docs/portfolio/02_SLEEP_APNEA.md)：质量评估、公开睡眠数据、模型与临床工作流试点。
- [皮肤水合面膜](docs/portfolio/03_SKIN_HYDRATION.md)：参考仪器、干扰区分、柔性测量与配对实验。
- [当前资助公告与方向匹配](docs/portfolio/FUNDING.md)：NIH R03 / R21 / SBIR / STTR、NSF SBIR、BPI U01。

三条路线均已有第二轮公开数据分析；临床工作流、真实故障质控和目标柔性器件验证仍需后续数据。市场与资助来源核查日期为 2026-12-07。

## 01A 初始实验与迁移进展

| 实验 | 数据 | 主要问题 | 当前实现 |
|---|---|---|---|
| 急性压力反应 | TSST，144 人、7 次采样、cortisol+sAA | 同一采样阶段，唾液特征能否区分压力任务与对照条件？加入 sAA 是否有增量？ | Elastic Net 逻辑回归、浅层 XGBoost、按人拆分的嵌套验证；混合效应轨迹分析 |
| 多指标组合 | 学业压力，81 人、cortisol/IL-1β/CRP/IgA | 哪个精简组合对连续 SISCO 压力评分有样本外预测价值？ | Elastic Net 回归、浅层 XGBoost；在内层验证中选择 1/2/3 项组合，与全 4 项比较 |
| 跨场景验证 | MAST，371 人、5 次 cortisol 采样 | cortisol 分支的跨任务迁移 | 第二轮已完成原始／重编码核对与探索性冻结迁移；论文分组人数差异仍保留 |

数据集分开分析。四指标数据为横断面研究，不能据此证明急性恢复动力学；MAST 不能验证一个四指标模型。TSST 标签代表实验条件，不是日常压力或疾病诊断。

## 复现 01A 首轮

需要 Python 3.11–3.12；推荐 3.12。以下命令在仓库根目录运行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
saliva fetch
saliva prepare
pytest -q
saliva benchmark --dataset tsst
saliva benchmark --dataset academic4
saliva mixed
saliva report
```

复现首次运行的依赖版本，可先执行 `python -m pip install -r requirements-lock.txt`，再执行 `python -m pip install --no-deps -e .`。锁文件记录初次验证环境；跨操作系统的浮点结果可能存在细微差别。

可选 XGBoost：

```bash
python -m pip install -e '.[xgb]'
saliva benchmark --dataset tsst --model xgboost
saliva benchmark --dataset academic4 --model xgboost
saliva report
```

macOS 的 XGBoost 需要 OpenMP runtime；若提示 `libomp.dylib` 缺失，按 XGBoost 安装说明配置 OpenMP。Elastic Net 和混合效应分析不依赖 XGBoost。

默认使用 5 折外层、3 折内层交叉验证与 1,000 次按受试者重采样，随机种子为 `20261207`。首次运行需要下载约 5 MB 原始工作簿。源文件以 SHA-256 校验；上游更改时程序停止，需先审查版本再更新清单。

## 首轮结果归档

首次运行：TSST 的 Elastic Net 双指标 AUROC 为 **0.656**，cortisol-only 为 **0.631**；差值约 **+0.025**，条件 bootstrap 95% 区间约 **[-0.005, +0.058]**，尚不足以证明稳定增益。81 人四指标数据的 Elastic Net 样本外 R² 约为 **-0.007**，未显示可靠预测能力。本轮浅层 XGBoost 的结果更弱。

- [首次真实数据结果](reports/initial/INITIAL_RESULTS.md)：模型表现、条件 bootstrap 区间和相对 cortisol 的增益。
- `reports/initial/tsst_trajectories.png`：两种指标的时间轨迹。
- `reports/initial/model_comparison.png`：留出受试者上的模型比较。
- `reports/initial/panel_size_performance.png`：指标数量与预测误差。
- `reports/initial/selection_stability.png`：候选组合的折间纳入频率；被纳入的指标系数仍可能被正则化为零。
- `data/processed/audit.json`：样本数量、缺失值、源文件摘要。
- `runs/initial/`：逐折参数、选择的指标、按人的拆分与 out-of-fold 预测；本地保留，默认不提交 Git。

模型选取、插补与标准化都在训练折内进行。指标组合的预测表现来自外层未参与选择的人。置信区间对已有的外层预测按人重采样，**不包含重新训练产生的不确定性**。所有模型和组合比较均为探索性分析。

## 数据与方法

| 数据 | 原始来源 | 研究论文 |
|---|---|---|
| TSST | [OSF 6mvq7](https://osf.io/6mvq7/) | [Nitsch et al., 2021](https://doi.org/10.1016/j.dib.2021.107245) |
| Academic four-marker | [Figshare dataset](https://plos.figshare.com/articles/dataset/_p_Analyzed_data_p_/31105899) | [Castillo-Klagges et al., 2026](https://doi.org/10.1371/journal.pone.0340316) |
| MAST | [OSF jbecx](https://osf.io/jbecx/) | [Nian et al.](https://doi.org/10.1038/s41597-025-06362-1) |

原始及逐人处理后的数据不随代码分发；下载脚本从原仓库获取。使用数据需遵守源仓库条款并引用原作者。四指标数据源声明 CC BY 4.0；其他数据集的具体条款以各 OSF 项目为准。本文档不对外授予源数据的额外许可。

详细说明：

- [数据字典与已知问题](docs/DATA.md)
- [分析方案与后续任务](docs/ANALYSIS_PLAN.md)
- [验证记录](docs/VALIDATION.md)

## 项目结构

```text
configs/datasets.json       数据来源、校验值、预期人数
scripts/run_round2.py       三方向并行复现入口
scripts/*_round2.py         第二轮分析与图表生成
src/salivary_stress/
  data.py                   下载、解析、基线特征与质控
  benchmark.py              分组嵌套验证、指标筛选、配对 bootstrap
  analysis.py               混合效应分析、图表与结果报告
  cli.py                    命令行入口
tests/                      防泄漏、时序和完整流程测试
docs/                       研究方案与数据说明
reports/initial/            已运行实验的汇总结果
reports/round2/             三方向第二轮结果、审计与图表
```

本仓库是候选指标组合的计算研究起点。个体化实时预测、真正的 4–8 指标纵向验证、实验检测成本及临床效用仍需后续证据。
