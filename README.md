# 01A · Salivary Stress Signature

用公开数据检验：**经过个体基线校正，精简的唾液指标组合，能否在未见过的受试者上提供超出 cortisol-only 的预测价值？**

项目包含可运行的数据下载、数据质量审计、纵向分析、嵌套交叉验证与指标组合筛选。研究结论以实际结果为准，不预设“多指标一定更好”。

## 三个方向的项目规划

新增[市场、差异化、funding 与实验规划总览](docs/portfolio/README.md)，覆盖：

- [01A 唾液多标志物发现](docs/portfolio/01A_SALIVA.md)：已有计算结果、竞品、候选组合与后续验证。
- [呼吸暂停家庭检测](docs/portfolio/02_SLEEP_APNEA.md)：质量评估、公开睡眠数据、模型与临床工作流试点。
- [皮肤水合面膜](docs/portfolio/03_SKIN_HYDRATION.md)：参考仪器、干扰区分、柔性测量与配对实验。
- [当前资助公告与方向匹配](docs/portfolio/FUNDING.md)：NIH R03 / R21 / SBIR / STTR、NSF SBIR、BPI U01。

后两条路线目前是研究方案，尚未开发或验证；本仓库的可运行代码仍是下述 01A 计算实验。公开来源核查日期为 2026-12-07。

## 两个独立实验

| 实验 | 数据 | 主要问题 | 当前实现 |
|---|---|---|---|
| 急性压力反应 | TSST，144 人、7 次采样、cortisol+sAA | 同一采样阶段，唾液特征能否区分压力任务与对照条件？加入 sAA 是否有增量？ | Elastic Net 逻辑回归、浅层 XGBoost、按人拆分的嵌套验证；混合效应轨迹分析 |
| 多指标组合 | 学业压力，81 人、cortisol/IL-1β/CRP/IgA | 哪个精简组合对连续 SISCO 压力评分有样本外预测价值？ | Elastic Net 回归、浅层 XGBoost；在内层验证中选择 1/2/3 项组合，与全 4 项比较 |
| 跨场景数据准备 | MAST，371 人、5 次 cortisol 采样 | 后续检验 cortisol 分支的跨任务迁移 | 下载、解析、质控已实现；外部迁移分析尚未执行 |

数据集分开分析。四指标数据为横断面研究，不能据此证明急性恢复动力学；MAST 不能验证一个四指标模型。TSST 标签代表实验条件，不是日常压力或疾病诊断。

## 快速开始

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

## 结果在哪里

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
src/salivary_stress/
  data.py                   下载、解析、基线特征与质控
  benchmark.py              分组嵌套验证、指标筛选、配对 bootstrap
  analysis.py               混合效应分析、图表与结果报告
  cli.py                    命令行入口
tests/                      防泄漏、时序和完整流程测试
docs/                       研究方案与数据说明
reports/initial/            已运行实验的汇总结果
```

本仓库是候选指标组合的计算研究起点。个体化实时预测、真正的 4–8 指标纵向验证、实验检测成本及临床效用仍需后续证据。
