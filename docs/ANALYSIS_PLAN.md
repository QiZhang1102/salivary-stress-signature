# 01A 分析方案

首轮实现设计与第二轮完成状态保留如下。第二轮后的资源顺序为呼吸暂停、01A、水合；01A 新工作以[下一轮执行计划](portfolio/NEXT_ROUND_PLAN.md)的 A-E1–A-E4 为准，优先独立双指标增量验证，暂停 81 人四指标表的继续模型搜索。

## 初始问题与实现归档

以公开数据建立可以重复执行和审计的研究流程。分别验证时间特征与多指标组合的样本外价值。此文件是实施时写下的分析方案，不构成事先注册；不能把已经看过的数据重新描述为未见验证集。

## 实验 A：TSST

- 主终点：任务及恢复阶段的实验条件，stress vs control。
- 特征：当前 log cortisol / log sAA，与第二次任务前基线的 log 差值。
- 协变量：年龄、源数据性别编码、起床时刻、采样阶段。起床时刻不是完整的昼夜节律校正。
- 固定比较：协变量；协变量+cortisol；协变量+cortisol+sAA。
- 主模型：带 Elastic Net 正则的逻辑回归；挑战模型：深度 1–2 的 XGBoost。
- 指标：AUROC、balanced accuracy（预设概率阈值 0.5）、Brier score；主增益为相对 cortisol-only 的 AUROC 差。
- 重复测量：同一人的所有时间点在同一折。统计区间以人为重采样单位。
- 描述性解释：对两个 log 指标分别拟合 `marker ~ condition * visit + age + sex + wake_time + (1|subject)`。该全样本解释模型与预测验证分开；系数检验是探索性且未校正多重比较。

## 实验 B：四指标学业压力

- 主终点：连续 SISCO 压力百分比；不把由它计算的高/中/低标签输入模型。
- 四个候选指标：cortisol、IL-1β、CRP、IgA；均用自然对数特征，保留性别协变量。
- 主模型：Elastic Net 回归；挑战模型：浅层 XGBoost。
- 固定比较：协变量、cortisol、全 4 项。
- 组合发现：分别在内层验证中选择最好的 1 项、2 项、3 项组合，并调节正则化。外层测试整个选择流程。
- 主指标：MAE；次指标：样本外 R²。负 R² 如实报告，不截断为零。
- 稳定性：记录每个外层训练集选中的指标及其频率。这是折间稳定性，不等于独立验证或生物学因果证据。
- 成本：先绘制指标数量与性能曲线。真实检测报价未知，成本字段保持未估计，不用虚构价格。

## 共同验证设计

默认 5 折外层、3 折内层，seed=20261207。所有比较使用相同的外层拆分和同一批观测。插补、标准化、超参数、指标选择全部在内层处理。所有训练、选择与测试均按受试者隔离。

95% 区间使用 1,000 次受试者 bootstrap，并对两个模型使用相同受试者抽样以计算配对增益。该区间条件于现有 out-of-fold 模型；没有重跑模型选择，不能解释为包含全部开发不确定性的确证区间。跨模型或多个 panel 的选择比较未做多重性校正。重复嵌套 CV 已在第二轮补充；训练流程 bootstrap 和独立队列验证仍是不同层面的后续工作。

## 下一轮任务

第二轮实际实现、结果及方法修订（包括按实验日期隔离）见[第二轮报告](../reports/round2/saliva/RESULTS.md)。下列仍缺的精确时刻、采样质控及完整多指标数据不能由现有文件补造。

- [x] 对 TSST 进行按采样阶段的性能分析与缺失值敏感性分析。
- [ ] 从原始协议确认精确时间戳，开展真正的时间间隔校正、反应和恢复参数分析。
- [ ] 对齐 VAS 与唾液的测量时间，预先定义主观压力变化的次终点。
- [x] 加入保留受试者／日期结构的标签置换检验与重复嵌套验证。
- [x] 核查 MAST 原始和重编码版本，完成源数据内调参的冻结 cortisol 分支探索性迁移；论文人数差异仍未解释。
- [ ] 验证组学/额外指标的同人配对数据是否可获得；不能横向拼接不同人的检测值。
- [ ] 优先审计 Langer 2020 / OSF qwrtx 独立双指标候选；Meier 2022 / OSF d3zqk 仅用于其实际支持的终点。
- [ ] 根据稳定性、泛化和真实检测成本确定候选组合，再规划独立验证。

## 参考方法

- [scikit-learn: nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
- [scikit-learn: leakage and pipelines](https://scikit-learn.org/stable/common_pitfalls.html)
- [statsmodels: mixed effects](https://www.statsmodels.org/stable/mixed_linear.html)

项目初期的有效结果也可以是“未发现稳定增益”。选出复杂模型或得到训练集高分不构成成功标准。
