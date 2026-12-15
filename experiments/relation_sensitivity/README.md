# 关系强度敏感性（纯合成）

**问题**：关系两端的人"有多像"，基于关系的特征才开始真正带来名单命中率提升？增量来自关系
**内容**，还是只来自**度数/连接规模**？

**方法**：N=20,000 合成客户，隐藏财富 `z`，自身特征只是 `z` 的含噪代理；标签
`y ~ Bern(sigmoid(b0 + 1.10z + 0.90eps))`（与边无关）；度数序列固定，`rho` 控制相邻客户
`z` 的秩同配程度，从而控制"关系两端多像"。

四条臂：A（仅自身行为）、B（+结构标量）、C（+邻域聚合）、D（C 的零对照：**保留每点度数**、
只随机打乱边）。

## 复现

```bash
pip install -e ".[all]"     # 需要 xgboost / pillow / scikit-learn
python experiments/relation_sensitivity/run_experiment.py \
  --out-dir experiments/relation_sensitivity
```

产物：`results/results.json`、`results/per_seed_metrics.csv`、`results/per_seed_deltas.csv`、
`results/tables.md`、`results/curve_dlift5.png`、`logs/run.log`。

## 结果（3 seed 均值，`results/tables.md`）

| 量 | 数值 |
|---|---|
| 主队列临界点 ρ*（C−B，Lift@5% 首次转正） | **0.159**（逐 seed 0.05 / 0.30 / 0.13） |
| 主队列 C−A 临界点 | 0.240 |
| 主队列 C−D 临界点 | 0.150 |
| 冷启动临界点（C−B / C−A） | 0.078 / 0.098 |
| 实质性增益（ΔLift@5% > 0.2） | 主队列 ≈ ρ 0.6；冷启动 ≈ ρ 0.4 |
| 零对照 D−B | 全部 10 个 ρ 档恒为 **−0.011** |
| 冷启动 ρ=0.9 时 C−B 的 ΔLift@5% | **+1.572**（主队列 +0.389） |

**负结果与限定（必须一起读）**：

- 名义 ρ*≈0.16 的"转正"幅度很小，且被 3 个 seed 的抽样噪声淹没（逐 seed 0.05/0.30/0.13），
  **不能当成精确阈值**。
- 零对照 D−B 恒为 −0.011 且不随 ρ 上升：增益来自关系内容，不是度数或连接规模。
- ρ 到"产品组合重合度"只是**粗映射**（平均重合 1.0 个产品、随机基线约 0.73 个 → ρ≈0.55–0.6），
  不是等价关系，不能据此推企业收益。
- 纯合成敏感性分析，不是企业收益预测。

完整推导与逐表数字见 [`report.md`](report.md)。

## 文件

```
run_experiment.py   实验脚本（合成 → 建图 → 四臂训练 → 聚合出表/图）
results/            results.json / per_seed_*.csv / tables.md / curve_dlift5.png
logs/run.log        运行日志
report.md           完整报告
config.json         参数快照
```

实现分落：图构造与合成总体在 `fkgb.synth.assortative`，Lift/AUROC 与临界点插值在 `fkgb.eval.lift`。
