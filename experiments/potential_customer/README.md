# 多跳关系找潜在客户（合成数据验证 + 本地工作台）

**问题**：在"客户—关系—产品"三表上，用多跳关系特征（邻居里有多少人持有目标产品、
路径权重是多少）能否比只用客户自身特征更准地找出潜在客户？关系的同配强度要把多强
才开始有用？是不是只要有边就行（度数效应）？

**方法**：合成客户画像 + 可调同配强度 rho 的关系图 + 目标产品持有标签。

- 标签 `y ~ Bern(sigmoid(b0 + 1.10·z + 1.60·g_group + 0.80·eps))`，**从不读取任何邻居的
  持有状态**：邻居有用只能是因为双方共享群体隐效应 `g`（共同原因），不是标签复制。
- 客户自身特征只由 `z` 生成、不含 `g`，所以关系侧信息与自身特征互补。
- 每个 rho 使用**完全相同的度数序列**，度数独立于标签 → `degree_only` 是有效对照。
- 零对照 `hop3_rewired` 保留每点度数与各关系类型边数，只把边随机重连（同类内）。

## 复现

```bash
# 1) 合成数据评测（7 档 rho × 3 seed，产物写 results/ 与 logs/）
python experiments/potential_customer/run_eval.py \
  --out-dir experiments/potential_customer --data-root /tmp/pc_synth --n 6000

# 2) 只跑一档，看名单与解释
python experiments/potential_customer/synthetic.py --out-dir /tmp/pc_demo --seed 101 --rho 0.8 --n 6000
python experiments/potential_customer/engine.py \
  --customers /tmp/pc_demo/customers.csv \
  --relations /tmp/pc_demo/relations.csv \
  --holdings  /tmp/pc_demo/holdings.csv \
  --target-product TARGET --max-hops 3 --out-dir /tmp/pc_demo/out

# 3) 工作台（浏览器交互：上传三表 / 看名单 / 看解释路径 / 跑前后段回测）
python experiments/potential_customer/workbench.py       # 等价 python -m fkgb.workbench
```

工作台的 demo 三档数据（弱/中/强关系）是生成物、不入库，需要时现场生成：

```bash
python experiments/potential_customer/synthetic.py \
  --out-dir experiments/potential_customer/data/demo --demo-tiers
```

## 结果（`results/tables.md`，3 seed 均值）

客户 10,005 个、正例 486 个（基线 4.86%），指标为 Lift@5%。

| rho | 同群体边占比 | 持有同配 | random | self_only | degree_only | hop1 | hop2 | hop3 | hop3_re‑wired |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.001 | 0.93 | 0.89 | 2.71 | 0.91 | 2.54 | 2.66 | 2.53 | 2.40 |
| 0.2 | 0.198 | 1.90 | 0.89 | 2.71 | 0.91 | 2.65 | 2.52 | 2.47 | 2.40 |
| 0.4 | 0.397 | 2.52 | 0.89 | 2.71 | 0.91 | 2.60 | 2.67 | 2.47 | 2.40 |
| 0.5 | 0.497 | 3.10 | 0.89 | 2.71 | 0.91 | 3.12 | 3.17 | 3.11 | 2.40 |
| 0.6 | 0.596 | 3.24 | 0.89 | 2.71 | 0.91 | 3.34 | 3.50 | 3.55 | 2.40 |
| 0.8 | 0.795 | 4.09 | 0.89 | 2.71 | 0.91 | 4.30 | 4.91 | 5.18 | 2.40 |
| 1.0 | 0.985 | 5.25 | 0.89 | 2.71 | 0.91 | 4.61 | 5.92 | 6.70 | 2.40 |

**负结果（必须一起读）**：

- **rho ≤ 0.4 时多跳没有价值**：hop3 的 Lift@5% 反而低于只用自身特征（2.47–2.53 vs 2.71），
  Δ(hop3 − self) 为 −0.18 ~ −0.24；关系同配不够时，多跳特征只是噪声。
- **度数基线全程无信号**：`degree_only` 在 7 档 rho 上恒为 0.89–0.91，说明合成数据里
  "有边"本身不带信息；增益只能来自关系内容。
- **零对照是平的**：`hop3_re‑wired` 全程 2.40，不随 rho 上升；真实图在 rho=1.0 时到 6.70。
- **临界点**（Δ 由负转正的插值横坐标）：hop3−self 在 Lift@5% 上为 **0.438**；hop3−hop1 为 **0.507**。
  即同配强度要过 0.4–0.5，多跳才开始稳定优于浅层方案。

完整报告见 [`report.md`](report.md)。

## 已知限制

- 合成数据，rho 不是真实业务里可观测的量；结论只给方向与门槛，不是收益预测。
- 单标签、单模型（HistGradientBoosting）、单一切分（训练/评估按客户切分）。
- 评估客户与训练客户来自同一合成总体，未做跨时间段的分布漂移实验
  （工作台的 `/api/backtest` 用持有表日期做时间切分，但那是演示流程，未纳入 `results/`）。

## 文件

```
engine.py         兼容入口（实现：fkgb.mining / fkgb.graph / fkgb.features）
workbench.py      兼容入口（实现：fkgb.workbench.app）
workbench.html    工作台单页界面
render_graph.py   兼容入口（实现：fkgb.graph.render）
synthetic.py      兼容入口（实现：fkgb.synth.customer）
run_eval.py       合成数据评测脚本（7 档 rho × 3 seed × 7 臂）
report.md         详细报告
results/          results.json / per_seed_metrics.csv / tables.md
```
