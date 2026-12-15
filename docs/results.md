# 结果总览

所有数字均来自 `experiments/*/results/` 下的既有产物，未做任何重新编造。
**负结果与正结果并列**——这是本系统的核心结论。

## 1. 联邦 KGE：买到的是覆盖，不是精度

`experiments/fb15k237_vertical_fede`（FB15k-237 + TransE，filtered 评估，3 seed）

| 方法 | MRR | 说明 |
|---|---:|---|
| Local-only（client 0） | 0.0765 ± 0.0073 | 只能回答自己关系范围内的查询 |
| Centralized | 0.1920 ± 0.0006 | 上界参考 |
| FedE（10×10） | 0.1963 ± 0.0013 | 与集中式持平（+0.0043，n=3 未做显著性检验） |

N 扫描（seed=42）：

| N | client 0 覆盖 test | Local 已覆盖 MRR | FedE 同子集 MRR | Local 全量 | FedE 全量 |
|---|---:|---:|---:|---:|---:|
| 3 | 33.92% | 0.2393 | 0.2223 | 0.0819 | 0.1957 |
| 5 | 24.54% | 0.1730 | 0.1649 | 0.0433 | 0.1961 |
| 10 | 11.53% | 0.2068 | 0.1974 | 0.0255 | 0.1996 |

**读法**：在 client 0 自己的关系上 Local 更准；联邦的价值是把可回答范围从 11.5%–33.9% 补到 100%，
未覆盖部分 Local 等同随机（0.0011–0.0019）。

## 2. 关系强度敏感性：同配要过 0.4–0.6 才开始有用

`experiments/relation_sensitivity`（纯合成，3 seed，N=20,000）

| 量 | 数值 |
|---|---|
| 主队列临界点 ρ*（C−B，Lift@5%） | 0.159（逐 seed 0.05 / 0.30 / 0.13） |
| 实质性增益（ΔLift@5% > 0.2） | 主队列 ≈ ρ 0.6；冷启动 ≈ ρ 0.4 |
| 零对照 D−B | 全部 10 档恒为 −0.011（无系统增益） |
| 冷启动 ρ=0.9 的 ΔLift@5% | +1.572（主队列 +0.389） |

## 3. DGraphFin 关系增益：83% 的增益与关系内容无关

`experiments/relation_lift_exp`（真实欺诈图，时间切分）

| 指标 | A（仅节点特征） | B（+关系特征） | C（随机重连） |
|---|---:|---:|---:|
| AUROC | 0.7132 | 0.7901 | 0.7774 |
| PR-AUC | 0.0265 | 0.0437 | — |
| Lift@1% | 2.33 | 4.06 | 4.21 |

**结论**：只加度数特征就到 0.7794（占总增益 86%），真实邻域组成在度数之上只多 +0.0127 AUROC；
边同配性 98.68% vs 随机期望 97.50%。这份图证明的是"连接规模带来增益"。

## 4. Pokec + Santander 拼接：真实社交图同配不够，k 选择在后段归零

`experiments/sparse_splice`（真实图，20% 覆盖率，3 seed，前段选 k / 后段只验一次）

| 臂 | seg2 Lift@5% | AUROC |
|---|---:|---:|
| 自身特征（k=0） | 5.00 | 0.839 |
| +1 / +2 / +3 跳（A 版） | 4.74 / 5.04 / 4.89 | 0.832–0.840 |
| +1 / +2 / +3 跳（B 版） | 5.00 / 5.04 / 4.78 | 0.832–0.840 |
| 只用关系特征 | 0.82–1.78 | 0.492–0.510 |

**负结果**：6 次里 5 次前段选到 k=0；唯一非零选择（B 版 seed0 选 k=3）在后段验证为 5.00 = k=0。
20% 覆盖率下 854 个持有者只有 157 个（18.4%）在图里可见，有边客户 1 跳可见持有者平均 0.30 个。

## 5. Berka 真实共同账户：测不出邻居内容信号

`experiments/real_anchor`（1,738 人 / 869 对，10×5 CV）

- 唯一稳定增量是"是否有共同账户邻居"（结构指示变量）：AUROC **+0.0125**（95% CI +0.0064 ~ +0.0218）。
- 邻居坏账特征 **100% 缺失**（145/145），邻居人口学增量 **精确为 0**，Lift 增量 CI 全部跨 0。
- 保度随机重连 1000 次：真实 AUROC 0.9198367 = 零分布中位数，SD 4.2×10⁻⁶，Lift 零分布不变（p=1.0）。

## 6. 多跳挖掘（合成）：rho ≤ 0.4 时多跳不如自身特征

`experiments/potential_customer`（3 seed，Lift@5%）

| rho | self_only | degree_only | hop1 | hop3 | hop3_rewired（零对照） |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 2.71 | 0.91 | 2.54 | 2.53 | 2.40 |
| 0.4 | 2.71 | 0.91 | 2.60 | 2.47 | 2.40 |
| 0.6 | 2.71 | 0.91 | 3.34 | 3.55 | 2.40 |
| 1.0 | 2.71 | 0.91 | 4.61 | 6.70 | 2.40 |

**负结果**：rho ≤ 0.4 时 hop3 低于 self_only（Δ −0.18 ~ −0.24）；度数基线全程无信号（0.89–0.91）；
零对照全程平在 2.40。临界点（Δ 由负转正）：hop3−self 为 0.438，hop3−hop1 为 0.507。

## 7. 业务侧 A/B（负增益，历史结论）

用 Santander 现有宽表构造客户—产品二部图并抽取 5 个图特征后，同进程同 seed 的 A/B 未涨反跌：
行级 AUROC 0.9049 → 0.8987，客户级 P@5% 0.2975 → 0.2837。原因是这些特征的原料宽表里本来就有，
没有引入表外关系信息；多出的相关噪声特征分散了树模型的分裂点。

来源：[`docs/research/阶段小结.md`](research/阶段小结.md)。

## 数字与产物对照

| 结论 | 产物 |
|---|---|
| 联邦 KGE 三方法对比 | `experiments/fb15k237_vertical_fede/results/logs/*.json` |
| 覆盖率/已覆盖精度 | 同上 + `data/splits/rel_r*_seed42/split.json`（可再生） |
| 敏感性临界点与零对照 | `experiments/relation_sensitivity/results/results.json`、`tables.md` |
| DGraphFin 各臂 | `experiments/relation_lift_exp/logs/result.json`、`decompose.json` |
| Pokec 拼接各臂与选 k | `experiments/sparse_splice/results/eval_metrics.csv`、`select_verify.csv`、`tables.md` |
| Berka 锚点 | `experiments/real_anchor/results/` |
| 多跳挖掘各臂 | `experiments/potential_customer/results/results.json`、`tables.md` |
