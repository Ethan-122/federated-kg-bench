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

## 6. 银行四表潜在客户挖掘：群体 > 路径 > 自身，零对照有特异性

`experiments/potential_customer`（3 seed × n=4,000，时间切分 2023-12，评估 2024 全年，
每 seed 2,332–2,400 名候选 / 176–191 个新增持有）

**口径**（2026-12-16 起）：候选池把**投保人与被保人都算"已覆盖"**（被保人另出
"已覆盖 · 可加保"清单）；路径 / 群体通道**负权重置零**并标注"本轮不参与"；
回测附**通道体检**（每条通道单变量 AUROC + 95% 区间）。下表是新口径 + 家庭年龄约束
修复后的结果。

| 臂 | 说明 | AUROC | Lift@5% |
|---|---|---|---:|
| `random` | 随机分数 | 0.499 ± 0.030 | 1.07 |
| `degree_only` | 仅关系度数 | 0.538 ± 0.012 | 0.84 |
| `self_only` | 仅自身特征 | 0.548 ± 0.006 | 1.12 |
| `path_only` | 仅路径通道 | 0.572 ± 0.010 | 1.42 |
| `group_only` | 仅群体通道 | 0.588 ± 0.047 | 1.60 |
| `org_only` | 仅组织口径（公司 + 行业） | 0.574 ± 0.066 | 1.53 |
| `full` | 自身 + 路径 + 群体 | **0.611 ± 0.032** | **1.82** |
| `full_relations_shuffled` | 全模型 · 关系打乱 | 0.581 ± 0.033 | 1.67 |
| `full_affiliations_shuffled` | 全模型 · 归属打乱 | 0.587 ± 0.008 | 1.45 |
| `path_only_relations_shuffled` | 路径通道 · 关系打乱 | 0.513 ± 0.008 | 0.95 |
| `group_only_relations_shuffled` | 群体通道 · 关系打乱 | 0.588 ± 0.047 | 1.60 |
| `group_only_affiliations_shuffled` | 群体通道 · 归属打乱 | 0.563（3 seed 中 1 个参与） | 1.02 |
| `path_only_affiliations_shuffled` | 路径通道 · 归属打乱 | 0.572 ± 0.010 | 1.42 |
| `org_only_relations_shuffled` | 组织口径 · 关系打乱 | 0.574 ± 0.066 | 1.53 |
| `org_only_affiliations_shuffled` | 组织口径 · 归属打乱 | 0.504 ± 0.017 | 1.57 |

**读法**：

- 自身特征几乎只有弱信号（0.548），因为目标产品的隐藏驱动是家庭倾向与公司/行业口径，
  客户表里的收入/资产只是部分代理；路径与群体通道都带来稳定增量。
- 关系打乱后路径通道塌到 0.513（真实 0.572），而群体通道完全不动（0.588 = 0.588）；
  归属打乱后组织口径塌到 0.504（真实 0.574），路径通道完全不动（0.572 = 0.572）。
  这个 2×2 是"证据类型特异性"的直接检验。
- `group_only_affiliations_shuffled` 只有 1 个 seed 还留着正向群体权重（0.563），另外 2 个
  seed 训练出负权重，按新规则置零后标为"该通道本轮不参与"。归属被打乱后群体信号消失，
  表现为权重翻转而不是继续有效。
- 全模型的 Lift@5% 1.82，约为自身的 1.6 倍；但只有 3 个 seed、每 seed 约 180 个正例，
  差异仍在噪声范围内，应读作方向性结论。
- 演示数据（`data/demo/bank4k`，seed 42）上以医疗险为目标时，自身与三条群体通道的单变量
  区间跨 0.5、群体权重训练期为 −0.065，回测里 `group_only` 只能报"不参与"；家庭年龄口径
  修复前后的逐项对照见
  [`report.md` §5.1](../experiments/potential_customer/report.md)。

**"跳"在这里指什么**：1 跳 = 跨过 1 张业务单据（监护人 / 联名账户 / 共同借款 / 保单 /
同住地址），不是社交距离。1 跳是"配偶持有 / 母亲为她投保过"，2 跳是"配偶的母亲"
（联名账户 + 保单两张单据）。角色（母亲、配偶、成年子女）由单据方向与双方年龄推出，
数据里没有"父亲/朋友"这类标签。

> 旧的"朋友/熟人"三表模型与 rho 扫描结果已作废，产物被本节替换。

## 7. 业务侧 A/B（负增益，历史结论）

用 Santander 现有宽表构造客户—产品二部图并抽取 5 个图特征后，同进程同 seed 的 A/B 未涨反跌：
行级 AUROC 0.9049 → 0.8987，客户级 P@5% 0.2975 → 0.2837。原因是这些特征的原料宽表里本来就有，
没有引入表外关系信息；多出的相关噪声特征分散了树模型的分裂点。

该结论来自历史阶段记录，代码未随本仓库重构保留，因此表中数字不可由当前脚本复现。

## 8. 复现校验（2026-12-15，本机重跑）

重构后逐项重跑并比对旧产物。判定标准：数值字段逐个对比（浮点容差 1e-9），只有
`runtime_seconds` 允许变（受并发/机器影响）。

| 实验 | 重跑范围 | 结果 | 说明 |
|---|---|---|---|
| real_anchor（Berka） | 全量（10 重复 × 5 折 + 2000 bootstrap + 1000 次零对照） | **216/656 个数字变化**，结论不变 | 见下节归因；旧 `results.json` 保留，重跑另存 `results_rerun_sklearn191.json` |
| potential_customer（银行四表） | 3 seed × n=4000，时间切分 + 两个零对照 + 通道体检 | 新模型重跑，**旧 rho 扫描产物已作废** | 结果在 `results/results.json`；逐 seed 约 95 秒，含 3 次通道重算与 5 条通道 × 1000 次 bootstrap |
| relation_sensitivity | 全量（3 seed × 10 ρ × 2 队列 × 3 折） | **6519 个数值全部一致** | 仅 `runtime_seconds`（618.6→635.8） |
| sparse_splice（Pokec） | 核心一档：`03_eval.py`（3 seed × 2 版本 × 2 段） | **87 个数值一致**，`select_verify.csv` 逐字节一致 | 仅 `runtime_seconds`（93.8→153.1）；`01_graph.py` / `02_splice.py` 未重跑（需 542 MB Pokec 原始边与画像） |
| relation_lift_exp（DGraphFin） | **未重跑** | **无法验证** | 本机没有 `dgraph.npz`（769 MB），仓库也不分发该文件 |

### Berka 的 216 个差异来自 sklearn 版本，不是重构

- **重构前后完全一致**：拿原始脚本（`KG/real_anchor/run_experiment.py`）加上同一处补丁重跑，与重构后
  脚本对比 656 个数值字段，**差异为 0**。
- **对本机复现不出来**：连不含任何缺失列的 A 臂都从 AUROC 0.9157 变成 0.9167（Lift@5% 与
  `pos_in_top_5%` 不变），说明是 `HistGradientBoostingClassifier` 跨版本实现漂移
  （旧环境未记录版本，本机 1.9.1）。
- **B3 臂在旧环境以外根本跑不起来**：邻居坏账字段 100% 缺失 → 全 NaN 列 → sklearn ≥1.6 的分箱抛
  `ValueError: window shape cannot be larger than input array shape`。原始脚本在本机同样报此错，
  属于既有问题；本仓库在 `oof_predict` 里按训练折丢弃全缺失列后恢复可跑。
- **结论方向不变**：A→B1 的 +0.013 增量、B1=B2=B3 的"邻居内容零增益"、零对照几乎不动，新旧两版一致。

细节见 [`experiments/real_anchor/results/repro_check.md`](../experiments/real_anchor/results/repro_check.md)。

## 数字与产物对照

| 结论 | 产物 |
|---|---|
| 联邦 KGE 三方法对比 | `experiments/fb15k237_vertical_fede/results/logs/*.json` |
| 覆盖率/已覆盖精度 | 同上 + `data/splits/rel_r*_seed42/split.json`（可再生） |
| 敏感性临界点与零对照 | `experiments/relation_sensitivity/results/results.json`、`tables.md` |
| DGraphFin 各臂 | `experiments/relation_lift_exp/logs/result.json`、`decompose.json` |
| Pokec 拼接各臂与选 k | `experiments/sparse_splice/results/eval_metrics.csv`、`select_verify.csv`、`tables.md` |
| Berka 锚点 | `experiments/real_anchor/results/` |
| 银行四表双通道各臂 | `experiments/potential_customer/results/results.json`、`tables.md` |
