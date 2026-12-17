# 纵向联邦知识图谱嵌入实验结论（FB15k-237 / TransE）

## 摘要

本阶段在 FB15k-237 上搭建纵向联邦 TransE 实验台：实体空间全局共享，关系按客户端互斥切分，验证/测试集全局不切分。以 Local-only（单客户端）、Centralized（全量集中训练）为对照，实现 FedE 式实体表聚合，并在 3 个 seed、N=3/5/10 下复跑。结论：联邦的主要贡献是把可回答的 test 覆盖率从 33.9% / 24.5% / 11.5% 提升到 100%，而不是提升已覆盖关系上的精度；同总算力下 FedE 全量 MRR 与集中式持平并稳定小幅领先（+0.0043，约 2%，三 seed 全正但幅度小，不宣称显著）。边界：单数据集、单一模型、未调参、未做隐私攻击与横向切分对照。

## 1. 问题设定

数据为 FB15k-237：272,115 条训练、17,535 条验证、20,466 条测试三元组，14,541 个实体、237 个关系（`logs/transe_full_reference_seed42.json` 的 `data` 字段）。

纵向（按关系）切分：237 个关系按 seed 随机排序后贪心分配给 N 个客户端，使各客户端训练三元组数尽量均衡；**关系子集互不相交**，每个客户端只保留自己关系对应的训练三元组；**实体 id 空间全局共享**（14,541 个实体在所有客户端一致）；**valid/test 保持全局，不切分**，评估始终在全量 20,466 条 test 上做 filtered MRR / Hits@1/3/10。N=3 时 client 0 分到 102 个关系、90,789 条训练三元组；N=5 为 38 个 / 55,165 条；N=10 为 23 个 / 31,886 条（`data/splits/rel_r{3,5,10}_seed42/split.json`）。

这对应"跨机构共享实体、但各自只持有不同类型关系"的现实场景：例如多家银行、医院或电商共享客户/商品/机构等实体，但每家只记录自己业务范围内的关系（某家只有"开户"关系，另一家只有"就诊"关系），数据不能出域。此时任何单方都无法独立回答涉及其他机构关系的全局查询，而这正是联邦聚合要解决的问题。

## 2. 方法

### 2.1 基础模型与训练配置

统一使用 TransE：score(h, r, t) = ‖h + r − t‖₂，实体向量 L2 归一化；dim=100，margin=1.0，Adam lr=1e-3，batch=1024，均匀负采样 1:1（每个正样本随机替换头或尾 1 个实体），seed 固定并写入每个日志的 `config.seed`。三种方法使用完全相同的模型与超参（`bench/src/transe.py`、`bench/src/fede.py` 默认值未改动）。

filtered 评估口径：对每个 (h, r, ?) 或 (?, r, t) 查询，把 train/valid/test 中出现过的其他真实体分数置为 +inf（保留 gold 本身），按严格大于 gold 分数的候选数计算 rank（optimistic tie），对 head/tail 两个方向取平均。

### 2.2 纵向联邦（FedE 式）

服务器维护全局实体表 `E_g`（14541×100）。每轮：

1. 每个客户端把本地实体表重置为当前 `E_g`，用自己的关系三元组本地训练 E 个 epoch；关系嵌入与优化器状态全程留在本地，不上传。
2. 客户端只上传实体表 `E_c`。
3. 服务器按实体在各客户端训练集中的出现次数加权平均：

```
E_g[v] = Σ_c n_c(v) · E_c[v] / Σ_c n_c(v)
```

`n_c(v)` 为实体 v 在客户端 c 训练三元组中作为头或尾出现的次数；若某实体在所有客户端权重和为 0，则保留上一轮全局值（本数据每轮有 36 个这样的实体）。聚合后对 `E_g` 做 L2 归一化，与 TransE 的实体约束一致。

评估时用"全局实体表 + 各客户端本地关系嵌入拼成的全局关系表"：关系切分下每个关系只属于一个客户端，因此拼接无冲突，全量 test 的 237 个关系都能被打分。

#### 2.2.1 聚合权重与聚合前后位移（可核对数字）

`n_c(v)` 以前只有公式。下面是从 `logs/fede_rel_r3_r10x10_seed42_weights.json` 的
`aggregation` 字段读出的实数（R3 切分、seed 42、10 轮 × 10 epoch，14,541 个实体；
本轮重跑 MRR 0.1958，历史同配置日志 0.1957）。

| 客户端 | 权重合计 `Σ_v n_c(v)` | 占总权重 | 有权重实体 | 独占实体 | 每实体平均权重 | 单实体最大权重 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 181,578 | 33.364% | 13,078 | 521 | 13.88 | 2,991 |
| 1 | 181,610 | 33.370% | 12,787 | 556 | 14.20 | 2,264 |
| 2 | 181,042 | 33.266% | 12,407 | 184 | 14.59 | 4,135 |

- 总权重接近三等分（三客户端训练三元组 90,789 / 90,805 / 90,521，差 <0.5%），但**逐实体不均等**：
  每个实体上最大客户端份额的中位数 **0.55**、均值 **0.60**（最小 0.3333）。
- **1,261 个实体只在一个客户端的训练集里出现**（占 8.7%），它们的全局向量就是该客户端的本地向量，
  聚合对这些实体没有跨机构信息；36 个实体权重和为 0，保留上一轮全局值。

| 轮次 | 全局表 vs 上一轮（cosine / 相对 L2） | 客户端 0 上传 vs 聚合后 | 客户端 1 | 客户端 2 |
|---:|---|---|---|---|
| 1 | 0.7317 / 0.8130 | 0.7988 / 0.6344 | 0.7906 / 0.6472 | 0.7798 / 0.6636 |
| 5 | 0.9845 / 0.1764 | 0.9680 / 0.2532 | 0.9708 / 0.2418 | 0.9636 / 0.2700 |
| 10 | 0.9916 / 0.1299 | 0.9715 / 0.2391 | 0.9730 / 0.2326 | 0.9675 / 0.2549 |

**衡量什么**：每轮各客户端的逐实体权重份额，以及聚合造成的参数位移——第 10 轮每个客户端的
实体表仍被拉走约 23%–25%（相对 L2），全局表相对上一轮只移动约 13%。
**不衡量什么**：不是关系/通道重要性（权重只是实体出现次数），不是联邦相对集中式的收益
（0.1963 vs 0.1920 与 33/33/33 的份额没有因果关系），也不是隐私度量（没有任何攻击评估）。

### 2.3 预算、算力与通信

FedE 采用 10 轮 × 每轮每客户端 10 epoch = **每客户端 100 epoch**，与 Local-only 的 100 epoch、Centralized 的 100 epoch 在"每客户端 epoch 预算"上对齐。按总三元组遍历量：FedE 为 10×10×272,115 = **27,211,500**，Centralized 为 100×272,115 = **27,211,500**，两者逐条相等；Local-only 只遍历自己子集（N=3 时 100×90,789 = 9.08M），是单客户端视角，不与前两者的全量遍历对齐。

通信量按"实体数 × dim × 4 字节 × 客户端数"/轮计（仅客户端→服务器上传，不含下发）：N=3 为 17.45 MB/轮、N=5 为 29.08 MB/轮、N=10 为 58.16 MB/轮；10 轮累计分别为 174.5 / 290.8 / 581.6 MB（各 `logs/fede_rel_r*_r10x10_seed42.json` 的 `communication` 字段）。训练墙钟 FedE 约 272–371 s，Centralized 约 244–272 s，差异来自 FedE 每轮重复评估（10 次全量 test + 每轮各客户端子集），不属于训练遍历。

## 3. 结果

### 3.1 三方法 × 三 seed（R3 切分，seed 42/43/44）

均值 ± 样本标准差（n=3，ddof=1），括号内为三个 seed 的原始 MRR：

| 方法 | MRR | Hits@1 | Hits@10 | 三 seed 原始 MRR |
|---|---|---|---|---|
| Local-only (client 0) | 0.0765 ± 0.0073 | 0.0481 ± 0.0083 | 0.1345 ± 0.0029 | 0.0819 / 0.0795 / 0.0682 |
| Centralized | 0.1920 ± 0.0006 | 0.1204 ± 0.0004 | 0.3326 ± 0.0022 | 0.1917 / 0.1927 / 0.1917 |
| FedE（10×10） | **0.1963 ± 0.0013** | **0.1223 ± 0.0019** | **0.3414 ± 0.0017** | 0.1957 / 0.1955 / 0.1978 |

FedE − Centralized 的 MRR 差值：+0.00397 / +0.00280 / +0.00603，范围 **+0.0028 ~ +0.0061**，均值 +0.0043，差值标准差 0.0016。数据来源：`logs/transe_local_client0_r3_seed{42,43,44}.json`、`logs/transe_full_reference_seed{42,43,44}.json`、`logs/fede_rel_r3_r10x10_seed{42,43,44}.json`。

### 3.2 N=3/5/10：覆盖率与已覆盖精度（seed=42）

| N | 每客户端平均关系数 | client 0 覆盖的 test 三元组（占比） | Local 已覆盖子集 MRR | FedE 同一子集 MRR | Local 全量 MRR | FedE 全量 MRR |
|---|---|---|---|---|---|---|
| 3 | 79.0 | 6,942 / 20,466 = **33.92%** | **0.2393** | 0.2223 | 0.0819 | 0.1957 |
| 5 | 47.4 | 5,022 / 20,466 = **24.54%** | **0.1730** | 0.1649 | 0.0433 | 0.1961 |
| 10 | 23.7 | 2,360 / 20,466 = **11.53%** | **0.2068** | 0.1974 | 0.0255 | 0.1996 |

数据来源：覆盖率与关系数来自 `data/splits/rel_r{3,5,10}_seed42/split.json`；已覆盖子集指标来自 `logs/transe_local_client0_r{3,5,10}_seed42.json` 的 `test_own_subset` 与 `logs/fede_rel_r{3,5,10}_r10x10_seed42.json` 的 `final.per_client_own[0]`；全量指标同两文件的 `test_all` / `final.metrics_all`。

### 3.3 全量指标 = 覆盖率 × 已覆盖精度 + 未覆盖部分

用 `full = cov × own + (1−cov) × rest` 反解未覆盖部分（表中 `rest` 仅指 Local/FedE 未覆盖的 test 三元组）：

| N | Local 全量 | Local 分解：cov×own + (1−cov)×rest | FedE 全量 | FedE 分解：cov×own + (1−cov)×rest |
|---|---|---|---|---|
| 3 | 0.0819 | 0.0812 + 0.0007（rest=0.0011） | 0.1957 | 0.0754 + 0.1203（rest=0.1820） |
| 5 | 0.0433 | 0.0424 + 0.0009（rest=0.0011） | 0.1961 | 0.0405 + 0.1557（rest=0.2063） |
| 10 | 0.0255 | 0.0239 + 0.0017（rest=0.0019） | 0.1996 | 0.0228 + 0.1768（rest=0.1999） |

Centralized（100% 覆盖）为 0.1917（`logs/transe_full_reference_seed42.json`）。

分解显示：Local 的全量分数几乎全部来自自己覆盖的三分之一/四分之一/十分之一，未覆盖部分只有 0.0011–0.0019，等同随机；FedE 的未覆盖部分仍有 0.1820–0.2063，与全量值接近，说明它把其余关系也回答到了可用水平。

## 4. 结论

1. **联邦的贡献是覆盖面，不是精度。** 关系越分散，client 0 的 test 覆盖率从 33.92% 降到 24.54%、11.53%，Local-only 全量 MRR 随之从 0.0819 掉到 0.0433、0.0255；FedE 在同一切分下把覆盖率补到 100%，全量 MRR 保持 0.1957 / 0.1961 / 0.1996。因此"0.0819 → 0.1957"应表述为"从能回答 1/3 的测试查询到能回答全部查询"，而不是"精度提升 2.4 倍"。
2. **在已覆盖关系上，Local 更准，这是明确的局部精度换全局覆盖。** 同一关系子集上，Local 为 0.2393 / 0.1730 / 0.2068，FedE 为 0.2223 / 0.1649 / 0.1974：单客户端只优化自己关系、实体空间无跨客户端平均，因而在这部分查询上更锐利；代价是其余 66.1% / 75.5% / 88.5% 的查询几乎不可回答。
3. **同总算力下 FedE 与集中式基本持平。** FedE 与 Centralized 的总三元组遍历量均为 27,211,500；全量 MRR 在三 seed 上 FedE 均高于 Centralized，均值 +0.0043（约 2%），范围 +0.0028 ~ +0.0061，3/3 为正但幅度小、n=3 未做显著性检验。N=5/10（seed=42）为 0.1961 / 0.1996；N=10 追加 seed=43 复验为 0.1970。结论只表述为"持平并稳定小幅领先"，不宣称显著优于集中式。

## 5. 限制与未做的事

- **单数据集、单模型。** 仅在 FB15k-237、TransE 上验证；未测 WN18RR、YAGO 等，也未上 ComplEx/RotatE/图神经网络。结论不外推到其他数据分布或模型。
- **未调优。** 所有方法共用一套固定超参（dim=100、lr=1e-3、batch=1024、neg 1:1、margin=1.0），未做学习率/维度/负采样数量搜索，也未按 test 选轮次（FedE 一律取第 10 轮）。因此绝对数值低于文献中调过的同数据集结果，不可直接与文献数字比较。
- **未做隐私攻击评估。** FedE 交换的是实体嵌入，本身存在成员/属性推断的泄露面；本阶段只做了 filtered 评估，没有成员推断、嵌入反演或差分隐私实验，"数据不出域"不等于"无泄露"。
- **未做横向（实体不重叠）对照。** 本实验依赖实体 id 空间共享；若机构间实体不重叠（横向 C3 场景），实体表无法对齐，FedE 式聚合不适用，需改用其他对齐/聚类方案。本阶段只在第一阶段的切分脚本里保留了 `entity` 模式构造，未训练。
- **统计与预算边界。** 多 seed 只覆盖 R3（n=3）；N 扫描主表为 seed=42，仅 N=10 追加一个 seed。切分 seed 与训练 seed 绑定，Local 的方差主要反映切分难度，不是训练噪声。FedE 的总遍历量与集中式相等，但墙钟不可比（评估次数不同）；通信量只计上传，未计服务器下发与评估开销。
- **覆盖率指标的定义。** 覆盖率按 client 0 自有关系命中的 test 三元组占比计算，不代表"能回答的唯一查询比例"（同一实体可能被多关系共享）；已覆盖精度是在该子集上重新做全实体 filtered 排序的结果。

## 6. 可复现信息

环境：WSL2 Ubuntu-22.04，解释器 `/opt/sfenv/bin/python`（Python 3.10，torch 2.7.0 CPU），仓库经 `/mnt/d/...` 访问。

```bash
# 1) 数据（已存在则跳过下载）
/opt/sfenv/bin/python bench/src/prepare_data.py

# 2) 关系切分（切分 seed 与训练 seed 绑定；N=3/5/10，seed 42；另 seed 43/44）
/opt/sfenv/bin/python bench/src/make_splits.py --mode relation --num-clients 3 --seed 42
/opt/sfenv/bin/python bench/src/make_splits.py --mode relation --num-clients 3 --seed 43
/opt/sfenv/bin/python bench/src/make_splits.py --mode relation --num-clients 3 --seed 44
/opt/sfenv/bin/python bench/src/make_splits.py --mode relation --num-clients 5 --seed 42
/opt/sfenv/bin/python bench/src/make_splits.py --mode relation --num-clients 10 --seed 42

# 3) Local-only（client 0，100 epoch）
/opt/sfenv/bin/python bench/src/transe.py --split-file bench/data/splits/rel_r3_seed42/split.json --client 0 --epochs 100 --seed 42 --out bench/logs/transe_local_client0_r3_seed42.json

# 4) Centralized（全量，100 epoch）
/opt/sfenv/bin/python bench/src/transe.py --train-file bench/data/FB15k-237/train.txt --epochs 100 --seed 42 --out bench/logs/transe_full_reference_seed42.json

# 5) FedE（10 轮 × 10 epoch）
/opt/sfenv/bin/python bench/src/fede.py --split-file bench/data/splits/rel_r3_seed42/split.json --rounds 10 --local-epochs 10 --seed 42 --out bench/logs/fede_rel_r3_r10x10_seed42.json

# 6) 汇总（均值/标准差、覆盖率、恢复率、曲线数据点）
/opt/sfenv/bin/python bench/src/summarize_phase3.py
```

日志与切分文件：

- 切分：`bench/data/splits/rel_r{3,5,10}_seed42/split.json`、`rel_r3_seed{43,44}/split.json`、`rel_r10_seed43/split.json`
- Local：`bench/logs/transe_local_client0_r3_seed{42,43,44}.json`、`transe_local_client0_r{5,10}_seed42.json`
- Centralized：`bench/logs/transe_full_reference_seed{42,43,44}.json`
- FedE：`bench/logs/fede_rel_r3_r10x10_seed{42,43,44}.json`、`fede_rel_r{5,10}_r10x10_seed42.json`、`fede_rel_r10_r10x10_seed43.json`
- 过程记录与逐轮曲线：`bench/reports/纵向恢复率实验.md`
