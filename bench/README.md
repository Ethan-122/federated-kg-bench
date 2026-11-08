# Vertical Federated Knowledge Graph Embedding (FB15k-237 / TransE)

A reproducible, CPU-only benchmark for **vertical federated knowledge graph embedding**.
Entities are shared across clients while relations are split into disjoint subsets, and the test set stays global.
It ships TransE, relation-based client splits, Local-only / Centralized controls, and FedE-style entity-table aggregation.
The main finding is that federation expands **coverage** (33.9% / 24.5% / 11.5% → 100%), not accuracy on already-covered relations.
At equal total triple traversal (27,211,500), FedE is on par with centralized training (+0.0043 MRR, ~2%; not claimed as significant).
Scope: one dataset, one model, no hyper-parameter tuning, no privacy attack evaluation.

---

## 这是什么

一个纵向联邦知识图谱嵌入（KGE）的可复现实验台：

- **实体空间全局共享**（14,541 个实体在所有客户端一致）；
- **关系按客户端互斥切分**（237 个关系不重叠地分给 N 个客户端）；
- **验证/测试集全局不切分**，所有方法都在完整 20,466 条 test 上做 filtered 评估；
- 三种对照：Local-only（只用一个客户端的数据）、Centralized（全量集中训练）、FedE（每轮只上传实体表、按实体出现次数加权聚合）。

## 为什么做

对应"数据不出域、各机构关系不重叠"的跨机构场景：多家银行、医院或电商共享客户/商品/机构等实体，但每家只记录自己业务范围内的关系（例如一家只有"开户"，另一家只有"就诊"）。原始三元组不能离开本地，任何单方都无法回答涉及其他机构关系的查询。实验要回答的是：只交换实体表示，能否恢复集中式训练的可用性，以及代价是什么。

## 目录结构

```
bench/
├── README.md                 # 本文件
├── requirements.txt          # torch / numpy
├── run_all.sh                # 一键复现（支持 --quick 链路自检）
├── src/
│   ├── prepare_data.py       # 下载 FB15k-237、生成 entity2id/relation2id、统计规模
│   ├── make_splits.py        # 关系切分（relation）/ 实体切分对照（entity）
│   ├── transe.py             # TransE 本地训练 + filtered 评估
│   ├── fede.py               # FedE 式联邦聚合（只上传实体表）
│   └── summarize_phase3.py   # 多种子均值/标准差、N 扫描、覆盖率汇总
├── data/
│   ├── README.md             # 数据来源、镜像、许可说明
│   ├── FB15k-237/            # 原始 train/valid/test + id 映射 + dataset_stats.json
│   └── splits/               # rel_r3/r5/r10（seed 42，r3 另有 43/44）+ ent_r3_seed42
├── logs/                     # 14 份实验日志（JSON，已提交）
└── reports/                  # 过程记录与结论文档
```

## 环境要求

- Python 3.10（本仓库在 WSL2 Ubuntu-22.04 + `/opt/sfenv/bin/python` 下验证）
- torch（CPU 版即可）、numpy
- 无需 GPU；16 核 CPU 下完整复现约 60–75 分钟
- 安装依赖：`pip install -r requirements.txt`

## 快速开始

```bash
# 1) 准备数据（已提交 data/，这一步会自动跳过下载）
/opt/sfenv/bin/python src/prepare_data.py

# 2) 链路自检（epochs=2、rounds=2，几十秒）
bash run_all.sh --quick

# 3) 完整复现（3 seed × N=3/5/10，约 60–75 分钟）
bash run_all.sh
```

也可以只跑指定组合：

```bash
bash run_all.sh --seeds "42" --clients "3 10"
```

`run_all.sh` 是幂等的：数据、切分、已有日志都会跳过；`--quick` 的输出写到 `logs/quick/`，不会覆盖正式结果。

## 结果

### 三种方法 × 三个 seed（R3 切分）

均值 ± 样本标准差（n=3）。数字来源：`logs/transe_local_client0_r3_seed{42,43,44}.json`、`logs/transe_full_reference_seed{42,43,44}.json`、`logs/fede_rel_r3_r10x10_seed{42,43,44}.json`。

| 方法 | MRR | Hits@1 | Hits@10 |
|---|---|---|---|
| Local-only (client 0) | 0.0765 ± 0.0073 | 0.0481 ± 0.0083 | 0.1345 ± 0.0029 |
| Centralized | 0.1920 ± 0.0006 | 0.1204 ± 0.0004 | 0.3326 ± 0.0022 |
| FedE（10×10） | 0.1963 ± 0.0013 | 0.1223 ± 0.0019 | 0.3414 ± 0.0017 |

FedE − Centralized 的 MRR 差值：+0.00397 / +0.00280 / +0.00603（范围 +0.0028 ~ +0.0061，均值 +0.0043）。

### N=3/5/10：覆盖率与已覆盖精度（seed=42）

"覆盖率"指 client 0 自有关系命中的 test 三元组占比；"已覆盖精度"只在该子集上评估。数字来源：`data/splits/rel_r{3,5,10}_seed42/split.json`、`logs/transe_local_client0_r{3,5,10}_seed42.json`、`logs/fede_rel_r{3,5,10}_r10x10_seed42.json`。

| N | 每客户端平均关系数 | client 0 覆盖 test（占比） | Local 已覆盖 MRR | FedE 同一子集 MRR | Local 全量 MRR | FedE 全量 MRR |
|---|---|---|---|---|---|---|
| 3 | 79.0 | 6,942 / 20,466 = 33.92% | 0.2393 | 0.2223 | 0.0819 | 0.1957 |
| 5 | 47.4 | 5,022 / 20,466 = 24.54% | 0.1730 | 0.1649 | 0.0433 | 0.1961 |
| 10 | 23.7 | 2,360 / 20,466 = 11.53% | 0.2068 | 0.1974 | 0.0255 | 0.1996 |

结论：全量指标的差距主要来自覆盖失败（未覆盖部分 Local 仅 0.0011–0.0019，等同随机），而在已覆盖关系上 Local 反而比 FedE 更准；联邦的贡献是把可回答范围扩到 100%。

## 已知限制

- **单数据集、单模型**：仅 FB15k-237 + TransE，未测其他数据集或 ComplEx/RotatE/图神经网络。
- **未调参**：所有方法共用固定超参（dim=100、lr=1e-3、batch=1024、neg 1:1、margin=1.0），未按 test 选轮次；绝对数值低于文献中调参后的同数据集结果。
- **未做隐私攻击**：只交换实体嵌入仍存在泄露面（成员/属性推断、嵌入反演），本仓库未做差分隐私或攻击评估。
- **未做横向切分对照**：实体不重叠时实体表无法对齐，FedE 式聚合不适用。
- **统计强度有限**：多 seed 只覆盖 R3（n=3），N 扫描主表为 seed=42（N=10 另有 seed=43 复验）。
- **FedE 略高于集中式约 2%，不作为优势结论**；n=3 未做显著性检验，应读作"持平、稳定小幅领先"。

## 数据来源与引用

详见 [`data/README.md`](data/README.md)。简要说明：

- FB15k-237 出处：Toutanova & Chen, 2015, *Observing the Time Dynamics of Knowledge Base Completion*；数据集通常与 Toutanova et al., 2015, *Representing Text for Joint Embedding of Text and Knowledge Bases* 一并引用。
- 原始下载地址：<https://github.com/DeepGraphLearning/KnowledgeGraphEmbedding/tree/master/data/FB15k-237>
- 本仓库实际使用镜像：`https://hf-mirror.com/datasets/KGraph/FB15k-237/resolve/main/data`（失败时回退到 GitHub raw）。
- 数据仅限研究用途；原始数据来自 Freebase，使用前请自行确认原始许可与 Freebase 条款。
- 若使用本仓库的代码或结果，请引用上述数据集论文，并注明本实验台来源。

## 复现信息

- seed：42 / 43 / 44（切分 seed 与训练 seed 绑定，均写入日志 `config.seed`）。
- 预算：Local-only 100 epoch；Centralized 100 epoch；FedE 10 轮 × 每轮 10 epoch。FedE 与 Centralized 的总三元组遍历量均为 27,211,500。
- 评估：filtered MRR / Hits@1/3/10，filter 集合为 train+valid+test 全部已知真三元组，head/tail 双向平均。
- 完整过程记录与逐轮曲线：[`reports/纵向恢复率实验.md`](reports/纵向恢复率实验.md)；给导师的结论文档：[`reports/纵向联邦KG_实验结论.md`](reports/纵向联邦KG_实验结论.md)。
