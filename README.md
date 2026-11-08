# 纵向联邦知识图谱嵌入的实验与可行性调研

本仓库包含一个可复现的纵向联邦知识图谱嵌入（KGE）实验台，以及围绕"跨机构知识图谱是否可行"的调研与结论文档。实验设定为实体空间全局共享、关系按客户端互斥切分、测试集全局不切分，对应"数据不出域、各机构关系不重叠"的跨机构场景。核心结论是：在 FB15k-237 上，联邦买到的是**覆盖面**（33.9% → 100%），不是已覆盖关系上的精度；同总算力下 FedE 与集中式基本持平（+0.0043 MRR，约 2%，不作为优势结论）。

## 目录说明

```
federated-kg-bench/
├── README.md          # 本文件，仓库级总览
├── bench/             # 实验台（代码、数据、日志、实验报告）
└── docs/              # 可行性调研、文献地图、评估口径与结论文档
```

- `bench/`：TransE 本地训练、关系切分、Local-only / Centralized / FedE 三种对照、一键复现脚本与 14 份实验日志。详见 [`bench/README.md`](bench/README.md)。
- `docs/`：调研与结论，不含论文原文或双语 PDF（版权原因）。文档索引：

| 文档 | 内容 |
|---|---|
| [`联邦知识图谱可行性调研.md`](docs/联邦知识图谱可行性调研.md) | 跨机构 KG 的场景、数据缺口与可行性判断 |
| [`联邦知识图谱P0文献地图.md`](docs/联邦知识图谱P0文献地图.md) | FedE/FedR/FedLU 等核心文献的关系与定位 |
| [`联邦知识图谱精读清单.md`](docs/联邦知识图谱精读清单.md) | 精读论文的问题、方法与可借鉴点 |
| [`阶段小结.md`](docs/阶段小结.md) | 业务 A/B 与学术实验的阶段结论 |
| [`纵向联邦KG_实验结论.md`](docs/纵向联邦KG_实验结论.md) | 实验台的方法、结果、限制与复现信息 |
| [`信息边界结论.md`](docs/信息边界结论.md) | 哪些信息可跨机构、哪些不能 |
| [`关系数据需求清单.md`](docs/关系数据需求清单.md) | 业务落地所需的关系数据与配套条件 |
| [`评估口径核对.md`](docs/评估口径核对.md) | 指标与实验口径的核对记录 |

## 快速开始

在仓库根目录执行（环境：Python 3.10 + torch + numpy，CPU 可跑；详见 [`bench/README.md`](bench/README.md)）：

```bash
# 1) 准备数据（数据已随仓库提交，此步会自动跳过下载）
/opt/sfenv/bin/python bench/src/prepare_data.py

# 2) 链路自检：epochs=2、rounds=2，约 1 分钟
bash bench/run_all.sh --quick

# 3) 完整复现：3 seed × N=3/5/10，约 60–75 分钟
bash bench/run_all.sh
```

`run_all.sh` 是幂等的，quick 结果写入 `bench/logs/quick/`，不会覆盖正式日志。

## 核心结果

三种方法在 R3 切分、三个 seed（42/43/44）上的 MRR 均值 ± 样本标准差：

| 方法 | MRR |
|---|---|
| Local-only（client 0） | 0.0765 ± 0.0073 |
| Centralized | 0.1920 ± 0.0006 |
| FedE（10 轮 × 10 epoch） | 0.1963 ± 0.0013 |

FedE − Centralized 的三个 seed 差值为 +0.00397 / +0.00280 / +0.00603（均值 +0.0043，范围 +0.0028 ~ +0.0061）。三 seed 全为正但幅度小，n=3 未做显著性检验，只表述为"持平并稳定小幅领先"。

**联邦买到的是覆盖，不是精度。** N=3/5/10 下 client 0 只覆盖 33.92% / 24.54% / 11.53% 的 test 三元组；在它自己覆盖的关系上，Local 反而更准（0.2393 vs FedE 0.2223，N=3）。FedE 把覆盖率补到 100%，全量 MRR 为 0.1957 / 0.1961 / 0.1996，未覆盖部分仍有 0.18–0.21；Local 未覆盖部分仅 0.0011–0.0019，等同随机。完整分解见 [`bench/reports/纵向恢复率实验.md`](bench/reports/纵向恢复率实验.md)。

数字来源：`bench/logs/transe_local_client0_r3_seed{42,43,44}.json`、`bench/logs/transe_full_reference_seed{42,43,44}.json`、`bench/logs/fede_rel_r3_r10x10_seed{42,43,44}.json`，以及 `bench/logs/transe_local_client0_r{3,5,10}_seed42.json`、`bench/logs/fede_rel_r{3,5,10}_r10x10_seed42.json`。

## 已知限制

- **业务侧 A/B 为负增益**：用 Santander 现有宽表构造客户—产品二部图并抽取 5 个图特征后，同进程同 seed 的 A/B 未涨反跌（行级 AUROC 0.9049 → 0.8987，客户级 P@5% 0.2975 → 0.2837）。原因是这些特征的原料（持有哪些产品、属于哪个人群、产品共现）宽表里本来就有，没有引入表外关系信息；多出的相关噪声特征分散了树模型的分裂点。详见 [`docs/阶段小结.md`](docs/阶段小结.md)。
- **单数据集、单模型**：仅 FB15k-237 + TransE；未测其他数据集或 ComplEx/RotatE/图神经网络。
- **未调参**：三种方法共用固定超参，未按 test 选轮次；绝对数值不可与文献中调参后的结果直接比较。
- **未做隐私攻击评估**：FedE 交换实体嵌入，实体表本身存在泄露面；本仓库只做 filtered 评估，没有成员推断、嵌入反演或差分隐私实验。
- **统计强度有限**：多 seed 只覆盖 R3（n=3）；N 扫描主表为 seed=42（N=10 另有 seed=43 复验）。
- **未做横向切分对照**：实体不重叠时实体表无法对齐，FedE 式聚合不适用。

## 引用与数据来源

数据为 FB15k-237，出处、镜像与许可说明见 [`bench/data/README.md`](bench/data/README.md)。引用时请引用：

- Toutanova & Chen, 2015, *Observing the Time Dynamics of Knowledge Base Completion*；
- 并建议一并引用 Toutanova et al., 2015, *Representing Text for Joint Embedding of Text and Knowledge Bases*。

数据仅限研究用途；原始数据来自 Freebase，使用前请自行确认原始许可。本仓库暂未添加 `LICENSE` 文件，代码许可待仓库所有者确认后再定。
