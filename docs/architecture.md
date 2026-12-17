# 架构说明

## 一句话

`fkgb` 是一个**纵向联邦知识图谱**实验系统：实体（客户）空间跨机构共享，关系按机构互斥切分。
在此设定下研究三件事——联邦嵌入训练能否替代集中式、关系证据能否带来名单增益、
以及增益是真信号还是度数/泄漏造成的假象。潜在客户挖掘已改为**银行四表**模型：
客户 / 关系 / 归属 / 持有，关系是业务单据的副产品，打分走四条通道
（自身特征、家庭路径、同群采纳（公司/行业分开）、相似人群 kNN）。

## 模块分层

```mermaid
flowchart TD
    CLI[fkgb.cli] --> DATA[fkgb.data<br/>下载/校验/切分]
    CLI --> KGE[fkgb.kge<br/>TransE + FedE 聚合]
    CLI --> MINE[fkgb.mining.bank<br/>自身/路径/同群/相似人群]
    CLI --> WB[fkgb.workbench<br/>四数据槽工作台]
    CLI --> SYN[fkgb.synth.bank<br/>银行四表生成]

    MINE --> CFG[fkgb.config<br/>BankConfig]
    MINE --> EVAL[fkgb.eval<br/>Lift/时间切分/零对照]

    FEAT[fkgb.features.scoring] --> GRAPH[fkgb.graph.relgraph]
    FEAT --> CFG
    GRAPH --> CFG

    KGE --> DATA
    SYN --> EVAL
    EVAL -.被 experiments 引用.-> EXP[experiments/*]
    KGE -.-> EXP
    MINE -.-> EXP
```

依赖是单向的：`config` 最底层；`mining.bank` 只依赖 config / eval / sklearn；
`eval` 与 `synth.bank` 只依赖 numpy / pandas；`kge` 只依赖 `data` 与 torch。
`import fkgb` 不会拉起 torch。`features.scoring` + `graph.relgraph` 仍服务于
`sparse_splice` 这类通用图实验，不再参与银行四表挖掘。

## 代码落位

| 关注点 | 模块 | 主要接口 |
|---|---|---|
| 联邦训练与聚合 | `fkgb.kge.federated` | `entity_occurrence`、`aggregate`、`run_federated` |
| KGE 本地训练与检索评估 | `fkgb.kge.transe` | `TransE`、`train_local`、`evaluate`、`build_filters` |
| 数据下载与切分 | `fkgb.data` | `prepare`、`relation_split`、`make_splits` |
| 银行四表装载 | `fkgb.mining.bank` | `load_bank_inputs`、`diagnostics` |
| 路径通道 | `fkgb.mining.bank` | `compute_path_channel`、`role_of`、`_path_sentence` |
| 同群采纳通道（公司 / 行业分开） | `fkgb.mining.bank` | `compute_peer_channel`（近 12 个月新单率 + 收缩 + leave-one-out；可注入合并后的组计数） |
| 同群联邦（两家机构只交换计数） | `fkgb.mining.federated` | `split_institutions`、`local_group_counts`、`merge_counts`、`run` |
| 相似人群通道 | `fkgb.mining.bank` | `compute_lookalike_channel`（kNN + 保度随机邻居对照） |
| 打分与解释 | `fkgb.mining.bank` | `fit_model`、`apply_model`、`score_candidates`、`build_explanations` |
| 时间切分 + 零对照 | `fkgb.mining.bank.evaluate` | `evaluate`、`_future_labels` |
| 零对照实现 | `fkgb.eval.nullcontrol` | `shuffle_relation_table`、`shuffle_membership_table` |
| 指标 | `fkgb.eval.lift` | `lift_at_k`、`lift_metrics`、`evaluate_periods` |
| 合成银行四表 | `fkgb.synth.bank` | `generate`、`write_null_controls` |
| 通用图实验（旧的通用管线） | `fkgb.graph.relgraph` / `fkgb.features.scoring` | `RelGraph`、`compute_relation_features`、`fit_and_score` |
| 工作台 | `fkgb.workbench.app` | `serve`（四数据槽单页服务） |

## 一次挖掘的数据流

```mermaid
flowchart LR
    C[customers.csv] --> L[load_bank_inputs]
    R[relations.csv] --> L
    A[affiliations.csv] --> L
    H[holdings.csv] --> L

    L --> PC[路径通道<br/>角色感知 DFS，1..k 张单据]
    L --> GC[同群采纳通道<br/>同公司/同行业近 12 个月新单率 + 收缩]
    L --> LK[相似人群通道<br/>kNN 近邻已购率 + 收缩]
    L --> SC[自身特征<br/>客户表 + 本人持有]

    PC --> Z[四条通道标准化 + 组合]
    GC --> Z
    LK --> Z
    SC --> Z
    Z --> S[候选人分数]
    S --> N[ranking.csv]
    S --> E[explanations.csv/json<br/>路径句子 + 同群样本量/倍数 + kNN 相似度]
    L --> Q[diagnostics.json<br/>覆盖率/公司规模/关系类型]
```

## 实验与代码的关系

`experiments/` 下每个目录只放**该实验特有的编排**（数据装载、分臂、报表、图），
可复用的实现一律来自 `src/fkgb`。因此修一个指标口径不需要在多个实验里改代码。

```
experiments/
├── fb15k237_vertical_fede/   # 联邦 KGE 主实验
├── relation_sensitivity/     # 合成同配敏感性（用 fkgb.synth + fkgb.eval）
├── relation_lift_exp/        # DGraphFin 关系增益 + 零对照（用 fkgb.eval）
├── potential_customer/       # 银行四表四通道挖掘 + 工作台
│                             # （用 fkgb.synth.bank / fkgb.mining.bank）
├── federated_peer/           # 同群联邦最小实验：两家机构只交换 (n, h)
│                             # （用 fkgb.mining.federated / fkgb.synth.bank）
├── real_anchor/              # Berka 真实共同账户（用 fkgb.eval.lift）
└── sparse_splice/            # Pokec + Santander 拼接（用 fkgb.mining + fkgb.eval）
```

## 入口与兼容

| 入口 | 说明 |
|---|---|
| `fkgb synth` | 生成合成银行四表（`--out-dir` / `--seed` / `--n`，产物由 `mine` 消费） |
| `fkgb mine` | 四通道打分 + 名单 + 解释 + 体检 |
| `fkgb workbench` | 启动四数据槽工作台 |
| `potential_customer/synthetic.py` | 实验侧生成入口（薄封装 → `fkgb.synth.bank`） |
| `potential_customer/engine.py` | 实验侧引擎入口（薄封装 → `fkgb.mining.bank`） |
| `potential_customer/workbench.py` | 工作台薄封装 → `fkgb.workbench.app` |

旧的"朋友/熟人"三表模型（`fkgb.synth.customer`、`fkgb.mining.customer`）与
`render_graph.py` 已删除；`fkgb.graph.render` 仍在，用于通用图实验的解释渲染。
