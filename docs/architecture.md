# 架构说明

## 一句话

`fkgb` 是一个**纵向联邦知识图谱**实验系统：实体（客户）空间跨机构共享，关系按机构互斥切分；
在此设定下研究三件事——联邦嵌入训练能否替代集中式、多跳关系特征能否带来名单增益、
以及增益是真信号还是度数/泄漏造成的假象。

## 模块分层

```mermaid
flowchart TD
    CLI[fkgb.cli] --> DATA[fkgb.data<br/>下载/校验/切分]
    CLI --> KGE[fkgb.kge<br/>TransE + FedE 聚合]
    CLI --> MINE[fkgb.mining<br/>打分→名单→解释]
    CLI --> WB[fkgb.workbench<br/>HTTP 服务]
    CLI --> SYN[fkgb.synth<br/>合成数据]

    MINE --> FEAT[fkgb.features<br/>特征矩阵 + HistGB 打分]
    MINE --> GRAPH[fkgb.graph<br/>关系图/路径枚举/解释渲染]
    MINE --> CFG[fkgb.config<br/>EngineConfig]

    FEAT --> GRAPH
    FEAT --> CFG
    GRAPH --> CFG

    KGE --> DATA
    SYN --> EVAL[fkgb.eval<br/>Lift/AUROC/时间切分/零对照]
    SYN --> GRAPH
    EVAL -.被 experiments 引用.-> EXP[experiments/*]
    KGE -.-> EXP
    MINE -.-> EXP
```

依赖是单向的：`config` 最底层 → `graph` → `features` → `mining`；`eval` 与 `synth` 只依赖
numpy / sklearn；`kge` 只依赖 `data` 与 torch。`import fkgb` 不会拉起 torch。

## 代码落位

| 关注点 | 模块 | 主要接口 |
|---|---|---|
| 联邦训练与聚合 | `fkgb.kge.federated` | `entity_occurrence`、`aggregate`、`run_federated` |
| KGE 本地训练与检索评估 | `fkgb.kge.transe` | `TransE`、`train_local`、`evaluate`、`build_filters` |
| 数据下载与切分 | `fkgb.data` | `prepare`、`relation_split`、`make_splits` |
| 图与路径搜索 | `fkgb.graph.relgraph` | `RelGraph`、`compute_relation_features`、`holder_distances`、`enumerate_paths` |
| 解释图渲染 | `fkgb.graph.render` | `render` |
| 特征与打分 | `fkgb.features.scoring` | `load_inputs`、`build_design_matrix`、`fit_and_score`、`rank_candidates` |
| 名单/解释/诊断 | `fkgb.mining.customer` | `run`、`build_explanations`、`diagnostics` |
| 评估 | `fkgb.eval.lift` / `.timesplit` / `.nullcontrol` | `lift_at_k`、`evaluate_periods`、`filter_as_of`、`select_k_verify`、`shuffle_edges` |
| 合成数据 | `fkgb.synth.assortative` / `.customer` | `build_simple_graph`、`make_population`、`generate` |
| 工作台 | `fkgb.workbench.app` | `serve`（HTTP 单页服务） |

## 一次挖掘的数据流

```mermaid
flowchart LR
    C[customers.csv] --> L[load_inputs]
    R[relations.csv] --> L
    H[holdings.csv] --> L
    L --> G[RelGraph]
    G --> F[compute_relation_features<br/>1..k 跳可达/持有者/路径权重]
    L --> D[设计矩阵<br/>自身特征 + 关系特征]
    F --> D
    D --> M[HistGradientBoosting]
    M --> S[候选客户分数]
    S --> N[ranking.csv]
    S --> P[enumerate_paths<br/>最多 k 跳简单路径]
    P --> E[explanations.csv/json<br/>句子 + 边行号]
    G --> Q[diagnostics.json<br/>逐关系类型持有同配性]
```

## 实验与代码的关系

`experiments/` 下每个目录只放**该实验特有的编排**（数据装载、分臂、报表、图），
可复用的实现一律来自 `src/fkgb`。因此修一个指标口径不需要在多个实验里改代码。

```
experiments/
├── fb15k237_vertical_fede/   # 联邦 KGE 主实验
├── relation_sensitivity/     # 合成同配敏感性（用 fkgb.synth + fkgb.eval）
├── relation_lift_exp/        # DGraphFin 关系增益 + 零对照（用 fkgb.eval）
├── potential_customer/       # 多跳挖掘 + 工作台（用 fkgb.mining/graph/features）
├── real_anchor/              # Berka 真实共同账户（用 fkgb.eval.lift）
└── sparse_splice/            # Pokec + Santander 拼接（用 fkgb.mining + fkgb.eval）
```

## 向后兼容

原有入口保留为薄封装，命令行与函数名不变：

| 旧入口 | 现在 |
|---|---|
| `bench/src/transe.py` | `python -m fkgb.cli train` |
| `bench/src/fede.py` | `python -m fkgb.cli federated` |
| `bench/src/prepare_data.py` / `make_splits.py` | `fkgb prepare-data` / `fkgb make-splits` |
| `potential_customer/engine.py` | 同名薄封装，`import engine` 仍可用（转发到 `fkgb`） |
| `potential_customer/workbench.py` | 同名薄封装 → `fkgb.workbench.app` |
| `potential_customer/render_graph.py` | 同名薄封装 → `fkgb.graph.render` |
