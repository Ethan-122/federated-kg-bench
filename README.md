# federated-kg-bench

[![CI](https://github.com/Ethan-122/federated-kg-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Ethan-122/federated-kg-bench/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**本仓库报告单机构基线与两条联邦线**：银行四张表（客户 / 关系 / 归属 / 持有）的主结果是单机构视角；
联邦侧有两条**互相独立**的线——联邦 KGE（只交换实体表示的纵向联邦训练）与
**同群联邦最小实验**（两家虚拟机构只交换每组 `(n, h)` 两个整数，`experiments/federated_peer`）。
两者的结论一致：联邦买到的是覆盖面/口径，不是精度。**业务意义上的联邦挖掘仍未实现**：
客户空间跨机构对齐、关系与持有分散在不同机构、模型参数联邦训练都还没有做。

> **项目总览**（问题、路线、已验证的数字与边界）：[docs/overview.md](docs/overview.md)
> · **工作台操作指南**：[docs/workbench-guide.md](docs/workbench-guide.md)
> · **结果总览（含负结果）**：[docs/results.md](docs/results.md)

主结果回答两个单机构问题，联邦侧的两个问题由独立实验回答，负结果一并报告：

1. 关系证据能不能比"只用客户自身特征"更准地找出潜在客户？
2. 如果能，增益是来自**关系/组织内容**，还是只是**度数/连接规模**或泄漏造成的假象？
3. （联邦 KGE 实验）只交换实体表示的联邦训练，能不能替代集中式训练的可用性？代价是什么？
4. （同群联邦最小实验）同群采纳通道只交换计数，离"合并明细"有多远、离"只用自己"又强多少？

潜在客户挖掘已按银行真实数据形态重造：客户 / 关系 / 归属 / 持有四张表，关系是业务单据
（未成年开户、联名账户、共同借款、保单、同住地址）的副产品；打分走四条证据通道：
**自身特征**、**角色感知的家庭路径**、**同公司/同行业分开收缩的近 12 个月新单率**、
**相似人群 kNN**，再与自身特征一起排序，并给出"只用自身 / 只用关系 / 全模型"的反事实分数。

> 一句话结论：**最强的是客户自身资料（AUROC 0.644）；关系侧通道（同群按公司/行业拆开）
> 都高于随机（0.560–0.617），10 个 seed 下"自身 > kNN > 行业 > 公司"已站得住，只有"路径 vs 公司"
> 仍分不开；真正的增量体现在全模型对自身的 +0.047（0.692 vs 0.644，10 seed 配对区间
> [+0.040, +0.055]，df=9）。**
> 用户最关心的两个场景恰好是弱信号：同群·行业 0.591，差 0.009 未到团队自设的 0.60 参考线；相似人群 kNN
> 单看 0.617，但换成随机邻居后全模型只从 0.692 掉到 0.690。同群通道**在同一组织内部恒为同分**
> （组内 AUROC 0.500：它测"哪个行业更爱买"，不测"同行业里谁先买"），名单的组内排序
> （0.658–0.661）来自自身/路径/相似人群。旧的 3 seed 口径（自身 0.653、全模型 0.700、
> +0.047 [+0.001, +0.093]、df=2）保留在 `experiments/potential_customer/results/seed_1_3/`，
> 只作对照；"行业效应多强才追平自身"的临界值见 `results/effect_grid.md`。联邦 KGE 侧买到的
> 是覆盖面、不是精度；同群联邦最小实验里"只交换计数"与"合并明细"**逐位相等**（AUROC 差 0），
> 但相对"只用自己"的增益在 3 个 seed 上不稳（合并通道 −0.003 ~ +0.013），详见
> [docs/results.md](docs/results.md) §8。

## 这是什么

- `src/fkgb`：可安装的 Python 包（联邦训练与聚合、图与路径搜索、特征与打分、
  评估口径、合成数据、工作台）。
- `experiments/`：7 个实验，每个目录一份 README（问题 / 方法 / 复现命令 / 结果表）、
  配置与 `results/`。
- `docs/`：项目总览、工作台操作指南、架构、方法（防泄漏 / 零对照 / 选 k）、数据要求、
  结果总览、环境与版本；变更记录见 [CHANGELOG.md](CHANGELOG.md)。

## 架构

```mermaid
flowchart TD
    CLI[fkgb.cli] --> DATA[fkgb.data<br/>下载 / 校验 / 联邦切分]
    CLI --> KGE[fkgb.kge<br/>TransE + FedE 聚合]
    CLI --> MINE[fkgb.mining.bank<br/>路径/群体/自身 → 名单 → 解释]
    CLI --> WB[fkgb.workbench<br/>四数据槽工作台]
    CLI --> SYN[fkgb.synth.bank<br/>银行四表生成]

    MINE --> CFG[fkgb.config<br/>BankConfig]
    MINE --> EVAL[fkgb.eval<br/>Lift / 时间切分 / 零对照]

    FEAT[fkgb.features<br/>通用图特征] --> GRAPH[fkgb.graph<br/>关系图 / 路径枚举]
    FEAT --> CFG
    GRAPH --> CFG

    SYN --> EVAL
    KGE --> DATA

    EVAL -.-> EXP[experiments/*]
    KGE -.-> EXP
    MINE -.-> EXP
```

一次挖掘的数据流：

```
customers.csv ┐
relations.csv ├─→ load_bank_inputs ─→ 四条通道的原始分数
affiliations  ┤                     （家庭路径 / 同群·公司 / 同群·行业 / 相似人群 kNN / 自身）
holdings.csv  ┘                     └─→ 标准化 + 组合 → 名单
                                        ├─→ ranking.csv
                                        ├─→ explanations.csv/json（路径句子 + 同群样本量/倍数）
                                        └─→ diagnostics.json（覆盖率/公司规模/关系类型）
```

模块边界与依赖方向见 [docs/architecture.md](docs/architecture.md)。

## 快速开始

### 0) 最短路径：装包 → 起服务

```bash
python -m pip install -e .
python -m fkgb.workbench --port 7861
```

浏览器打开 **http://127.0.0.1:7861/**，点"载入演示数据"即可。默认载入 **30,000 人**演示四表；
首次生成约 95–100 秒，页面会显示进度条与已用秒数（不会白屏）。需要快速自检时在演示数据下拉框
选 **4,000 人（smoke test）**。演示数据不入库，由工作台按需生成到
`experiments/potential_customer/data/demo/bank30k` 与 `.../bank4k`（`FKGB_DEMO_DIR` 可覆盖 30k 目录）。

> Windows 下把 `python` 换成 `py`（如 `py -m pip install -e .`、`py -m fkgb.workbench --port 7861`）；
> 若端口被占用加 `--port 7866`。

四槽载入、体检、目标产品与跳数、名单与四类证据、反事实列与人群切面、**组织下钻（按公司/行业
看组内名次）**、证据校准（带 Wilson 区间）、金额折算卡与**盈亏平衡反解**、已覆盖清单、
回测（含组内 AUROC / 提前量 / 分层）与导出、停止与排障见
[docs/workbench-guide.md](docs/workbench-guide.md)。打分与回测是后台 job：页面每秒显示"已用 X 秒 /
预计约 Y 秒"，不会因网关 30 秒超时失败；提交与轮询都带退避重试，同参数重复点击复用同一个任务
（后端按 `request_id` 幂等），回测结束会预热同一份拟合快照，紧接着打分约 2 秒。

> **公网演示实例（面向外部访问者）的已知限制**：同一标签页刷新会复用会话，四张表仍在、
> 体检会自动重跑，但名单要重新点一次**打分并生成名单**（回测已预热拟合快照时约 2 秒）；当前是**单口令共用**
> （所有访问者同一个 Basic Auth 口令）、**无速率限制**、**会话保存在服务进程内存中**（服务重启即清空；
> 空闲 2 小时或超过 12 个会话会清理，有任务在跑的会话不清理）；HTTPS 证书由平台维护，证书轮换
> 期间可能短暂提示不安全。
> 请勿压测或并发跑大任务；演示数据生成全实例串行排队，各页面使用自己的会话。
> **多人同时使用**：3–5 人同时演示是安全的；5 人同时冷打分各约 80–90 秒（16 核本机，核少更慢），
> 回测全局串行排队，期间体检约慢 3 秒。**导出链接带会话号，转发链接等于把该会话交给对方**，
> 只转发 CSV 文件本身。实测口径与其余限制见
> [docs/workbench-guide.md §1.4](docs/workbench-guide.md#14-公网演示实例的已知限制)。

完整依赖与全部测试：

```bash
pip install -e ".[all]"     # numpy/pandas/scikit-learn + torch/scipy/matplotlib/pytest
python -m pytest -q         # 82 个测试：路径搜索 / Lift / 时间切分 / 银行四表 / 工作台切面、并发与 job 幂等 / 联邦聚合 / 切分 / 同群联邦计数协议（未装 torch 时 75 个）
```

### 1) 联邦 KGE 主实验（FB15k-237 + TransE）

```bash
# 链路自检：epochs=2、rounds=2，约 30-60 秒（结果写 results/logs/quick/）
bash experiments/fb15k237_vertical_fede/run_all.sh --quick

# 完整复现：3 seed × N=3/5/10，约 60-75 分钟
bash experiments/fb15k237_vertical_fede/run_all.sh
```

Windows 下用等价入口（参数完全相同，实测通过）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File experiments\fb15k237_vertical_fede\run_all.ps1 --quick
```

数据在首次运行时下载并按 sha256 校验（见 `experiments/fb15k237_vertical_fede/data/README.md`）。

### 2) 银行四表挖掘 + 工作台

```bash
# 生成 30,000 人演示数据（四表 + truth + 两个零对照；约 100 秒）
python experiments/potential_customer/synthetic.py \
  --out-dir experiments/potential_customer/data/demo/bank30k --seed 101 --n 30000

# 4,000 人 smoke test 档（可选）
python experiments/potential_customer/synthetic.py \
  --out-dir experiments/potential_customer/data/demo/bank4k --seed 101 --n 4000

# 命令行：四通道打分 + 名单 + 解释 + 体检（也可以用 fkgb synth 生成）
python -m fkgb.cli mine \
  --customers experiments/potential_customer/data/demo/bank30k/customers.csv \
  --relations experiments/potential_customer/data/demo/bank30k/relations.csv \
  --affiliations experiments/potential_customer/data/demo/bank30k/affiliations.csv \
  --holdings experiments/potential_customer/data/demo/bank30k/holdings.csv \
  --target-product INS_CI --max-hops 2 --out-dir /tmp/pc/out

# 工作台（四槽 / 体检 / 反事实名单 / 人群切面 / 证据校准 / 金额折算卡 / 时间切分回测）
python -m fkgb.workbench --port 7861
```

工作台默认演示档是 30,000 人（`bank30k`），4,000 人（`bank4k`）保留为 smoke test；
两档都可以不预先生成，由工作台首次载入时自动生成并显示进度。也可以用四个上传槽
换成自己的 CSV（列名会自动映射）。完整操作流程、四类证据的读法、口径与排障见
[docs/workbench-guide.md](docs/workbench-guide.md)。

### 3) 同群联邦最小实验（两家虚拟机构，只交换计数）

```bash
# 3 个数据 seed（101 用仓库里的 30k 演示档，1/2 现场生成到系统临时目录），约 20 分钟
python experiments/federated_peer/run_experiment.py --bootstrap 1000

# 单次运行 / 换数据：A 只用自己明细、B 只交换每组 (n, h)、C 合并明细（上界参照）
python -m fkgb.cli federated-peer \
  --data-dir experiments/potential_customer/data/demo/bank30k --as-of 2023-12 \
  --out experiments/federated_peer/results/seed_101.json \
  --report experiments/federated_peer/results/tables_seed_101.md
```

切分规则、协议、隐私检查与"矩阵意义 vs 业务意义上的联邦"的区分见
[experiments/federated_peer/README.md](experiments/federated_peer/README.md) 与
[docs/methods.md](docs/methods.md)「同群通道的联邦口径」。

### 4) 其它实验

| 实验 | 命令 |
|---|---|
| 关系强度敏感性 | `python experiments/relation_sensitivity/run_experiment.py --out-dir experiments/relation_sensitivity` |
| DGraphFin 关系增益 | `python experiments/relation_lift_exp/run_experiment.py --data dgraph.npz --out-dir experiments/relation_lift_exp/logs` |
| Berka 真实锚点 | `python experiments/real_anchor/run_experiment.py --data-dir experiments/real_anchor/data/berka --out-dir experiments/real_anchor/results` |
| Pokec 拼接 | `python experiments/sparse_splice/01_graph.py` → `02_splice.py` → `03_eval.py` → `04_diagnose.py` |

## 实验结果一览

**负结果与正结果并列列在这里，不挑好看的。**

| # | 实验 | 结论 | 关键数字 |
|---|---|---|---|
| 1 | 联邦 KGE（FB15k-237） | **买到覆盖，不是精度** | 覆盖 33.9%→100%；FedE 0.1963 vs Centralized 0.1920（+0.0043，n=3 未检验）；在 client 0 自有关系上 Local 0.2393 反而 > FedE 0.2223 |
| 2 | 关系强度敏感性（合成） | 同配要过 0.4–0.6 才有实质增益 | 临界 ρ*≈0.159（逐 seed 0.05/0.30/0.13，噪声大）；零对照 D−B 恒为 −0.011 |
| 3 | DGraphFin 关系增益 | **83% 增益与关系内容无关** | AUROC 0.7132→0.7901，但随机重连臂仍 0.7774；只加度数就到 0.7794 |
| 4 | Pokec + Santander 拼接 | 真实社交图同配不够 | 自身特征 Lift@5%=5.00，加关系 4.74–5.04；前段选 k 有 5/6 次选到 k=0，唯一非零选择在后段归零 |
| 5 | Berka 真实共同账户 | **测不出邻居内容信号** | 唯一增量是"有无共同账户邻居" AUROC +0.0125；邻居坏账 100% 缺失；保度重连后指标完全不变 |
| 6 | 银行四表四通道挖掘（合成，**单机构基线**） | **自身最强；关系通道都高于随机，"自身 > kNN > 行业 > 公司"站得住；kNN 增量≈0；同群无组内分辨力** | **10 seed** × n=30,000：self 0.644、lookalike 0.617、peer_industry 0.591、path 0.572、peer_company 0.560、full 0.692（对自身 **+0.047，配对区间 [+0.040, +0.055]，df=9**）；Lift@5% 3.23 vs 3.13（7/10 seed 更高，区间跨 0）；零对照：kNN 随机邻居 0.498、全模型换随机邻居 0.690、归属打乱后行业 0.508 / 公司 0.498、关系打乱后路径臂 7/10 置零。旧 3 seed 口径（self 0.653、full 0.700、+0.047 [+0.001, +0.093]）留在 `results/seed_1_3/`。临界行业效应量见 `results/effect_grid.md`。单 seed 101 新增口径：**组内 AUROC 同群 0.500 / 全模型 0.658–0.661**、命中者 57.9% 的购买在第 6 个月及以后 |
| 7 | 业务侧 A/B（历史） | **负增益** | 行级 AUROC 0.9049→0.8987，客户级 P@5% 0.2975→0.2837 |
| 8 | 同群联邦（两家虚拟机构，合成 30k，**3 数据 seed**） | **只换计数 = 合并明细（差 0）；但相对"只用自己"没有稳定增益** | B vs C 的分数差 `max|Δ| = 0`（三通道全部 0.0）；B−A 合并通道：机构 A −0.0027 / −0.0026 / +0.0025，机构 B −0.0016 / +0.0050 / +0.0134（仅 1 个区间不含 0）；公司通道在机构 A 上 3/3 为负（−0.002 ~ −0.004，区间都不含 0），因为公司组本来就完整、联邦只换了基数（2.31–2.84% → 2.85–3.13%）；交换载荷 9.5 KB / 453 个组键 / 0 个客户号；行业组可靠性 0.957–0.965 → 0.980 |

每个数字的来源文件见 [docs/results.md](docs/results.md) 的"数字与产物对照"表。

## 目录结构

```
federated-kg-bench/
├── pyproject.toml
├── constraints.txt            # 跑出结果的依赖版本
├── CHANGELOG.md               # 变更记录
├── LICENSE                    # Apache-2.0
├── .github/workflows/ci.yml   # pytest + 打包冒烟
├── src/fkgb/                  # 可安装包
│   ├── data/                  # FB15k-237 下载校验、联邦切分
│   ├── kge/                   # TransE、FedE 聚合
│   ├── graph/                 # 关系图、路径搜索、解释渲染
│   ├── features/              # 特征矩阵与打分
│   ├── mining/                # 银行四表四通道挖掘管线 + 同群联邦（只交换 n,h）
│   ├── eval/                  # Lift/AUROC、时间切分、零对照
│   ├── synth/                 # 合成图与银行四表生成
│   ├── workbench/             # 本地工作台服务（含单页界面）
│   └── cli.py                 # fkgb prepare-data|make-splits|train|federated|mine|federated-peer|synth|workbench
├── experiments/
│   ├── fb15k237_vertical_fede/    # 联邦 KGE 主实验
│   ├── federated_peer/            # 同群联邦最小实验（两家虚拟机构，只交换计数）
│   ├── relation_sensitivity/      # 合成同配敏感性
│   ├── relation_lift_exp/         # DGraphFin 关系增益 + 零对照
│   ├── potential_customer/        # 银行四表四通道挖掘 + 工作台 + 演示数据
│   ├── real_anchor/               # Berka 真实共同账户
│   └── sparse_splice/             # Pokec + Santander 拼接
├── docs/
│   ├── overview.md            # 项目总览：问题 / 路线 / 数字 / 边界
│   ├── workbench-guide.md     # 工作台操作、反事实/切面/证据校准/金额折算与排障
│   ├── architecture.md        # 模块分层与依赖方向
│   ├── methods.md             # 防泄漏 / 零对照 / 四条通道 / 指标口径
│   ├── data.md                # 数据来源、许可与校验
│   ├── results.md             # 结果总览与"数字 → 产物"对照
│   └── environment.md         # 版本与复现环境
└── tests/
```

## 数据：不入库

本仓库**不提交任何原始数据、派生数据或中间产物**。版本库里只有下载/生成脚本与校验信息
（行数、sha256、体积）。首次运行时自动下载并强校验。

| 数据集 | 体积 | 获取 |
|---|---:|---|
| FB15k-237 | ≈23 MB | `fkgb prepare-data`（HF 镜像 → GitHub raw 回退） |
| DGraphFin `dgraph.npz` | ≈769 MB | HF 镜像 `cryoushiwo/DGraph` |
| Berka PKDD'99 | ≈66 MB | 镜像 tar.gz（sha256 `aa623a57…`） |
| SNAP soc-pokec | ≈555 MB | SNAP 官方；画像分段并发下载 |
| Santander 宽表 | ≈17 MB | 仓库所有者提供，不在本仓库 |
| 合成银行四表 / 30,000 人演示 | ≈10 MB | `fkgb synth`、`experiments/potential_customer/synthetic.py` |
| 合成银行四表 / 4,000 人 smoke test | ≈1.8 MB | 同上 |

来源、许可与逐项校验值见 [docs/data.md](docs/data.md)。

## 已知限制

- **单数据集、单模型**：KGE 侧只有 FB15k-237 + TransE，未测 ComplEx / RotatE / GNN。
- **未调参**：三种方法共用固定超参，未按 test 选轮次；绝对数值不可与文献调参结果比较。
- **未做隐私攻击评估**：FedE 交换实体嵌入仍有泄露面（成员推断、嵌入反演）；本仓库只做
  filtered 评估与通信量统计，没有差分隐私实验。
- **未做横向切分训练对照**：实体不重叠时实体表无法对齐，FedE 式聚合不适用
  （`make-splits --mode entity` 只生成切分）。
- **统计强度有限**：多 seed 只覆盖 R3（n=3）；敏感性分析为纯合成；Berka 样本 1,738 人 /
  869 对只能检出大效应。
- **一个实验无法验证**：DGraphFin（`relation_lift_exp`）需要 769 MB `dgraph.npz`，本机没有、
  仓库也不分发，重构后未重跑，其数字仅来自旧的 `logs/*.json`。
- **Berka 数字依赖 sklearn 版本**：重跑（sklearn 1.9.1）与仓库内旧结果有 216/656 个数值不同，
  但"原始脚本 + 同一补丁"与重构后脚本逐项对比差异为 0，说明差异来自 sklearn 版本而非重构；
  结论方向不变。详见 `experiments/real_anchor/results/repro_check.md` 与
  [docs/environment.md](docs/environment.md)。

## 环境与版本

实际跑出结果的版本组合（Windows 11 / CPython 3.14.3）见 [docs/environment.md](docs/environment.md)，
`pip` 复现请用 [constraints.txt](constraints.txt)：

```bash
pip install -e ".[all]" -c constraints.txt
```

数字对 sklearn / xgboost 版本敏感：Berka 重跑在 sklearn 1.9.1 上 AUROC 由 0.9157 变为 0.9167
（同代码同数据，仅版本不同），因此对照旧结果前先核对版本表。

## 持续集成

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) 在 Python 3.10 / 3.12 上跑两个 job。

**远端首跑**：[run 49517426291](https://github.com/Ethan-122/federated-kg-bench/actions/runs/49517426291)
（2026-12-15，`success`，整轮 59 秒；jobs 并行）。

| Job | 耗时 | 内容 | 结果 |
|---|---:|---|---|
| `test (3.10)` | 54s | 装 `.[dev]` → `pytest --ignore=tests/test_federated.py`（35 例）→ 装 `torch 2.14.1+cpu` → `pytest tests/test_federated.py`（7 例） | ✓ |
| `test (3.12)` | 55s | 同上，torch 为 2.15.0+cpu | ✓ |
| `package` | 30s | `python -m build --wheel` → 装 wheel → 导入核心子包（`fkgb.kge` 走惰性导出）→ `fkgb --help` | ✓ |

**最近一次**（上表为首跑）：
[run 49812512999](https://github.com/Ethan-122/federated-kg-bench/actions/runs/49812512999)
（2026-12-16，`success`，提交 `81a66a5`，整轮 104 秒；`test (3.10)` 81s、`test (3.12)` 100s、
`package` 30s）。再前一次 [run 49810873632](https://github.com/Ethan-122/federated-kg-bench/actions/runs/49810873632)
为 87 秒，两次都全绿；判失败的只有首跑的 `package` job。

覆盖：路径搜索、Lift/AUROC、时间切分、零对照、联邦切分、联邦聚合（真跑 2 轮训练）、
同群联邦的计数协议（合并等价 / 载荷无客户号 / 组内重排不变）、wheel 打包与 CLI 入口。
（上表是首跑时的用例数；当前仓库共 82 例，不计 torch 的那部分为 75 例。）

**不覆盖**：需要真实数据集的实验（FB15k-237 训练、Berka 重跑、Pokec 拼接、DGraphFin）
与工作台的 HTTP 交互；这些以本地 `run_all.sh` / `run_all.ps1` 与各实验 README 为准。
CI 用的是「当前最新」依赖而非 `constraints.txt`，所以它验证的是**可移植性**，
不是本仓库数字的可复现性（版本对齐见 [docs/environment.md](docs/environment.md)）。

> 首跑曾失败：`package` job 未装 extras，`import fkgb.kge.transe` 因顶层 `import torch`
> 直接崩。修复方式是把 `fkgb.kge` 改为惰性导出、缺 torch 时给出安装提示（见 CHANGELOG 的
> `Unreleased / Fixed`），没有删测试或跳过步骤。

## 引用

- Toutanova & Chen, 2015, *Observing the Time Dynamics of Knowledge Base Completion*
  （FB15k-237）；建议一并引用 Toutanova et al., 2015。
- DGraphFin、Berka PKDD'99、SNAP soc-pokec 的出处见 [docs/data.md](docs/data.md)。

## 许可

本仓库代码以 **Apache License 2.0** 发布，全文见 [LICENSE](LICENSE)，版权行 `Copyright 2026 Ethan-122`。

数据集不随仓库分发，各自遵循上游许可（FB15k-237 / DGraphFin / Berka PKDD'99 / SNAP soc-pokec），
商用前请自行核对 [docs/data.md](docs/data.md) 中列出的来源与条款。
