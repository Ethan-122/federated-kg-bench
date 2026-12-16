# Changelog

本文件记录本仓库的可见变更。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### Changed

- **潜在客户挖掘按银行真实数据形态重造**：客户 / 关系 / 归属 / 持有四张表；关系只保留
  `guardian` / `joint_account` / `co_borrower` / `policyholder_insured` / `shared_address`
  五种业务单据，角色（母亲、配偶、成年子女）由单据方向与年龄推出。
- 打分改为双通道：角色感知的家庭路径 + 同公司/同行业/同画像持有率（小样本收缩 +
  leave-one-out），与客户自身特征标准化后组合；解释区分路径证据与群体证据。
- 评测改为时间切分（训练窗口学权重、评估窗口只验一次）+ 关系打乱 / 归属打乱两个零对照，
  并增加组织口径的特异性检验；"跳"重新定义为跨过的业务单据数。
- 工作台改为四个数据槽，体检增加覆盖率、公司规模分布、关系类型分布；名单增加证据类型列、
  跳数与样本量；回测支持两个零对照。
- 演示数据改为 4,000 人银行四表（含 truth 与两个零对照文件），旧的 weak/medium/strong
  "熟人"示例数据删除。

### Removed

- `fkgb.synth.customer`、`fkgb.mining.customer` 与实验侧 `render_graph.py`、工作台 HTML 副本；
  通用图实验仍使用 `fkgb.graph.relgraph` / `fkgb.features.scoring`。

### Fixed

- 合成银行四表的家庭年龄口径：建户时强制**父母年龄 − 子女年龄 ≥ 18**（第二配偶同样约束）；
  `guardian` 单据必须落在子女满 18 岁之前且监护人当时已成年；子女为父母投保要求
  **父母 ≥ 60 岁、子女成年且有收入记录**。修复前有 133 对亲子（46 对 <14、最小 5 岁，
  涉及 48 张保单）、62 张 guardian 单据、1 张目标产品保单越界，修复后均为 0；
  演示数据（seed 101）与 3 seed 评测按新数据重跑，结论方向不变。
- `fkgb.kge` 惰性导出：`import fkgb` / `import fkgb.kge` 不再在包初始化阶段强依赖 torch，
  缺 torch 时只在访问 `train_local` / `TransE` 等符号时抛出带安装提示的 `ModuleNotFoundError`。
  （GitHub Actions 首跑暴露：`package` job 未装 extras，`import fkgb.kge.transe` 直接失败。）
- `fkgb.__version__` 与 `pyproject.toml` 同步为 0.2.0。

## [0.2.0] - 2026-12-15

工程化重构：从"调研 + 脚本"收敛为一个可安装、可复现、可测试的纵向联邦知识图谱系统。
（同一日期内的多次提交合并记录在此。）

### Added

- **可安装包 `fkgb`**（src 布局 + `pyproject.toml`）：`kge`（TransE 本地训练、FedE 实体表聚合）、
  `graph`（RelGraph、多跳路径枚举、解释渲染）、`features`（特征矩阵与 HistGB 打分）、
  `mining`（打分 → 名单 → 解释 → 关系质量诊断）、`eval`（Lift/AUROC、时间切分、零对照、
  前段选 k 后段验）、`synth`（合成同配图与合成客户）、`workbench`（本地 HTTP 工作台），
  以及统一入口 `fkgb <子命令>`。
- **六个实验目录**（`experiments/`）：每个含 README（问题 / 方法 / 复现命令 / 结果表）、
  `config.json` 参数快照与 `results/`；`bench/` 并入 `fb15k237_vertical_fede/`。
- **测试**：41 个用例覆盖路径搜索、Lift、时间切分、联邦聚合与联邦切分（`tests/`）。
- **文档**：`docs/architecture.md`、`methods.md`（防泄漏 / 三种零对照 / 选 k 口径）、
  `data.md`（来源、体积、sha256、许可）、`results.md`（含负结果与"数字—产物"对照）、
  `environment.md`（版本表与版本敏感性）。
- **`constraints.txt`**：钉死跑出结果的依赖版本。
- **`CHANGELOG.md`**、**GitHub Actions CI**（`.github/workflows/ci.yml`）。
- **`LICENSE`**：Apache-2.0（`Copyright 2026 Ethan-122`）。
- **`experiments/fb15k237_vertical_fede/run_all.ps1`**：`run_all.sh` 的 Windows 等价入口
  （参数一致，UTF-8 with BOM 以适配 PowerShell 5.1）。

### Changed

- `bench/src/*` 的训练与切分逻辑迁入 `fkgb.kge` / `fkgb.data`，旧脚本删除；RNG 流与原实现一致，
  同 seed 结果不变。
- 实验脚本改为薄封装，实现统一走 `fkgb.*`（`engine.py` / `workbench.py` / `run_eval.py` 等入口名保留）。
- `real_anchor` 的名单指标改用 `fkgb.eval.lift.topk_lift`；`relation_sensitivity` 的建图与指标
  改用 `fkgb.synth` / `fkgb.eval`；`relation_lift_exp` 的零对照改用 `fkgb.eval.nullcontrol`。

### Fixed

- **`real_anchor` 在 sklearn ≥ 1.6 上崩溃**：B3 臂的邻居坏账字段 100% 缺失，全 NaN 列触发
  `ValueError: window shape cannot be larger than input array shape`；现在 `oof_predict`
  按训练折丢弃全缺失列。
- **工作台资源定位**：`ASSET_ROOT` 优先当前目录的 `experiments/potential_customer`，
  再回退包内目录，并支持 `FKGB_DEMO_ROOT` 覆盖。
- **PowerShell 入口**：无 BOM 的 UTF-8 脚本会被 PowerShell 5.1 按 ANSI 解析导致语法错误，
  `run_all.ps1` 现以 BOM 保存；并自动探测 `$env:PYTHON` > `python` > `py`。

### Removed

- **调研/论文类内容整体移出仓库**：`docs/research/`（9 篇）删除，README 与 `docs/` 内的相关
  链接与"降权"说明一并清理；本地 `KG/论文/`（119 MB）与 `KG/` 顶层 13 篇调研 md 删除。
- **数据移出版本库**：FB15k-237 原始文件与切分（31 个文件、约 34 万行）不再跟踪，
  改由 `fkgb prepare-data` / `make-splits` 下载生成并校验 sha256（本地重建的 `rel_r3_seed42`
  与旧文件字节一致）。
- 已被包取代的 `bench/src/*`、`bench/logs/quick/`、各实验 `out/`、`__pycache__`、
  `.screenshots`、合成 demo 数据等可再生文件。

### Verified

- `potential_customer` 全量重跑：4904 个数值与旧产物完全一致；
  `relation_sensitivity`：6519 个一致；`sparse_splice` 核心一档：87 个一致，
  `select_verify.csv` 逐字节一致。
- `real_anchor` 全量重跑：216/656 个数值变化，归因为 sklearn 版本（用原始脚本加同一补丁对照，
  与重构后脚本差异为 0），结论方向不变；详见 `experiments/real_anchor/results/repro_check.md`。
- `relation_lift_exp`（DGraphFin）**无法验证**：数据 769 MB 不入库，本机没有，重构后未重跑。

## [0.1.0] - 2026-12-02

### Added

- `relation_sensitivity`：合成同配强度扫描（ρ 0.0–0.9）与零对照。
- `relation_lift_exp`：DGraphFin 关系增益分解与保度随机重连对照。

## [0.0.1] - 2026-11-08

### Added

- 纵向联邦知识图谱实验台雏形：FB15k-237 按关系切分 + TransE 本地训练 + FedE 聚合，
  以及可行性调研与文献整理（后续已于 0.2.0 移出仓库）。
