# Changelog

本文件记录本仓库的可见变更。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### Changed（2026-12 工作台使用流程修复：按页面从上往下能走完）

- **长任务 job 化**：`POST /api/run/job`、`POST /api/backtest/job` + `GET /api/job`。页面每秒显示
  "已用 X 秒 / 预计约 Y 秒"，不再因网关 30 秒超时显示"HTTP 503"；同参数重复提交复用同一任务，
  回测同时只跑一个（其余排队）。原同步接口保留给切面 / 组织切换。
- **卡片顺序改为 数据槽 → 体检 → 回测 → 名单 → 金额折算**；名单空态和金额卡文案指向"上方回测"，
  回测完成后提供"回到名单看校准列"入口；没打分先回测时明确下一步。
- **修复演示数据任务死锁**，并把演示进度按页面隔离（每次载入返回自己的 `token`），
  第二个人点载入不会换掉第一个人正在等的会话。
- **校准口径跟随人群切面**：证据校准表、每行"回测校准"、证据卡按当前切面显示，补 Wilson 95% 区间列；
  前 200 名改成"换入 X / 换出 Y（保留 Z）"。
- **体检**立刻显示 spinner 并禁用按钮；**组织下钻**支持按编号 / 行业筛选，切面计数跟随下钻。
- **证据文案**：亲属称谓合并为"他的兄弟 / 姐妹"、未成年时投保的历史保单标注"童年保单"、
  移除对业务无含义的"平均相似度"。
- 文档同步刷新行为、耗时（30k 回测约 6–7 分钟）与下钻口径；新增
  `tests/test_workbench.py` 覆盖演示并发与 job 去重。

### Added（2026-12 第四轮：客户挖掘线的同群联邦 + 联邦聚合权重实数）

- **同群联邦最小实验（客户挖掘线，不是 KGE 那条）**：`src/fkgb/mining/federated.py` +
  CLI `fkgb federated-peer` + `experiments/federated_peer/`。把 30,000 人按雇主拆成两家
  虚拟机构（A 对公代发 / B 零售长尾，客户不重叠、公司组各自完整、行业组跨两家），
  对比 A 只用自己明细 / B 只交换每组 `(n, h)` / C 合并明细（上界参照）。3 个数据 seed。
  **结论**：B 与 C 逐位相等（`max|B−C| = 0`），因为 `(n, h)` 是同群通道的充分统计量；
  相对只用自己**没有稳定增益**（合并通道 B−A 在 −0.0027 ~ +0.0134，6 个组合只有 1 个
  95% 区间不含 0）；公司通道在机构 A 上 3/3 小幅为负（−0.002 ~ −0.004，区间都不含 0），
  原因是公司组本来就完整、联邦只把收缩先验换成合并基率。行业通道 3/3 为正但 ≤0.033
  （可靠性 0.9651/0.9569 → 0.9802/0.9804）。
- **交换内容的可复核证据**：载荷 9,495–9,504 字节 / 453 个组键 / 0 个客户号；键全是组织 id；
  组内"谁买了"随机重排后载荷逐字节不变；与一份载荷一致的客户级明细约 10^2302–10^2484 种；
  两家客户交集 0、并集 30,000。**未加噪、未设最小上报阈值**（seed 101/1 各有 2/1 个 `n<5`
  公司组，其中 1 个 `n=1, h=0`），写进限制。
- **联邦 KGE 聚合权重实数**：`fkgb.kge.federated` 新增 `weight_profile` / `aggregation_effect`，
  结果 JSON 的 `aggregation` 字段记录各客户端权重（R3、seed 42、14,541 实体：181,578 /
  181,610 / 181,042，占 33.364% / 33.370% / 33.266%；独占实体 521 / 556 / 184；权重和为 0
  的实体 36 个；每实体最大客户端占比中位数 0.55）与聚合前后位移（第 1 轮全局表
  cosine 0.7317 / 相对 L2 0.8130 → 第 10 轮 0.9916 / 0.1299；客户端上传 vs 聚合后第 10 轮
  相对 L2 0.233–0.255）。产物 `results/logs/fede_rel_r3_r10x10_seed42_weights.json`（重跑
  MRR 0.1958，历史日志 0.1957）。文档同时写明它**衡量什么、不衡量什么**。
- **7 个测试**（`tests/test_federated_peer.py`）：切分不重叠且确定、计数合并与合并明细等价、
  公司组完整 / 行业组跨机构、载荷只有计数且无客户号、组内重排不变、
  `compute_peer_channel` 的统计量重载与本地统计一致、`merge_counts` 求和正确。总计 74 个测试。

### Changed（2026-12 第四轮）

- **`compute_peer_channel` 支持注入 `stats` / `base`**：联邦口径下传入合并后的组计数与合并基率，
  默认路径行为不变（测试与现有结果不受影响）。
- **`docs/overview.md`、`docs/results.md`、`README.md` 的"联邦尚未打通/只有 KGE 那条线"
  说法全部改掉**：现在写清"两条独立的联邦线 + 业务级联邦仍未做"，并在 overview §6.1 与
  results §8 给出 A/B/C 三场景数字；§7 的"下一步"从"同群联邦还没做"改成已做的结论与
  剩下要做的（阈值/噪声、组合权重入联邦、客户对齐）。

### Added（2026-12 第三轮：扩样本到 10 seed + 临界效应量网格）

- **10 seed 重跑（主口径）**：`run_eval.py --seeds 1..10`，生成 + 评估全量重跑（约 50 分钟）。
  新数字：自身 0.644、路径 0.572、公司 0.560、行业 0.591、kNN 0.617、全模型 0.692。
  seed 1–3 的逐 seed 值与旧 3 seed 表**完全一致**，差异全部来自新增 seed 4–10。
- **`paired_stats.py`**：逐 seed AUROC 的配对差值区间（t 区间 df=n−1 + 配对 bootstrap 百分位），
  直接读 `per_seed_metrics.csv`，不重跑实验。10 seed 结果：
  全模型 − 自身 **+0.047 [+0.040, +0.055]**、自身 − 行业 +0.053 [+0.039, +0.068]、
  行业 − 公司 +0.031 [+0.016, +0.046]、路径 − 公司 +0.012 [−0.002, +0.026]（仍跨 0）。
- **`effect_grid.py`（临界效应量网格）**：扫 `industry_effect_sd`（8 个点、单 seed、同种子配对），
  每个点重新生成 30,000 人并重跑回测，插值出"同群·行业 AUROC = 自身 AUROC"的交点。
  产物 `results/effect_grid.json|md`。**只测量、不为过线调参**。结果：seed 1 的差值曲线在
  sd≈2.84（logit sd 1.72）与 sd≈3.39（2.05）两次穿越 0，峰值优势只有 +0.009；在 sd=3 补跑
  seed 2/3 得 +0.063 / −0.018（`results/effect_grid_seed23.md`），说明**交点只能报量级
  （2.5–3.5 倍基线），且这个量级对应 18%–99% 的行业采纳率跨度、业务上不可信**。
- **`results/seed_1_3/`**：旧 3 seed 的全部产物原样留档（`results.json`、`tables.md`、
  `per_seed_metrics.csv`、`channel_health.csv`、`subgroups.csv`），配
  `results/paired_diffs_seed_1_3.md`，与新主结果并列标注口径。

### Changed

- **给 df=2 的"待办"结案**：旧文档写"需要 ≥10 个 seed 才谈得上验证 +0.047"。已完成：
  10 seed 下区间从 [+0.001, +0.093]（df=2）收窄到 **[+0.040, +0.055]**（df=9），
  下界不再贴边，"全模型比自身强"可以写成已验证（限定在合成生成器内）。
- **通道排序的表述改了**：旧说法"关系通道彼此排序不可分辨"只在 3 seed 下成立；10 seed 后
  "自身 > kNN > 行业 > 公司"的配对区间都离开 0，只有"路径 vs 公司"仍跨 0。文档按新结论改写。
- **修正旧配对表的两处错误**：①"路径 − 公司"一行符号写反（旧 −0.006 [−0.040, +0.028]，
  实为 +0.006 [−0.028, +0.040]）；②"行业 − 公司 +0.035"是按均值之差算的，配对差值是 +0.034。
  新表统一用逐 seed 配对差值（`paired_stats.py`），旧表只作口径留档。
- **"同一臂在不同 seed 参与数不同"的均值口径写清**：例如 kNN 在 seed 5 权重为 0，
  该臂均值是 9 个 seed 的平均；打乱臂里路径 3/10、公司 6/10、行业 5/10 参与。
- **耗时口径更新**：本轮 10 seed 实测单 seed 生成 120–147 秒、评估 164–189 秒（含零对照
  76–85 秒、通道体检 24–30 秒），合计约 50 分钟；旧 3 seed 档的 95–100 / 114 秒保留标注。

### Added（2026-12 第二轮评审后）

- **组内 AUROC（`group_auc_table` / `within_group_auc`）**：只在同一家公司 / 同一个行业内部
  配对正负例的排序正确率。实测同群通道**在自己的组内恒为 0.500**（候选池里没人持有目标产品，
  leave-one-out 每次减 0，组内同分），而全模型组内为 0.661（公司内）/ 0.658（行业内）。
  回答"同行业里谁先买"，与全局 AUROC 是两个问题。
- **名单提前量（`lead_time_breakdown`）**：top-k 命中者的购买月份分布 + 分段召回。
  seed 101：top 10% 的 164 个命中里 57.9% 的购买发生在第 6 个月及以后，
  四段召回 24.7%–27.7%，没有"全靠后段命中"。
- **按自身分数分层（`stratified_auc`）**：等频五分层后逐层算 kNN 与"保度随机邻居"的 AUC 差。
  结果**否定了"kNN 只对自身信息薄的人有用"**：最低层 +0.054、第 2 层 −0.005、最高层 +0.133，
  没有单调梯度。
- **组织下钻**：工作台可按公司 / 行业下钻（`run_session(..., org=...)`），名单多一列
  "组内名次（名次 / 组内候选数）"，并显示组内候选数、组新单率、收缩前后与可靠性；
  导出跟随当前视图（`ranking_<切面>_<组织>.csv`）。
- **证据校准补 Wilson 95% 区间**：n 相差 4 倍时（2,862 vs 11,595）不能只比倍数，
  要看区间是否重叠。
- **金额折算卡的盈亏平衡反解**：由触达成本 `c` 与单户年化收入 `A` 解出
  `回本所需增量转化 = c/A`，与假设 uplift 并列给缺口；"名单多命中"单独列为
  "识别，不是说服"的参照行。

### Changed

- **撤回"把效应量往上调直到单通道 AUROC ≥0.60"的计划**：那是循环论证（自己出题自己答）。
  改为报"临界效应量"的口径；当时本版尚未跑这个网格。**（已由本文件上方"第三轮"补完：
  网格已跑，见 `results/effect_grid.md` 与 `docs/overview.md` §4.9。）**
- **给 df=2 的配对区间降调**：3 个 seed 检验不了正态假定，`+0.047 [+0.001, +0.093]`
  只当方向性证据，不再写"提升是真的"。**（已由第三轮 10 seed 取代：`+0.047 [+0.040, +0.055]`，
  旧口径只留在 `results/seed_1_3/`。）**
- **说明两套 seed**：数据 seed 101 与评估随机种子 42（工作台固定）是两件事；
  同一份数据用 `evaluate(seed=101)` 重跑时四条通道 AUROC 不变，但随机臂 0.506→0.480、
  行业·归属打乱 0.495→0.510。文档已标注。
- 金额折算卡的"识别 ≠ 说服"写进正文，不再只用一句"这是敏感性讨论"带过。

### Changed（2026-12 之前的记录）

- **潜在客户挖掘按银行真实数据形态重造**：客户 / 关系 / 归属 / 持有四张表；关系只保留
  `guardian` / `joint_account` / `co_borrower` / `policyholder_insured` / `shared_address`
  五种业务单据，角色（母亲、配偶、成年子女）由单据方向与年龄推出。
- **打分从"双通道"扩到四条通道**：自身特征 + 角色感知的家庭路径 + 同群采纳
  （公司、行业**分开打分、分开做零对照**）+ 相似人群 kNN；合并臂 `group` 只保留给旧口径对照。
  中间的"路径 + 同公司/同行业/同画像"双通道写法已作废（当时口径，产物被
  `results/results.json` 的 23 个评测臂替换，"同画像"分组不再是独立通道）。
- **评测改为时间切分 + 三套零对照**：关系打乱、归属打乱、kNN 保度随机邻居；增加通道级
  单变量 AUROC 与 bootstrap 95% 区间；"跳"重新定义为跨过的业务单据数。
- **训练窗口 24 → 12 个月**：训练快照 `cutoff-12`（2022-12），训练标签是之后 12 个月的新增
  持有。旧版 24 个月窗口使 kNN 的"已购者"存量池过小、近邻已购率全是噪声，权重学成负数
  （详见 `experiments/potential_customer/report.md` §4）。
- **行业效应参数上调并解除完全嵌套**：`industry_effect_sd` 0.45 → 1.00、`industry_coef`
  0.60 → 1.10（×`kappa` 0.55，logit sd≈0.605）；15% 雇员的岗位行业 ≠ 用工单位注册行业。
  "行业被公司完全嵌套、logit sd≈0.15"的旧参数作废。
- **新增家庭任务**："父母给孩子买"——候选 = 有未成年子女的家庭（决策人取收入最高的家长），
  标签 = 未来 12 个月该家庭新增一份以未成年子女为被保人的目标产品保单。生成器里是独立
  逐月机制，购买概率随最小子女年龄变化，不是把被保人随机指给孩子。
- **演示数据改为 30,000 人银行四表**（seed 101；24 个行业、429 家公司），4,000 人档保留为
  smoke test；旧的 weak/medium/strong "熟人"示例数据删除。中间版本曾是 4,000 人
  （当时口径，已被 30k 档替代）。
- **主结果表述纠正**（此前几轮的结论按本轮口径改写）：不再是"群体 > 路径 > 自身"。
  3 seed × 30,000 人下自身特征最强（AUROC 0.653）；关系通道都高于随机（kNN 0.626、
  同群·行业 0.594、家庭路径 0.566、同群·公司 0.560），但两两差值区间多对跨 0，
  **排序在当前样本量下不可分辨**；真正的增量是全模型对自身的 +0.047（0.700 vs 0.653，
  配对 95% 区间 [+0.001, +0.093]）。**（这条是 3 seed 口径；第三轮扩到 10 seed 后
  自身 0.644、全模型 0.692、差值 +0.047 [+0.040, +0.055]，旧数字见 `results/seed_1_3/`。）**
- **如实记录的负结果**：Lift@5% 全模型 3.36 vs 自身 3.33，不支持"全模型 > 自身"；
  **kNN 增量≈0**（全模型把邻居换成随机人只从 0.700 降到 0.698，配对区间
  [+0.0006, +0.0041]）；家庭任务全模型 0.665 **低于**自身 0.713（组合权重从个体任务迁移）；
  同群·行业 0.594 差 0.006 未到 0.60 验收线，**没有为此调参**。（数字为 3 seed 口径；
  10 seed 下分别为 3.23 vs 3.13、0.692→0.690、0.656 vs 0.700、0.591 差 0.009。）
- 工作台改为四个数据槽，体检增加覆盖率、公司规模分布、关系类型分布；名单增加证据类型列、
  跳数与样本量；回测支持三套零对照与人群切面。

### Removed

- `fkgb.synth.customer`、`fkgb.mining.customer` 与实验侧 `render_graph.py`、工作台 HTML 副本；
  通用图实验仍使用 `fkgb.graph.relgraph` / `fkgb.features.scoring`。

### Fixed

- **关系类型校验**：`load_bank_inputs` 现在校验关系表 `rel_type` 列。默认严格模式遇到未登记
  的类型直接报错，错误信息列出未知值、CSV 行号、该列取值计数与允许的类型；`--allow-unknown-rel-types`
  （`BankConfig(strict_rel_types=False)`、工作台体检卡片的"宽松模式"勾选框）放行，未知类型按
  兜底权重 0.3 进图，并在体检结果 `rel_type_check` 与工作台关系类型分布表下方列出清单与占比。
  修复前未知类型静默进图、权重走 0.3 兜底，接真实数据时字段写错不会报错。
- **`diagnose_ins_med.py` 训练窗口**：改用 `cutoff - horizon`（12 个月），与 `evaluate()` 同口径；
  旧脚本用 24 个月，跑出的数字与主线结果不可比。重跑后结论方向不变（医疗险同群通道测不出，
  群体 llr 单变量 AUC 0.524 [0.481, 0.568]），但"哪个子通道被置零"随窗口变化：旧窗口公司通道
  置零、行业 +0.027，新窗口公司 +0.032、行业置零。文档里 `group_only 0.479 / 权重 −0.065`
  那组数字来自更早的数据与候选池口径，已标注为不可复现、不再引用。
- 合成银行四表的家庭年龄口径：建户时强制**父母年龄 − 子女年龄 ≥ 18**（第二配偶同样约束）；
  `guardian` 单据必须落在子女满 18 岁之前且监护人当时已成年；子女为父母投保要求
  **父母 ≥ 60 岁、子女成年且有收入记录**。修复前有 133 对亲子（46 对 <14、最小 5 岁，
  涉及 48 张保单）、62 张 guardian 单据、1 张目标产品保单越界，修复后均为 0；
  演示数据（seed 101）与 3 seed 评测按新数据重跑，结论方向不变。（上述计数在当时的
  4,000 人演示档上核对；当前 30k 档用同一套规则生成。）
- `fkgb.kge` 惰性导出：`import fkgb` / `import fkgb.kge` 不再在包初始化阶段强依赖 torch，
  缺 torch 时只在访问 `train_local` / `TransE` 等符号时抛出带安装提示的 `ModuleNotFoundError`。
  （GitHub Actions 首跑暴露：`package` job 未装 extras，`import fkgb.kge.transe` 直接失败。）
- `fkgb.__version__` 与 `pyproject.toml` 同步为 0.2.0。

### Docs

- 统一关系类型校验的说明：`docs/data.md`（`rel_type` 严格/宽松两种模式与错误信息）、
  `docs/workbench-guide.md`（体检卡片的"宽松模式"勾选框与未知类型展示位置）、
  `fkgb.mining.bank` 模块文档。
- 医疗险负结果按 12 个月训练窗重写：`docs/overview.md` §4.6 与已知限制、`docs/methods.md`
  §3（权重非负的示例改成当前可复现的 INS_MED/INS_CI 子通道置零）与 §6；
  `experiments/potential_customer/README.md` 的脚本说明标注训练窗口径。
- 把仍停留在旧口径的文档统一到"30,000 人 / 四条通道 / 训练窗口 12 个月"：
  `docs/methods.md`（通道数量与名称、训练快照、候选池示例、零对照数量、组合公式、通道体检、
  已知弱点）、`docs/architecture.md`（模块接口与数据流、`fkgb mine` 说明）、
  `docs/data.md`（演示档规模、公司/行业数、校验信息与许可状态）、
  `docs/overview.md` 与 `docs/workbench-guide.md`（训练窗口 24 → 12 个月）、
  `experiments/potential_customer/README.md`（同上）、`README.md`（数据流图与文档索引）、
  `experiments/potential_customer/report.md`（§0 的评审核对明确标为旧实现的当时口径）。
- `experiments/potential_customer/config.json` 的参数快照更新到实际重跑值：n=30,000、
  `industry_effect_sd=1.0`、`industry_coef=1.1`、`company_effect_sd=0.65`、
  `company_coef=1.25`、23 个评测臂、训练窗口 `cutoff-12`。
- `docs/environment.md` 的测试数量 41 → 58（`python -m pytest --collect-only` 实测）。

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
  （0.2.0 当时的口径；此后新增银行四表与工作台切面用例，当前共 58 个。）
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
