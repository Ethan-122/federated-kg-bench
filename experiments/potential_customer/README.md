# 银行四表找潜在客户：四条通道 + 两个任务（合成验证 + 本地工作台）

> **本目录是单机构基线**：四张表来自同一家机构视角，跨机构联邦挖掘尚未实现
> （见仓库根 [`docs/overview.md`](../../docs/overview.md) 第一屏与 §6）。

**问题**：在银行的真实记录形态里（客户 / 关系 / 归属 / 持有），家庭角色的单据链
（"她母亲在 2014 年为她投保过医疗险"）、同公司/同行业的新单率、相似人群的近邻已购率，
分别能带来多少增量？它们是不是只是"有邻居"或"关系多"的度数效应？两个最常被问到的场景
——"同公司/同行业很多人买了 → 没买的是潜客"和"相似父母给孩子买 → 别的相似父母也会买"
——在当前数据里成立吗？

**答案先写**（3 seed × 30,000 人，全部带区间）：

- 最强的是**客户自身资料**（AUROC 0.653）。关系侧通道（同群按公司/行业拆开）都高于随机：
  相似人群 kNN 0.626、同群·行业 0.594、家庭路径 0.566、同群·公司 0.560；**彼此排序在 3 seed 下不可分辨**
  （配对差值区间有多对跨 0）。
- 真正的增量是**全模型对自身的 +0.047**（0.700 vs 0.653，配对区间 [+0.001, +0.093]）。
- **没达到的部分**：行业 0.594 差 0.006 未到 0.60 验收线；kNN 换成随机邻居后全模型只从
  0.700 掉到 0.698（增量≈0）；家庭任务里全模型 0.665 低于自身 0.713。

## 数据模型：关系是业务单据的副产品

四张表（工作台四个数据槽，列名可映射）：

| 表 | 字段 | 说明 |
|---|---|---|
| 客户表 | `customer_id, birth_year, gender, city, occupation, income_band, aum_band, open_date` + 可选家庭阶段 `has_minor_child, n_minor_children, youngest_child_age` | 收入/资产为 1–8 档 |
| 关系表 | `src, dst, rel_type, basis, ts` | `basis` 是来源单据；`ts` 是单据年月 |
| 归属表 | `customer_id, org_type, org_id, start_date, end_date` | `org_type ∈ {company, industry}`；行业是岗位行业档案 |
| 持有表 | `customer_id, product_id, role, amount, start_date, policy_id` | `role ∈ {holder, policyholder, insured}` |

`rel_type` 只有五种：`guardian`（未成年人开户）/ `joint_account`（联名账户）/
`co_borrower`（共同借款）/ `policyholder_insured`（投保人-被保人）/ `shared_address`（同住）。
**没有"父亲/母亲/朋友"这类社会标签**：角色由单据方向、双方年龄与性别推出
（`fkgb.mining.bank.role_of`）。

产品两类：自有理财（`role=holder`）与保险（同一保单号下"投保人 + 被保人"两行）。
默认目标产品 `INS_CI`（重疾险）；候选池把**投保人与被保人都算"已覆盖"**。

## 行为机制（标签从不读取邻居标签）

生成器 `fkgb.synth.bank`。每户有隐藏的家庭倾向 `h_ins` / `h_wealth`，429 家公司与 24 个行业
各有独立随机效应；目标产品的潜指数里含家庭、组织、家庭阶段三类项。

| 机制 | 关键强度参数 | 说明 |
|---|---|---|
| 家庭角色传递 | `h_ins` sd 1.00；父母给未成年子女投保 0.55；夫妻互保 0.12；成年子女给 65+ 父母投保 0.22；`childhood_effect` 1.60 | 家庭倾向沿单据传递 |
| 公司效应 | `company_effect_sd` 0.65、`company_coef` 1.25 | 团险/福利口径 |
| 行业效应 | `industry_effect_sd` 1.00、`industry_coef` 1.10（×κ 0.55 → logit sd≈0.605） | 独立于公司；15% 雇员岗位行业 ≠ 用工单位注册行业，不再完全嵌套 |
| 动态同伴 | `peer_company_coef` 2.00、`peer_industry_coef` 1.50、窗口 12 个月 | 同公司/同行业**近 12 个月新单率**（流量），不是累计存量 |
| 家庭阶段 | 最小子女年龄 0–3 岁 +0.70、4–6 岁 +0.20、7–11 岁 −0.20、12–17 岁 −0.95 | 画像分组不再是 191 个独立随机截距 |

观测到的关系与归属只是这些隐藏变量的**记录痕迹**：父母给孩子投保会产生
`policyholder_insured` 保单，未成年开户会产生 `guardian` 单据，夫妻会有 `joint_account`，
公司/行业归属来自人事记录。邻居的持有状态从不进入别人的标签生成。

## 四条通道 + 两个任务

- **家庭路径**：以候选人为起点沿单据 DFS。终点证据两类——家庭成员曾为 TA 投保过（权重 1.0）、
  家庭成员本人持有目标产品（权重 0.5）；边按关系类型乘角色权重（联名账户 1.0 / 监护人 0.9 /
  投保人-被保人 0.75 / 共同借款 0.55 / 同住 0.2），逐跳乘 0.5，同一终点取最强路径。
- **同群采纳·公司 / ·行业**：两条子通道**分开算、分开体检、分开做零对照**。用近 12 个月新单率，
  小样本收缩 `(h + 20*base)/(n + 20)` 并 leave-one-out；解释里始终带样本量与收缩后倍数。
- **相似人群 kNN**：候选人的特征向量（年龄、收入档、资产档、职业、城市、家庭阶段、行业、
  任职年限）在成年客户池里找 K=50 近邻，输出近邻已购率 / 近邻数 / 平均相似度；零对照是
  **保度随机邻居**（邻居数不变，换成随机人）。
- **自身特征**：客户表 + 本人其他产品持有，逻辑回归输出相对基线的 log-odds。
- **两个任务**：个体任务 = 成年未持有者未来 12 个月本人新增持有；家庭任务 = 有未成年子女的
  家庭未来 12 个月新增一份以未成年子女为被保人的保单（决策人取收入最高的家长）。

四条通道按当前打分快照标准化（截断 ±3），用训练快照（评估切点前 12 个月，标签为窗口内
**新增持有**）学到的权重组合；自身通道的训练特征用 5 折 out-of-fold。路径/同群/相似人群的
权重不允许为负：训练期为负就置零，并标注"该通道本轮不参与"。

**"跳"＝跨过的业务单据数**，不是社交距离：1 跳是"配偶持有 / 母亲为她投保过"，
2 跳是"配偶的母亲"（联名账户 + 保单两张单据），3 跳依此类推。

## 复现

```bash
# 1) 3 seed × 30,000 人：时间切分 + 三套零对照 + 通道体检 + 两张子群表（约 10.5 分钟）
python experiments/potential_customer/run_eval.py --seeds 1,2,3 --n 30000 \
  --out-dir experiments/potential_customer/results

# 2) 生成 30,000 人演示数据（四表 + truth + 三个对照版本）
python experiments/potential_customer/synthetic.py \
  --out-dir experiments/potential_customer/data/demo/bank30k --seed 101 --n 30000

# 3) 4,000 人 smoke test（只做快速自检，不能据此下结论）
python experiments/potential_customer/run_eval.py --seeds 1,2,3 --n 4000 --out-dir /tmp/fkgb_smoke

# 4) 命令行出名单与解释
python experiments/potential_customer/engine.py \
  --customers experiments/potential_customer/data/demo/bank30k/customers.csv \
  --relations experiments/potential_customer/data/demo/bank30k/relations.csv \
  --affiliations experiments/potential_customer/data/demo/bank30k/affiliations.csv \
  --holdings experiments/potential_customer/data/demo/bank30k/holdings.csv \
  --target-product INS_CI --max-hops 2 --out-dir /tmp/pc_demo/out

# 5) 工作台（四个数据槽 / 体检 / 名单证据 / 回测）
python experiments/potential_customer/workbench.py --port 7861
```

## 结果（`results/tables.md`，3 seed 均值 ± 样本标准差）

每 seed 16,773–16,892 名候选、577–687 个窗口内新增持有（基线 3.4%–4.1%）。

| 臂 | AUROC | Lift@5% |
|---|---:|---:|
| `random` | 0.511 ± 0.012 | 1.14 |
| `degree_only` | 0.562 ± 0.021 | 1.34 |
| `self_only` | **0.653 ± 0.010** | 3.33 |
| `path_only` | 0.566 ± 0.016 | 1.49 |
| `peer_company_only` | 0.560 ± 0.026 | 1.78 |
| `peer_industry_only` | 0.594 ± 0.018 | 1.90 |
| `lookalike_only` | **0.626 ± 0.004** | 2.11 |
| `peer_only` | 0.598 ± 0.026 | 2.07 |
| `full` | **0.700 ± 0.008** | **3.36** |
| `full_relations_shuffled` | 0.689 ± 0.005 | 3.37 |
| `full_affiliations_shuffled` | 0.667 ± 0.006 | 3.19 |
| `path_only_relations_shuffled` | 该通道本轮不参与（训练期信号为负） | — |
| `peer_company_only_affiliations_shuffled` | 该通道本轮不参与（训练期信号为负） | — |
| `peer_industry_only_affiliations_shuffled` | 0.510 ± 0.013（3 seed 中 2 个参与） | 1.01 |
| `lookalike_only_random_neighbors` | 0.494 ± 0.007 | 1.00 |
| `full_lookalike_random_neighbors` | 0.698 ± 0.009 | 3.20 |

**读法（正负一起）**：

- 自身特征是最强单通道（0.653）；关系侧通道都高于随机，但两两差值区间在 3 seed 下
  有多对跨 0（例如 行业−公司 +0.035 [−0.020, +0.089]、路径−公司 −0.006 [−0.040, +0.028]），
  **不要给通道排顺序**。
- 全模型 0.700，对自身 +0.047（配对区间 [+0.001, +0.093]）；但 Lift@5% 是 3.36 vs 3.33，
  逐 seed 互有高低（seed 3 全模型 2.91 < 自身 3.58），名单前段命中数没有稳定变好。
- **kNN 的增量≈0**：把邻居换成随机人，全模型只从 0.700 掉到 0.698。kNN 单独 0.626 主要来自
  与自身特征重叠的年龄/收入/资产/家庭阶段。这是本轮最重要的负结果之一。
- 零对照有**特异性**：关系打乱后路径臂训练期翻负被置零（原始分数 0.566→0.547，接近仅度数
  0.562）；归属打乱后公司臂置零、行业降到 0.511；kNN 随机邻居 0.494。全模型对零对照
  不敏感（0.700→0.689/0.667/0.698），因为自身特征贡献最大。
- 度数基线与随机差不了多少（0.562 vs 0.511），"多几条边"本身不是主要来源。

子群（`results/subgroups.csv`）：

- **无任何亲属关系边**（2,435 人 / 59 正例）：行业 0.588 [0.516, 0.666]、kNN 0.620、
  全模型 0.683；公司 0.537 [0.465, 0.612] 方向对但区间跨 0.5（**测不出，不能断言无效**）；
  家庭路径 0.490（这批人只有同住地址弱关系）。
- **父母给孩子买**（3,761 个家庭 / 227 正例）：自身 0.713、kNN 0.622 [0.589, 0.654]、
  公司 0.516、行业 0.498、路径 0.495、全模型 0.665。kNN 达到 0.60 验收线；全模型低于自身，
  因为组合权重是从个体任务迁移的。

完整报告（含参数理由、验收线核对、逐项产物）见 [`report.md`](report.md)。

## 已知限制

- 合成数据，机制强度是设定值（见上表）；真实数据里需要重新估计，结论只给方向。
  行业通道 0.594 是"按当前设定只能到这个水平"，不是行业效应的上界。
- **单机构视角**：四张表同源，跨机构联邦挖掘未实现。
- 3 个 seed；全样本每 seed 约 600 个正例（AUROC 标准误约 0.011），子群只有 59–227 个正例。
  未能检出的效应不能断言不存在。
- 单目标产品（`INS_CI`）、单切点（2023-12）、12 个月评估窗；跨产品/跨地区的稳定性未验证。
- 家庭任务的家庭划分依赖 `joint_account` / `co_borrower` / 共同监护关系；没有这些单据的
  夫妻会被拆成两个家庭。
- 家庭路径的"配偶持有"证据存在幸存者偏差：在切点尚未持有的人里，配偶已持有可能意味着
  自己的独立倾向更低。

## 文件

```
synthetic.py      生成银行四表（实现：fkgb.synth.bank）
engine.py         四通道引擎入口（实现：fkgb.mining.bank）
run_eval.py       3 seed × 时间切分 + 三套零对照 + 通道体检 + 两张子群表
diagnose_ins_med.py  INS_MED 群体通道诊断（12 个月训练窗，与 evaluate() 同口径，可重跑）
workbench.py      工作台入口（实现：fkgb.workbench.app）
report.md         详细报告
results/          results.json / per_seed_metrics.csv / channel_health.csv / subgroups.csv / tables.md
data/demo/bank30k 30,000 人演示四表（生成物，不入库）
data/demo/bank4k  4,000 人 smoke test 四表（生成物，不入库）
```
