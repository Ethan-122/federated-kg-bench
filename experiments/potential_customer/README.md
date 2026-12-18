# 银行四表找潜在客户：四条通道 + 两个任务（合成验证 + 本地工作台）

> **本目录是单机构基线**：四张表来自同一家机构视角。同群采纳通道的"两家机构只交换计数"
> 版本在隔壁 [`experiments/federated_peer`](../federated_peer/README.md)；业务意义上的
> 跨机构联邦挖掘（客户对齐、关系/持有分散、模型参数联邦）仍未实现
> （见仓库根 [`docs/overview.md`](../../docs/overview.md) §6–§7）。

**问题**：在银行的真实记录形态里（客户 / 关系 / 归属 / 持有），家庭角色的单据链
（"她母亲在 2014 年为她投保过医疗险"）、同公司/同行业的新单率、相似人群的近邻已购率，
分别能带来多少增量？它们是不是只是"有邻居"或"关系多"的度数效应？两个最常被问到的场景
——"同公司/同行业很多人买了 → 没买的是潜客"和"相似父母给孩子买 → 别的相似父母也会买"
——在当前数据里成立吗？

**答案先写**（10 seed × 30,000 人，全部带区间；旧的 3 seed 数字见
`results/seed_1_3/`，两套不混读）：

- 最强的是**客户自身资料**（AUROC 0.644）。关系侧通道（同群按公司/行业拆开）都高于随机：
  相似人群 kNN 0.617、同群·行业 0.591、家庭路径 0.572、同群·公司 0.560；10 seed 下
  "自身 > kNN > 行业 > 公司"的配对区间已离开 0，只有"路径 vs 公司"仍跨 0。
- 真正的增量是**全模型对自身的 +0.047**（0.692 vs 0.644，10 seed 配对区间 [+0.040, +0.055]，
  df=9）。旧的 3 seed 口径同样给 +0.047，但区间是 [+0.001, +0.093]（df=2）——均值没变，
  变的是区间的可靠性。
- **没达到的部分**：行业 0.591 差 0.009 未到团队自设的 0.60 参考线；kNN 换成随机邻居后全模型只从
  0.692 掉到 0.690（增量≈0）；家庭任务里全模型 0.656 低于自身 0.700。
  "行业效应要多强才追平自身特征"改由临界效应量网格测量（`results/effect_grid.md`）。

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
# 1) 主结果：10 seed × 30,000 人（时间切分 + 三套零对照 + 通道体检 + 两张子群表，约 50 分钟）
python experiments/potential_customer/run_eval.py --seeds 1,2,3,4,5,6,7,8,9,10 --n 30000 \
  --out-dir experiments/potential_customer/results

# 2) 配对差值区间（只读 per_seed_metrics.csv，不重跑实验）
python experiments/potential_customer/paired_stats.py \
  --csv experiments/potential_customer/results/per_seed_metrics.csv \
  --out-prefix experiments/potential_customer/results/paired_diffs

# 3) 临界效应量网格：行业效应要多强才追平自身特征（8 个点 × 1 seed，约 29 分钟）
python experiments/potential_customer/effect_grid.py \
  --grid 1.0,1.5,2.0,2.5,3.0,4.0,6.0,8.0 --seeds 1 \
  --out-dir experiments/potential_customer/results

# 3b) 交点稳定性检查：在 sd=3 上补跑 seed 2/3（约 9 分钟）
python experiments/potential_customer/effect_grid.py --grid 3.0 --seeds 2,3 \
  --out-dir experiments/potential_customer/results --suffix _seed23

# 4) 生成 30,000 人演示数据（四表 + truth + 三个对照版本）
python experiments/potential_customer/synthetic.py \
  --out-dir experiments/potential_customer/data/demo/bank30k --seed 101 --n 30000

# 5) 4,000 人 smoke test（只做快速自检，不能据此下结论）
python experiments/potential_customer/run_eval.py --seeds 1,2,3 --n 4000 --out-dir /tmp/fkgb_smoke

# 6) 命令行出名单与解释
python experiments/potential_customer/engine.py \
  --customers experiments/potential_customer/data/demo/bank30k/customers.csv \
  --relations experiments/potential_customer/data/demo/bank30k/relations.csv \
  --affiliations experiments/potential_customer/data/demo/bank30k/affiliations.csv \
  --holdings experiments/potential_customer/data/demo/bank30k/holdings.csv \
  --target-product INS_CI --max-hops 2 --out-dir /tmp/pc_demo/out

# 7) 工作台（四槽 / 体检 / 反事实名单与人群切面 / 证据校准 / 组织下钻 / 回测三张评测表 / 金额折算）
python experiments/potential_customer/workbench.py --port 7861
```

## 结果（`results/tables.md`，10 seed 均值 ± 样本标准差）

每 seed 16,754–16,892 名候选、577–702 个窗口内新增持有（基线 3.4%–4.2%）。

| 臂 | AUROC | Lift@5% |
|---|---:|---:|
| `random` | 0.506 ± 0.010 | 1.11 |
| `degree_only` | 0.560 ± 0.012 | 1.24 |
| `self_only` | **0.644 ± 0.013** | 3.13 |
| `path_only` | 0.572 ± 0.014 | 1.42 |
| `peer_company_only` | 0.560 ± 0.018 | 1.72 |
| `peer_industry_only` | 0.591 ± 0.016 | 2.04 |
| `lookalike_only` | **0.617 ± 0.012**（10 seed 中 9 个参与） | 2.03 |
| `peer_only` | 0.596 ± 0.018 | 2.09 |
| `full` | **0.692 ± 0.012** | **3.23** |
| `full_relations_shuffled` | 0.680 ± 0.012 | 3.27 |
| `full_affiliations_shuffled` | 0.660 ± 0.013 | 2.99 |
| `path_only_relations_shuffled` | 0.547 ± 0.006（10 seed 中 3 个参与） | 1.22 |
| `peer_company_only_affiliations_shuffled` | 0.498 ± 0.013（10 seed 中 6 个参与） | 0.96 |
| `peer_industry_only_affiliations_shuffled` | 0.508 ± 0.012（10 seed 中 5 个参与） | 1.07 |
| `lookalike_only_random_neighbors` | 0.498 ± 0.008 | 0.98 |
| `full_lookalike_random_neighbors` | 0.690 ± 0.011 | 3.16 |

**读法（正负一起）**：

- 自身特征是最强单通道（0.644）；关系侧通道都高于随机，10 seed 的配对区间让
  "自身 > kNN > 行业 > 公司"站得住（例如 行业−公司 +0.031 [+0.016, +0.046]），
  但"路径 vs 公司" +0.012 [−0.002, +0.026] 仍跨 0——这一对仍然不要排顺序。
- 全模型 0.692，对自身 +0.047（配对区间 [+0.040, +0.055]）；但 Lift@5% 是 3.23 vs 3.13，
  10 个 seed 里 7 个更高、3 个更低，差值的配对区间跨 0——名单前段命中数没有稳定变好。
- **kNN 的增量≈0**：把邻居换成随机人，全模型只从 0.692 掉到 0.690。kNN 单独 0.617 主要来自
  与自身特征重叠的年龄/收入/资产/家庭阶段。这是本轮最重要的负结果之一。
- 零对照有**特异性**：关系打乱后路径臂 7/10 个 seed 训练期翻负被置零（原始分数 0.572→0.544，
  接近仅度数 0.560）；归属打乱后公司降到 0.502、行业降到 0.508；kNN 随机邻居 0.499。全模型
  对零对照不敏感（0.692→0.680/0.660/0.690），因为自身特征贡献最大。
- 度数基线与随机差不了多少（0.560 vs 0.506），"多几条边"本身不是主要来源。

子群（`results/subgroups.csv`，10 seed 平均）：

- **无任何亲属关系边**（2,357 人 / 59 正例）：行业 0.611 [0.537, 0.683]、kNN 0.602、
  全模型 0.661；公司 0.562 [0.486, 0.636] 方向对但区间跨 0.5（**测不出，不能断言无效**）；
  家庭路径 0.502（这批人只有同住地址弱关系）。
- **父母给孩子买**（3,743 个家庭 / 221 正例）：自身 0.700、kNN 0.621 [0.588, 0.654]、
  公司 0.507、行业 0.498、路径 0.509、全模型 0.656。kNN 达到团队自设的 0.60 参考线；全模型低于自身，
  因为组合权重是从个体任务迁移的。

完整报告（含参数理由、参考线核对、逐项产物）见 [`report.md`](report.md)。

## 已知限制

- 合成数据，机制强度是设定值（见上表）；真实数据里需要重新估计，结论只给方向。
  行业通道 0.591 是"按当前设定只能到这个水平"，不是行业效应的上界。
  `results/effect_grid.md` 的临界效应量是"生成器要多强的行业效应才追平自身特征"，
  同样不是真实世界的估计。
- **单机构视角**：四张表同源，业务意义上的跨机构联邦挖掘未实现。同群通道只交换计数的
  最小实验在 [`experiments/federated_peer`](../federated_peer/README.md)（结论：与合并明细
  逐位相等，相对只用自己增益不稳）。
- 10 个 seed；全样本每 seed 约 577–702 个正例（AUROC 标准误约 0.011），子群只有 59–221 个正例。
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
run_eval.py       N seed × 时间切分 + 三套零对照 + 通道体检 + 两张子群表
paired_stats.py   逐 seed AUROC 的配对差值区间（t 区间 + 配对 bootstrap，不重跑实验）
effect_grid.py    临界效应量网格：扫 industry_effect_sd，插值出"行业 AUROC = 自身 AUROC"交点
diagnose_ins_med.py  INS_MED 群体通道诊断（12 个月训练窗，与 evaluate() 同口径，可重跑）
workbench.py      工作台入口（实现：fkgb.workbench.app）
report.md         详细报告
results/          results.json / per_seed_metrics.csv / channel_health.csv / subgroups.csv /
                  tables.md / paired_diffs.* / effect_grid.*（含 _seed23 稳定性检查）/
                  seed_1_3/（旧 3 seed 口径）
data/demo/bank30k 30,000 人演示四表（生成物，不入库）
data/demo/bank4k  4,000 人 smoke test 四表（生成物，不入库）
```
