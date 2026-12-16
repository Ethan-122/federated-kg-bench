# 银行四表找潜在客户：路径通道 + 群体通道（合成验证 + 本地工作台）

**问题**：在银行的真实记录形态里（客户 / 关系 / 归属 / 持有），家庭角色的单据链
（"她母亲在 2014 年为她投保过医疗险"）与同公司/同行业/同画像的持有率，分别能带来多少增量？
它们是不是只是"有邻居"或"关系多"的度数效应？

## 数据模型：关系是业务单据的副产品

四张表（工作台四个数据槽，列名可映射）：

| 表 | 字段 | 说明 |
|---|---|---|
| 客户表 | `customer_id, birth_year, gender, city, occupation, income_band, aum_band, open_date` | 收入/资产为 1–8 档 |
| 关系表 | `src, dst, rel_type, basis, ts` | `basis` 是来源单据；`ts` 是单据年月 |
| 归属表 | `customer_id, org_type, org_id, start_date, end_date` | `org_type ∈ {company, industry}`；允许换公司、同时属于多个组织 |
| 持有表 | `customer_id, product_id, role, amount, start_date, policy_id` | `role ∈ {holder, policyholder, insured}` |

`rel_type` 只有五种：`guardian`（未成年人开户）/ `joint_account`（联名账户）/
`co_borrower`（共同借款）/ `policyholder_insured`（投保人-被保人）/ `shared_address`（同住）。
**没有"父亲/母亲/朋友"这类社会标签**：角色由单据方向、双方年龄与性别推出
（`fkgb.mining.bank.role_of`）。

产品两类：自有理财（`role=holder`）与保险（同一保单号下"投保人 + 被保人"两行）。
默认目标产品 `INS_CI`（重疾险），持有 = 投保人身份。

## 三股行为机制（标签从不读取邻居标签）

生成器 `fkgb.synth.bank`，每户有隐藏的家庭倾向 `h_ins` / `h_wealth`，每家公司/行业/画像分组
有隐藏效应。目标产品的潜在指数：

```
eta = 1.10*h_ins + 0.20*own_ins + 0.55*income + 0.22*age
    + 1.25*company_eff + 0.60*industry_eff + 0.50*bucket_eff
    + 0.35*h_wealth + 0.15*own_wealth + 0.55*parent_h_ins
    + 1.60*childhood_insured
```

| 机制 | 关键强度参数 |
|---|---|
| 家庭角色传递 | `h_ins` sd 1.0；父母给未成年子女投保率 0.55；夫妻互保 0.12；成年子女给 65+ 父母投保 0.22；成年客户未成年时被父母投保过 0.60，成年后目标产品潜指数 +1.60 |
| 组织口径效应 | 公司效应 sd 0.65、进入潜指数系数 1.25；行业效应 sd 0.45、系数 0.60；换公司率 0.20 |
| 画像相似 | 收入档系数 0.55；画像分组效应 sd 0.40、系数 0.50；夫妻年龄差 sd 3 岁且同城同收入分层 |

观测到的关系与归属只是这些隐藏变量的**记录痕迹**：父母给孩子投保会产生
`policyholder_insured` 保单，未成年开户会产生 `guardian` 单据，夫妻会有 `joint_account`，
公司/行业归属来自人事记录。邻居的持有状态从不进入别人的标签生成。

## 两条通道 + 自身特征

* **路径通道**：以候选人为起点沿单据 DFS。终点证据两类——家庭成员曾为TA投保过（权重 1.0）、
  家庭成员本人持有目标产品（权重 0.5）；边按关系类型乘角色权重（联名账户 1.0 / 监护人 0.9 /
  投保人-被保人 0.75 / 共同借款 0.55 / 同住 0.2），逐跳乘 0.5，同一终点取最强路径。
* **群体通道**：同公司 / 同行业 / 同画像分组的持有率，做小样本收缩
  `(h + 20*base)/(n + 20)` 并 leave-one-out；解释里始终带样本量与收缩后倍数。
* **自身特征**：客户表 + 本人其他产品持有，逻辑回归输出相对基线的 log-odds。

三通道按当前打分快照标准化（截断 ±3），用训练快照（评估切点前 24 个月，标签为窗口内
**新增持有**）学到的权重组合；自身通道的训练特征用 5 折 out-of-fold。

**"跳"＝跨过的业务单据数**，不是社交距离：1 跳是"配偶持有 / 母亲为她投保过"，
2 跳是"配偶的母亲"（联名账户 + 保单两张单据），3 跳依此类推。

## 复现

```bash
# 1) 3 seed × 4,000 人：时间切分 + 两个零对照（约 4-5 分钟）
python experiments/potential_customer/run_eval.py \
  --out-dir experiments/potential_customer/results --seeds 1,2,3 --n 4000

# 2) 生成 4,000 人演示数据（四表 + truth + 两个打乱版本）
python experiments/potential_customer/synthetic.py \
  --out-dir experiments/potential_customer/data/demo/bank4k --seed 101 --n 4000

# 3) 命令行出名单与解释
python experiments/potential_customer/engine.py \
  --customers experiments/potential_customer/data/demo/bank4k/customers.csv \
  --relations experiments/potential_customer/data/demo/bank4k/relations.csv \
  --affiliations experiments/potential_customer/data/demo/bank4k/affiliations.csv \
  --holdings experiments/potential_customer/data/demo/bank4k/holdings.csv \
  --target-product INS_CI --max-hops 2 --out-dir /tmp/pc_demo/out

# 4) 工作台（四个数据槽 / 体检 / 名单证据 / 回测）
python experiments/potential_customer/workbench.py --port 7861
```

## 结果（`results/tables.md`，3 seed 均值 ± 样本标准差）

每 seed 2,332–2,400 名候选、176–191 个窗口内新增持有，基线约 5%–8%。

| 臂 | AUROC | Lift@5% |
|---|---:|---:|
| `random` | 0.499 ± 0.030 | 1.07 |
| `degree_only` | 0.538 ± 0.012 | 0.84 |
| `self_only` | 0.548 ± 0.006 | 1.12 |
| `path_only` | 0.572 ± 0.010 | 1.42 |
| `group_only` | 0.588 ± 0.047 | 1.60 |
| `full` | **0.611 ± 0.032** | **1.82** |
| `full_relations_shuffled` | 0.581 ± 0.033 | 1.67 |
| `full_affiliations_shuffled` | 0.587 ± 0.008 | 1.45 |
| `path_only_relations_shuffled` | 0.513 ± 0.008 | 0.95 |
| `group_only_relations_shuffled` | 0.588 ± 0.047 | 1.60 |
| `group_only_affiliations_shuffled` | 0.563（3 seed 中 1 个参与） | 1.02 |
| `path_only_affiliations_shuffled` | 0.572 ± 0.010 | 1.42 |

**读法（正负一起）**：

- 自身特征只有弱信号（0.548）：目标产品的隐藏驱动是家庭倾向与公司/行业口径，
  客户表的收入/资产只是部分代理。
- 路径通道稳定为正（0.572），但增量小于群体通道（0.588）。
- 全模型 0.611 / Lift@5% 1.82，约为自身的 1.6 倍；只有 3 seed，差异仍在噪声范围内。
- 零对照有**特异性**：关系打乱后路径通道塌到 0.513、群体通道不动（0.588 = 0.588）；
  归属打乱后组织口径塌到 0.504、路径通道不动（0.572 = 0.572）。这说明两条通道的增益
  分别来自真实的家庭单据链与组织口径，而不是度数或规模。
- 度数基线与随机差不了多少（0.538 vs 0.499），说明"多几条边"本身不是主要来源。

完整报告（含样例解释、工作台实测、生成参数）见 [`report.md`](report.md)。

## 已知限制

- 合成数据，三股机制的强度是设定值（见上表）；真实数据里需要重新估计，结论只给方向。
- 单目标产品（`INS_CI`）、单观察窗（2021–2024）；跨产品/跨地区的稳定性未验证。
- 每个 seed 的评估正例约 190 个，AUROC 的抽样误差约 ±0.03；3 seed 的均值仍不足以支持
  精细的收益外推。
- 家庭路径的"配偶持有"证据存在幸存者偏差：在切点尚未持有的人里，配偶已持有可能意味着
  自己的独立倾向更低。这也是路径通道增量小于群体通道的原因之一。

## 文件

```
synthetic.py      生成银行四表（实现：fkgb.synth.bank）
engine.py         双通道引擎入口（实现：fkgb.mining.bank）
run_eval.py       3 seed × 时间切分 + 2×2 零对照
diagnose_ins_med.py  INS_MED 群体通道 AUROC < 0.5 的复现诊断（一次性排查脚本，可重跑）
workbench.py      工作台入口（实现：fkgb.workbench.app）
report.md         详细报告
results/          results.json / per_seed_metrics.csv / tables.md
data/demo/bank4k/ 4,000 人演示四表（生成物，不入库）
```
