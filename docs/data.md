# 数据要求与来源

## 总原则：数据不入库

本仓库**不提交任何原始数据、派生数据或实验中间产物**。纳入版本控制的只有：

- 下载 / 生成脚本（`fkgb.data`、`fkgb.synth`、各实验目录的数据准备脚本）；
- 校验信息（行数、sha256、体积）—— 写在本文件与各实验的 `config.json` 里；
- 实验结果（`experiments/*/results/`，JSON/CSV/MD，体积小、不可再生）。

`.gitignore` 对本仓库的数据目录做了显式排除，见根目录 `.gitignore`。

## 数据集清单

| 数据集 | 用于 | 体积 | 获取方式 | 校验 |
|---|---|---:|---|---|
| FB15k-237 | 联邦 KGE 主实验 | 约 23 MB | `fkgb prepare-data`（HF 镜像 → GitHub raw 回退） | 行数 + sha256，见 [`experiments/fb15k237_vertical_fede/data/README.md`](../experiments/fb15k237_vertical_fede/data/README.md) |
| FB15k-237 关系/实体切分 | 联邦切分 | < 1 MB | `fkgb make-splits`（确定性，seed 决定） | 由数据 + seed 完全决定 |
| DGraphFin（`dgraph.npz`） | 关系增益对照 | 约 769 MB | `https://hf-mirror.com/datasets/cryoushiwo/DGraph` → `DGraph/raw/dgraph.npz` | 镜像版本说明（20 维特征 / 欺诈 13,183） |
| Berka PKDD'99（8 张 `.asc`） | 真实关系锚点 | 约 66 MB | 镜像 tar.gz（21,221,515 B，sha256 `aa623a57…c18d9`） | `run_experiment.py` 启动时校验行数与 sha256 |
| SNAP soc-pokec（关系 + 画像） | 稀疏拼接 | 约 555 MB | SNAP 官方；画像用 `dl_profiles.py` 8 段并发下载 | sha256 `1A23E0EC…9B14`（关系）、`D4C6B015…BAD9`（画像） |
| Santander 客户产品宽表 | 业务侧 A/B、拼接 | 约 17 MB | 仓库所有者提供（不入库） | 无公开校验值 |
| 合成银行四表 / 30,000 人演示 | 潜在客户挖掘、工作台默认 demo | 四张主表 ≈9.3 MB；连同 truth 与两个零对照共 7 个 CSV ≈14.0 MB | `fkgb synth`、`experiments/potential_customer/synthetic.py` | seed + 参数决定，可完全复现 |
| 合成银行四表 / 4,000 人 smoke test | 工作台快速自检 | 四张主表 ≈1.2 MB；7 个 CSV ≈1.9 MB | 同上（`--n 4000`） | 同上 |

## 各实验的数据要求

### FB15k-237 联邦实验

- 三列 TSV（`head \t relation \t tail`），无表头，UTF-8。
- 期望行数：train 272,115 / valid 17,535 / test 20,466；实体 14,541 / 关系 237。
- `entity2id.txt` / `relation2id.txt` 由脚本按名称字典序生成（不同机器结果一致）。
- 目录约定：

```
experiments/fb15k237_vertical_fede/
├── data/FB15k-237/     # 下载产物（不入库）
└── data/splits/        # 生成的切分（不入库）
```

### 潜在客户挖掘 / 工作台（银行四表）

四张 CSV，按银行真实记录方式组织：**关系是业务单据的副产品，不是"朋友/熟人"标签**。
工作台会自动识别常见中文/英文别名（客户号→`customer_id`、产品→`product_id` 等）。

| 表 | 必需列 | 说明 |
|---|---|---|
| 客户表 `customers.csv` | `customer_id`, `birth_year`, `gender`, `city`, `occupation`, `income_band`, `aum_band`, `open_date`（可选家庭阶段 `has_minor_child`, `n_minor_children`, `youngest_child_age`） | 收入档 / 资产档为 1–8 的整数档；城市、职业为文本；家庭阶段缺失时由关系表与出生年推导 |
| 关系表 `relations.csv` | `src`, `dst`, `rel_type`, `basis`, `ts` | `basis` 是来源单据（如"保单 POL000123"），`ts` 是单据发生年月 |
| 归属表 `affiliations.csv` | `customer_id`, `org_type`, `org_id`, `start_date`, `end_date` | `org_type` 只能是 `company` 或 `industry`；`end_date` 空 = 仍在职；允许换过公司、同时属于公司 + 行业 |
| 持有表 `holdings.csv` | `customer_id`, `product_id`, `role`, `amount`, `start_date`, `policy_id`（可选） | `role` 为 `holder`（自有理财）/ `policyholder`（投保人）/ `insured`（被保人）；保单号把投保人与被保人两行连起来 |

关系类型只有五种，方向语义固定：

| `rel_type` | 方向 | 来源单据 | 典型角色 |
|---|---|---|---|
| `guardian` | src=监护人，dst=未成年人 | 未成年人开户申请书 | 父亲 / 母亲 / 子女 |
| `joint_account` | 无向 | 联名账户开户协议 | 配偶 / 联名账户共有人 |
| `co_borrower` | src=主借人，dst=共同借款人 | 个人住房贷款合同 | 配偶 / 子女 / 父母 |
| `policyholder_insured` | src=投保人，dst=被保人 | 保单 | 母亲 / 父亲 / 配偶 / 成年子女 |
| `shared_address` | 无向 | 居住地址登记表 | 同住人（弱关系） |

"父亲/母亲/配偶/子女"不写进数据，由单据方向 + 双方年龄 + 性别推出
（`fkgb.mining.bank.role_of`）。

装载时会校验 `rel_type` 这一列：默认**严格模式**，出现上表以外的值直接报错，错误信息
列出未知值、所在 CSV 行号、该列取值计数与允许的类型，方便直接改数据；`--allow-unknown-rel-types`
（或 `BankConfig(strict_rel_types=False)`）为宽松模式，未知类型按兜底权重 0.3 进路径通道，
并在体检结果的 `rel_type_check` 里列出清单与占比。工作台体检卡片上的"宽松模式"勾选框
对应这个开关，勾上后未知类型会显示在关系类型分布表下方。

另外两列同样默认严格校验：

- `holdings.role` 只能是 `holder` / `policyholder` / `insured`。未知值（含空值）默认报错，
  错误里列出未知值、行数与该列取值计数；宽松模式（`--allow-unknown-holding-roles`）保留
  原有语义（未知角色不算目标产品的投保人/被保人，空值仍按 `holder`），并把清单写进
  `holdings_role_check`。这一列会直接改变候选池与标签，不能静默放过。
- `affiliations.org_type` 只能是 `company` / `industry`。未知值（含空值）默认报错；宽松模式
  （`--allow-unknown-org-types`）跳过这些行（与旧行为一致），清单写进 `org_type_check`。
  否则把 `company` 写成中文或其他拼写会让整类同群证据消失。

关系表缺 `src` / `dst` / `rel_type`，归属表缺 `customer_id` / `org_type` / `org_id`，
持有表缺 `customer_id` / `product_id` / `role` 时直接报错，不再静默跑出"零关系"名单。

产品至少两类：**自有理财**（本人持有，`role=holder`）与**保险**（投保人与被保人分离，
同一保单号下两行）。演示数据含 `WM_SAFE`（稳健理财）、`WM_FUND`（混合基金）、
`INS_CI`（重疾险，默认目标产品）、`INS_MED`（医疗险）、`INS_ANN`（年金险）。

`--target-product` 必须出现在持有表的 `product_id` 列里，且 `role=policyholder`
（保险）或 `role=holder`（理财）至少有一个客户持有。

#### 演示数据 `experiments/potential_customer/data/demo/bank30k`（默认）

由 `fkgb.synth.bank.generate(seed=101, n=30000)` 生成：四张主表（`customers` / `relations` /
`affiliations` / `holdings`）约 9.3 MB，连同 `truth.csv` 与两个零对照文件共 7 个 CSV 约 14.0 MB
（目录里另有 `meta.json`）。

- 30,000 人（23,879 名成年人 / 6,121 名未成年人）；46,860 条关系、53,042 条归属、61,855 条持有；
- 429 家公司、24 个行业（行业规模最小 820 / 最大 2,284，每个行业 ≥800 人）；
- 2021-01 起 48 个月观察窗，切点 2023-12；目标产品 `INS_CI` 在切点有 7,290 名投保人
  （占成年人 30.5%，见 `meta.json` 的 `stats.n_holders_at_cutoff` / `stats.target_holders_at_cutoff`）；
- 家庭年龄是硬约束：父母年龄 − 子女年龄 ≥ 18（第二配偶同样约束）、`guardian` 单据落在
  子女满 18 岁之前且监护人当时已成年、子女为父母投保要求父母 ≥ 60 岁且子女成年且有收入记录；
- 额外两个零对照文件：`relations_shuffled.csv`（同类型重连 dst）与
  `affiliations_shuffled.csv`（同 org_type 置换 customer_id）；
- 生成机制的强度参数写在 `meta.json` 的 `mechanism` 字段，并同步在实验 `config.json`。

4,000 人档（`data/demo/bank4k`）保留为 smoke test，只做快速自检，不能据此下结论：
4,000 人（3,162 名成年人 / 838 名未成年人）、6,225 条关系、6,955 条归属、8,125 条持有、
57 家公司、24 个行业。

数据不入库；需要时用 `python experiments/potential_customer/synthetic.py --out-dir ...` 现场生成。

### Berka 锚点

8 张表（`account` / `client` / `disp` / `loan` / `order` / `trans` / `card` / `district`），
`;` 分隔、无表头。标签只用 `loan.status` 的官方定义；关系只用 `disp` 的共同账户。

### Pokec 拼接

- 关系表是**有向**边表，需要无向化并去互惠重复（30,622,564 → 22,301,964）。
- 画像表 1,632,803 行，用于年龄分箱与分层匹配。
- Santander 客户按年龄分箱 + 分位数分层拼到子图节点上，覆盖率控制在 20%。

## 许可与引用

- FB15k-237：Toutanova & Chen, 2015；原始数据来自 Freebase，仅限研究用途，使用前请自行
  确认原始许可。
- DGraphFin：见官方仓库说明；本仓库使用的是 HF 镜像版本。
- Berka PKDD'99：学术数据集，官方源已下线，本仓库使用第三方镜像（无许可证声明）。
- Pokec：SNAP 公开数据集。
- Santander 数据：仓库所有者提供，不含在本仓库中。

本仓库代码以 **Apache License 2.0** 发布，全文见根目录 [`LICENSE`](../LICENSE)，版权行
`Copyright 2026 Ethan-122`。数据集不随仓库分发，各自遵循上游许可。
