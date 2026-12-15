# Berka 真实关系锚点：共同账户 → 坏账

**问题**：在真实银行数据里，客户之间的关系（Berka `disp` 表的共同账户）到底有没有可利用信号？

**数据**：Berka PKDD'99（捷克银行，1993–1998），8 张表。标签只用 `loan.status` 的官方定义；
关系只用 `disp` 里真实的共同账户，**不用**同地区、同出生年等属性构造边。

**口径**：客户级坏账预测，10×5 折交叉验证，比较 A（自身特征）与逐步加入邻居信息的若干臂；
零对照为保度随机重连（145 个 OWNER 与 145 个 DISPONENT 随机双射，1000 次）。

## 复现

```bash
# 需要 Berka 8 张 .asc 表（约 66 MB，不入库），放到 experiments/real_anchor/data/berka/
# 镜像：https://codeload.github.com/inderrana/Financial-Datamart-Analytical-Base-Table/tar.gz/refs/heads/main
#       镜像包 21,221,515 B，SHA256 aa623a57b9639fc0396ed09a40145e8781d11ece09ad484969ea761e48cc18d9
python experiments/real_anchor/run_experiment.py --data-dir experiments/real_anchor/data/berka \
  --out-dir experiments/real_anchor/results
```

`run_experiment.py` 启动时会按行数与 sha256 校验 8 张表，不一致直接报错。

## 结果（`results/`）

**在 1,738 人、869 对的规模上，邻居的坏账/账户信息测不出可利用信号。**

- 869 对共同账户全部是 **1 个 OWNER + 1 个 DISPONENT**，不是两个共同借款人；有贷款的 145 对里，
  邻居（DISPONENT）全部没有自己的贷款 → 邻居坏账特征 **100% 缺失**（不是 0）。
- 76 个坏账客户全部在独立账户上，**没有任何一条共同账户边的端点是坏账**（0/145）。
- 唯一稳定增量是"是否有共同账户邻居"（结构指示变量）：AUROC **+0.0125**
  （95% CI **+0.0064 ~ +0.0218**）；但 Lift@5%/10%/20% 增量 CI 全部跨 0，
  top-5% 命中数不变（34/35），top-10% 只多 1 个（48→49），top-20% 只多 1 个（62→63）。
- 邻居人口学（年龄/性别/地区）增量 **精确为 0**；邻居账户/交易统计与本人是同一账户（145/145 相同），
  只是重复列。
- 保度随机重连 1000 次：B2 AUROC 真实 0.9198367 = 零分布中位数，零分布 SD 4.2×10⁻⁶，
  Lift 零分布完全不变（p=1.0）。**度数带来的增益在重连后一分不少** → 增益是"共同账户成员身份"，
  不是"谁和谁配对"。

**最强的关联是反方向的**：共同账户 OWNER 与零坏账（0/145 vs 76/537，Fisher 双侧 p=6.45×10⁻⁹），
但 145 笔共同账户贷款全是 A/C 状态，与产品设计、客户筛选、状态编码不可分，**不能解释为
"邻居行为可以预测我"**。

> 结论口径：这是"在 1,738 人、869 对上测不出邻居内容层面的关系信号"，不是"关系无用"。
> 要真正检验"邻居坏账 → 我的坏账"，需要两端都有独立贷款结果的共同借款、担保或家庭关系，
> 这超出 Berka 的字段范围。

完整核对过程见 [`report.md`](report.md)。

## 文件

```
run_experiment.py   主实验（10×5 CV + 保度重连零对照 + bootstrap CI + 特征分组 AUROC）
00_inspect.py / 01_inspect_loans.py / 03_inspect_disp.py   数据只读体检
make_tables.py      中间表生成
results/            指标与汇总表
docs/               Berka 官方说明 PDF
report.md           完整报告
config.json         参数与数据校验信息
```

## 复现状态（2026-12-15）

- 用真实 Berka 数据全量重跑通过（10 次重复 5 折 + 2000 bootstrap + 1000 次保度重连）。
- 与仓库内旧 `results.json` 相比 216/656 个数值不同，原因是 **sklearn 版本**（旧环境未记录版本，
  重跑为 1.9.1）；用"原始脚本 + 同一补丁"对照，与重构后脚本差异为 **0**。
- 顺带修掉一个既有崩溃：B3 臂的邻居坏账字段 100% 缺失，sklearn ≥1.6 会对全 NaN 列抛
  `ValueError: window shape cannot be larger than input array shape`，现在按训练折丢弃全缺失列。
- 旧数字见 `results/results.json`，重跑见 `results/results_rerun_sklearn191.json`，
  逐项对照与归因见 `results/repro_check.md`。

## 依赖

`numpy pandas scikit-learn scipy`（`pip install -e ".[scipy]"`）。数据放 `data/berka/`，
或用 `--data-dir` 指向解压后的 8 张 `.asc`；`config.json` 里有行数与 sha256。
