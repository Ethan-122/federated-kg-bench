# 方法说明：防泄漏、零对照、选 k

这份文档只讲三件容易被做错的事，以及本仓库怎么把它们做对。

## 1. 防泄漏：特征只看过去，标签只看未来

所有"预测未来行为"的实验统一用时间切分，规则有两条：

1. **特征侧**：边与持有记录按 `ts <= as_of` 截断后才进入特征构造（`fkgb.eval.filter_as_of`）。
   于是不可能出现"先有购买、后有连接"的时序泄漏。
2. **标签侧**：正例定义为窗口 `(as_of, as_of + horizon]` 内持有状态由 0 变 1；
   窗口内没有变化的客户为负例。

具体落地：

| 实验 | as_of / 切点 | 评估窗口 |
|---|---|---|
| `potential_customer`（demo 数据） | 生成时把关系 `ts` 取为 `[1, min(两端购买月份)]` | 训练行只含训练期客户 |
| `sparse_splice` | seg1 = 第 8 个月，seg2 = 第 12 个月 | `(8,12]` / `(12,16]` |
| `relation_lift_exp` | 期次边界取已标注节点首次出现时间的 70/80/90 分位 | 三期互不重叠，每期只用 `ts < B_k` 的边 |
| `real_anchor` | 只用历史贷款状态定义标签 | 10×5 折交叉验证 |

**评估集合的过滤集合同样要不泄漏**：KGE 的 filtered 评估把 train+valid+test 中所有已知真三元组
都放进 filter 集合（`build_filters`），这是标准做法——filter 只用真值，不用模型分数。

**标签泄漏对照**：`relation_lift_exp` 额外跑了两条臂——`D-leak`（用全部标签算邻域均值，故意泄漏）
与 `D-hist`（只用评分时点之前已出现节点的标签）。前者是上限诊断，后者是"伪历史"。把它们和
B 臂对比，就能判断 B 的增益里有多少来自真实可得的信息。

## 2. 零对照：保留连接规模，只破坏关系内容

"加了关系特征后名单变好"有两种解释：关系内容有用，或者只是模型多知道了"这个客户有邻居"。
零对照的作用就是把这两者分开。本仓库用了三种零对照，都是**保留度数、破坏语义**：

| 实现 | 保留 | 破坏 | 用在 |
|---|---|---|---|
| `fkgb.eval.nullcontrol.shuffle_edges` | 每个节点出度、各类型边数、时间分布 | 边两端配对（同类内随机重连） | `relation_lift_exp` 的 C 臂 |
| `fkgb.eval.nullcontrol.rewire_pairs` | 每个 `(src, rel)` 出度、各关系类型边数 | 边两端配对 | 引擎级零对照（`potential_customer` 的 `hop3_rewired`） |
| `fkgb.synth.build_simple_graph(rho=0)` | 完整度数序列 | 同配结构（随机配对） | `relation_sensitivity` 的 D 臂 |
| `fkgb.eval.nullcontrol.random_bipartite_matching` | 每边度 = 1 | 谁与谁配对 | `real_anchor` 的保度重连 |

判读规则很直接：**如果零对照臂的指标和真实臂一样高，增益就不能归因于关系内容。**
三个实验的结论都是这么读出来的（DGraphFin 83% 增益仍在、Berka 零分布完全重合、
Pokec 拼接 k 选择在后段归零）。

## 3. 选 k：前段选、后段只验一次

多跳特征有一个自由度 `k`（用几跳）。在同一份切分上调 `k` 再报同一个切分的最优值，
会系统性高估。本仓库的约定：

1. 用前段（seg1）的指标选 `k*`；
2. 把 `k*` 固定，在后段（seg2）**只评估一次**；
3. 同时报 `k=0` 作为基线，并给出 `Δ = 后段(k*) − 后段(k=0)`。

实现：`fkgb.eval.timesplit.select_k_verify(curve_by_segment, ks)`，返回
`k_star / prefix_value / verify_value / verify_base / verify_delta`。

`sparse_splice` 的结果是这个约定价值的最好例子：**6 次里 5 次在前段选到 k=0**；唯一一次
非零选择（B 版 seed0 选 k=3，前段 5.69 vs 5.43）在后段验证为 **5.00 = k=0**，前段看到的
+0.26 完全消失。如果只在同一份切分上挑最大值，就会把这个噪声当成提升。

## 4. 指标口径

| 指标 | 定义 | 实现 |
|---|---|---|
| Lift@p% | top p% 名单命中率 / 池内基线正例率 | `fkgb.eval.lift.lift_at_k` |
| Lift 报告（含命中数） | 1/5/10% 的 precision、lift、hits、名单长度 | `fkgb.eval.lift.lift_metrics` |
| 按期次报告 | 整体 AUROC/AP + 每期 Precision/Lift@1,5,10% | `fkgb.eval.lift.evaluate_periods` |
| Berka 口径 | top 名单长度向上取整，`lift_1%` / `lift_5%` | `fkgb.eval.lift.topk_lift` |
| filtered MRR / Hits@k | filter 掉其他真值后按严格大于 gold 计数（optimistic tie），head/tail 双向平均 | `fkgb.kge.transe.evaluate` |

四套实现的取整方式不同（四舍五入 vs 向上取整），这是为了与各自历史结果保持可比，
使用时不要混用。

## 5. 已知的口径弱点

- 合成实验（`relation_sensitivity` / `potential_customer`）的结论只给方向，不能外推收益。
- `real_anchor` 的样本量（1,738 人 / 869 对）只能检出很大的效应；Lift 增量 CI 全部跨 0，
  应读作"测不出"，不是"证明为 0"。
- KGE 侧未做隐私攻击评估：FedE 交换实体嵌入仍有泄露面（成员推断、嵌入反演），
  本仓库只做 filtered 评估与通信量统计。

各实验的口径差异（主口径 / 冷启动口径 / 前段选 k 的验证方式）写在各自的
`experiments/*/README.md` 与 `report.md` 里；跨实验对比时以本文的四个口径定义为准。
