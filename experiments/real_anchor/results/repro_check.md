# real_anchor 复现校验（2026-12-15）

用真实 Berka PKDD'99 数据重跑，回答两个问题：**重构有没有改数字**、**旧数字还能不能复现**。

## 设置

| 项 | 值 |
|---|---|
| 数据 | `KG/real_anchor/data/berka`（8 张 `.asc`，65.8 MB，`account/client/disp/card/loan/order/trans/district`） |
| 命令 | `python experiments/real_anchor/run_experiment.py --data-dir <berka> --out-dir <tmp>` |
| 参数 | 默认：10 次重复 5 折 CV、2000 次 bootstrap、1000 次保度重连零对照、seed=42 |
| 环境 | Python 3.14.3、numpy 2.4.3、pandas 2.x、**scikit-learn 1.9.1**、scipy |
| 产物 | [`results_rerun_sklearn191.json`](results_rerun_sklearn191.json)（重跑）、[`results.json`](results.json)（旧结果，未改动） |

## 结论一：重构没有改数字（精确一致）

把**原始脚本**（`KG/real_anchor/run_experiment.py`，未被本仓库改过）加上同一处 NaN 列补丁后重跑，
再与重构后的脚本逐项对比 656 个数值字段：

```
[orig-vs-new] numeric=656 differ=0 only_a=0 only_b=0
```

即 `run_experiment.py` → `fkgb.eval.lift` 的搬迁（`metrics` → `topk_lift`、`summarize_reps`）、
路径与 CLI 调整都没有改变任何数值。

## 结论二：旧数字在本机复现不出来，差异来自 sklearn 版本

旧 `results.json` 与重跑结果对比：656 个数值字段中 216 个不同，最大绝对差 2.0（整数计数项）。

| 臂 | 指标 | 旧 | 重跑 | Δ |
|---|---|---:|---:|---:|
| A | AUROC | 0.9157 | 0.9167 | +0.0010 |
| A | Lift@5% | 8.7173 | 8.7173 | 0 |
| A | Lift@10% | 6.2426 | 6.3726 | +0.1301 |
| B1_degree | AUROC | 0.9293 | 0.9295 | +0.0002 |
| B1_degree | Lift@5% | 8.7173 | 8.7173 | 0 |
| B1_degree | Lift@10% | 6.3726 | 6.1125 | −0.2601 |
| B2_demo | AUROC | 0.9293 | 0.9295 | +0.0002 |
| B3_literal | AUROC | 0.9293 | 0.9295 | +0.0002 |
| A_fixed（零对照） | AUROC | 0.9014 | 0.8975 | −0.0039 |

原因链（按贡献排序）：

1. **`HistGradientBoostingClassifier` 的版本差异**。旧结果由作者环境的旧版 sklearn 产出，没记录版本号；
   本机是 1.9.1。即使不涉及任何缺失列（A 臂），AUROC 也从 0.9157 变成 0.9167，说明是模型实现（分箱、
   直方图正则、早停策略）跨版本漂移，与数据、特征、切分无关。
2. **B3 臂原本跑不起来**。`neighbor bad debt` 在 Berka 里 100% 缺失（日志：
   `邻居坏账缺失比例=1.000`），B3 因此含全 NaN 列；sklearn ≥1.6 的 `_find_binning_thresholds` 遇到
   全 NaN 列直接抛 `ValueError: window shape cannot be larger than input array shape`。
   本仓库在 `oof_predict` 里按训练折丢弃全缺失列（这些列没有任何信息量）。
   **原始脚本在本机同样报这个错**，所以这不是重构引入的回归，是环境升级后的既有问题。
3. 由此带来的计数型指标跳动（`pos_in_top_10%` 48→49 之类）是排序临界点上的整数切换，Lift@5% 与
   `pos_in_top_5%` 在两版之间完全一致。

## 结论是否改变

没有。两个版本都指向同一结论：**邻居内容层面测不出可利用信号**。

- A → B1 的唯一增量（"有无共同账户邻居"）在新旧两版都约 +0.013（0.9157→0.9293 / 0.9167→0.9295），
  仍在 bootstrap 区间内，不足以当作可利用信号。
- B1 → B2 → B3 在新旧两版都**完全相同**（三者 AUROC 同为 0.9293 / 0.9295），说明邻居人口学、
  邻居贷款/坏账特征都没有带来任何增益——后者正是因为 100% 缺失。
- 零对照（保度随机重连）在新旧两版都几乎不动（0.9014 vs 0.8975），与"关系结构本身没有可交换的内容信号"一致。

因此 `results.json` 保留旧值不动，重跑结果单独存放；README / docs 里引用的数字仍然来自 `results.json`，
差异与原因记录在本文件。
