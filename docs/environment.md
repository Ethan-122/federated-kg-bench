# 环境与版本

本仓库的数值结论对依赖版本敏感，尤其是 scikit-learn 与 xgboost 的树模型实现。复现前先对齐本表。

## 1. 实际跑出结果的版本组合

采集环境：Windows 11（10.0.26300）、CPython 3.14.3、**无 GPU**（torch 为 CPU 轮子）。
下表是本仓库现有 `results/`、`logs/` 里那批数字的实际运行环境。

| 组件 | 版本 | 用在哪 |
|---|---|---|
| Python | **3.14.3** | 全部 |
| numpy | **2.4.3** | 全部 |
| pandas | **3.1.1** | 数据装载、合成数据、报表 |
| scikit-learn | **1.9.1** | `real_anchor`、`potential_customer`（LogisticRegression + StandardScaler） |
| xgboost | **3.4.1** | `relation_sensitivity`（250 棵树 / depth 4 / lr 0.05） |
| scipy | **1.18.1** | `real_anchor`（beta、fisher_exact）、`relation_lift_exp`（稀疏矩阵） |
| numpy 之外的科学栈 | — | 无 CuPy / 无 GPU 加速 |
| torch | **2.15.0+cpu** | `fkgb.kge`（TransE / FedE），CPU 训练 |
| Pillow | **13.0.0** | `relation_sensitivity` 出图（`curve_dlift5.png`） |
| matplotlib | **3.11.2** | 备用绘图（非必需） |
| pytest | **9.2.0** | `tests/` |

`pip freeze` 级别的精确锁定见仓库根目录 [`constraints.txt`](../constraints.txt)：

```bash
pip install -e ".[all]" -c constraints.txt
```

`constraints.txt` 只钉版本、不引入新依赖，因此装不上某个可选依赖（例如无网的 torch）时，
可以先只装核心三条：`pip install -e . -c constraints.txt`。

## 2. 版本敏感性的实例

### 2.1 sklearn：Berka 重跑的 AUROC 漂移

同一份数据、同一份特征、同一处代码，仅 sklearn 版本不同：

| 指标 | 旧结果（旧环境，版本未记录） | 重跑（sklearn 1.9.1） |
|---|---:|---:|
| A 臂 AUROC | 0.9157 | 0.9167 |
| A 臂 Lift@5% | 8.7173 | 8.7173 |
| B1_degree AUROC | 0.9293 | 0.9295 |
| 零对照 A_fixed AUROC | 0.9014 | 0.8975 |

`HistGradientBoostingClassifier` 的直方图分箱、正则与早停策略在 1.6 之后有调整；
Lift@5% 与 `pos_in_top_5%` 两版完全一致，说明差异集中在排序中后段。
656 个数值字段里有 216 个变化，方向性结论不变（详见
[`experiments/real_anchor/results/repro_check.md`](../experiments/real_anchor/results/repro_check.md)）。

### 2.2 sklearn：全缺失列会直接报错

`real_anchor` 的 B3 臂含 100% 缺失的邻居坏账列。sklearn < 1.6 容忍这种列，
**1.6 及以后** 的分箱会抛：

```
ValueError: window shape cannot be larger than input array shape
```

本仓库在 `oof_predict` 里按训练折丢弃全缺失列来规避；用旧代码配新 sklearn 会崩。

### 2.3 xgboost：`relation_sensitivity` 的对照口径

该实验固定 `tree_method=hist`、`n_jobs=8`。换 xgboost 大版本后，即使种子不变，
多线程直方图构建的浮点归约顺序也可能变，临界点 ρ* 会在 ±0.02 内漂移；
比对时请以 `results/results.json` 的 `critical` 字段为准，不要只比某一个 seed。

### 2.4 torch / CPU

`torch 2.15.0+cpu` 下 FedE 主实验单次 100 epoch × R3 约 8-10 分钟。GPU 轮子会改变
浮点归约顺序，MRR 在小数点后第 3-4 位可能与仓库内数字不同。

## 3. 复现检查清单

1. `python -V` 与 `pip list` 对齐本文表格；
2. 跑 `python -m pytest -q`（装了 torch 时 82 个用例，未装时为 75 个，纯 CPU，不依赖数据）；
3. 跑 `bash experiments/fb15k237_vertical_fede/run_all.sh --quick`（或 Windows 的
   `run_all.ps1 --quick`），确认链路与本仓库 `results/logs/quick/` 的量级一致；
4. 需要对齐 Berka 数字时，先看 `results/repro_check.md` 里两版数值，再决定用哪一套口径。
