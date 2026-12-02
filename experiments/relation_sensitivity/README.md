# 关系强度敏感性实验（纯合成）

## 定位

本实验回答一个非常窄的问题：**关系两端客户"有多像"，邻域关系特征才开始带来名单命中率（Lift@5%）的提升？** 它是敏感性分析，不是企业收益预测；绝对数值由合成数据生成方式决定，不能外推到真实客户。

实验使用纯合成数据，不依赖任何外部数据集：20,000 个客户、5 维含噪行为特征、约 3.5% 正例率，边按同配性参数 `rho` 生成（`rho=0` 随机连边，`rho` 越大两端隐藏财富越接近）。完整设计与防泄漏说明见 [report.md](report.md)。

## 关键结论

- **临界点（3 seed 均值曲线的首次转正，线性插值）**：主队列 C−B 的 `rho* = 0.159`、C−A `0.240`、C−D `0.150`；冷启动 C−B `0.078`、C−A `0.098`。逐 seed 临界点离散较大（主队列 C−B 为 0.05 / 0.30 / 0.13），不应把 0.159 当作精确阈值。
- **实质性增益**：以 `ΔLift@5% > 0.2` 为门槛，主队列约 `rho ≈ 0.6` 才稳定超过，冷启动约 `rho ≈ 0.4`。
- **零对照**：D 臂完整保留每个节点的度数、只随机打乱边。主队列 D−B 在全部 10 个 `rho` 档恒为 **−0.011**，没有随 `rho` 上升的趋势；C−D 在 `rho=0.6/0.9` 时三个 seed 全为正。增益来自关系内容，不是度数或连接规模。
- **冷启动曲线左移且更陡**：ρ=0.9 时冷启动 C−B 的 ΔLift@5% 为 **+1.572**，主队列为 **+0.389**（约 4 倍）；但低 `rho` 区间噪声也更大。
- **口径映射**：`rho` 可粗映射到产品组合重合度（例如平均重合约 1.0 个产品、随机基线约 0.73 个时，映射到 `rho ≈ 0.55–0.6`）。这是映射关系，不是等价关系，只用于向企业提问和粗分桶。

曲线图：[results/curve_dlift5.png](results/curve_dlift5.png)（横轴 `rho`，纵轴 ΔLift@5%，三条线为 C−A、C−B、D−B）。完整数字见 [results/tables.md](results/tables.md)、[results/results.json](results/results.json) 与 [report.md](report.md)。

## 数据

无需下载外部数据。所有样本、边、标签、产品组合均在 `run_experiment.py` 内由固定随机种子（11 / 22 / 33）生成，可完全复现。

## 环境

原实验在 Python 3.14.3 下运行：

```bash
pip install numpy scipy scikit-learn xgboost pillow
```

## 复现

在仓库根目录执行（`--out-dir` 指向本目录，会覆盖 `results/` 与 `logs/`）：

```bash
python experiments/relation_sensitivity/run_experiment.py \
  --out-dir experiments/relation_sensitivity
```

默认配置：`N=20000`、`seeds=[11,22,33]`、`rho=0.0–0.9`（步长 0.1）、冷启动占比 40%、3 折 OOF、XGBoost 250 棵树 / depth 4 / lr 0.05。3 seed × 10 档 × 2 队列 × 3 折全量运行约 619 秒（本机 CPU）。

只做快速链路自检时，可缩小规模：

```bash
python experiments/relation_sensitivity/run_experiment.py \
  --out-dir /tmp/rs_quick --n 2000 --seeds 11 --rhos 0.0 0.3 0.6 0.9
```

## 文件

```
relation_sensitivity/
├── README.md                    # 本文件
├── run_experiment.py            # 数据生成、图构造、四臂、冷启动、OOF、指标、绘图
├── report.md                    # 完整实验报告（数字与结论以此为准）
├── logs/run.log                 # 逐 seed、逐 rho 运行日志
└── results/
    ├── results.json             # 逐 seed 全量指标、聚合均值/标准差、临界点、图诊断、映射
    ├── per_seed_metrics.csv     # 逐 seed 逐 rho 的四臂指标
    ├── per_seed_deltas.csv      # 逐 seed 逐 rho 的增量
    ├── tables.md                # 报告用汇总表
    └── curve_dlift5.png         # ΔLift@5% vs rho 曲线
```

## 局限

敏感性结论依赖合成 DGP：财富分布、行为噪声、标签噪声、度数–`rho` 相关、产品组合生成方式与模型选择都会移动临界点。3 个 seed 只描述离散度，不构成置信区间；`rho` 是名义混合参数，不是实测相关系数。详见 [report.md](report.md) 第 8 节。
