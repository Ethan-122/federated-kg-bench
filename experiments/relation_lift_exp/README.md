# DGraphFin 关系信息增益对照实验

## 定位

本实验在 DGraphFin 欺诈图上做**机制验证**：只加节点特征、加关系特征、以及把边随机重连（保留度数）的零对照，三者对比，回答"关系特征带来的名单增益，有多少来自真实拓扑，有多少只是来自连接规模"。

结论只说明关系特征在名单排序上的机制价值，**不是对跨售/企业收益的预期**。完整设计与逐条结果见 [report.md](report.md)。

## 数据获取

原始数据不随仓库提交，需自行下载 `dgraph.npz`（约 769 MB）：

```
https://hf-mirror.com/datasets/cryoushiwo/DGraph/resolve/main/DGraph/raw/dgraph.npz
```

- 文件大小：769,131,182 B；SHA256 前 16 位：`038F1B0A5587D77D`。
- 版本注意：本实验使用镜像实测版本（20 维节点特征、欺诈正例 13,183 个）；DGraphFin 官方 README 写的是 17 维、15,509 个，两者不一致，引用时须注明"镜像实测版本"。
- 下载后放在仓库外任意路径（例如 `~/data/dgraph.npz`），**不要提交到 git**。

## 环境

原实验在 Python 3.10（WSL2）+ 16 核 CPU 上运行，无 GPU：

```bash
pip install numpy scipy scikit-learn
```

## 复现

以下命令在仓库根目录执行，`--data` 替换为本地 `dgraph.npz` 的实际路径：

```bash
# 主实验：A / B / C / D-leak / D-hist 五臂，逐期结果 → logs/result.json
python experiments/relation_lift_exp/run_experiment.py \
  --data /path/to/dgraph.npz \
  --out-dir experiments/relation_lift_exp/logs

# 增益拆解：仅度数/时间 vs 仅邻域聚合 → logs/decompose.json
python experiments/relation_lift_exp/decompose.py \
  --data /path/to/dgraph.npz \
  --out-dir experiments/relation_lift_exp/logs

# 打印汇总表与同配性诊断
python experiments/relation_lift_exp/analyze.py \
  --result experiments/relation_lift_exp/logs/result.json \
  --data /path/to/dgraph.npz
```

全流程约 75 秒（16 核 CPU，无 GPU）。`run_experiment.py` 也支持 `--quantiles`、`--max-iter`、`--shuffle-seed` 调整切分与模型；默认值与报告一致。

## 关键结论

- 加关系特征后 AUROC **0.7132 → 0.7901**，PR-AUC **0.0265 → 0.0437**，Lift@1% 由 2.33 升到 4.06（第 2 期最高 4.77）。
- 但边在同类内随机重连（保留度数）后，AUROC 仍有 **0.7774**、Lift@1% 4.21：**约 83% 的 AUROC 增益在真实拓扑被破坏后依然存在**。
- 只加度数/时间特征即可到 AUROC **0.7794**，占总增益 **86%**；真实邻域组成在度数之上只多 **+0.0127 AUROC**。
- 原因：已标注节点之间边的同配性为 **98.68%**，按正例率 1.27% 计算的随机期望为 **97.50%**，仅高出 1.18 个百分点；11 类边逐类也接近各自随机水平。
- 一句话：这份公开欺诈图能证明"连接规模带来增益"，**不能**证明"客户关系本身带来增益"。

## 文件

```
relation_lift_exp/
├── README.md               # 本文件
├── run_experiment.py       # 五臂对照主实验
├── decompose.py            # 度数/时间 vs 邻域组成 拆解
├── analyze.py              # 汇总表打印 + 同配性/度数诊断
├── report.md               # 完整实验报告（数字与结论以此为准）
├── run.log                 # 主实验运行日志
├── decompose.log           # 拆解运行日志
└── logs/
    ├── result.json         # 五臂逐期结果（AUROC、PR-AUC、Lift@k）
    └── decompose.json      # 特征分组拆解结果
```

## 局限

单数据集、单模型、单组时间切点、单 shuffle 种子，未做多种子方差估计；特征手工构造且未调参，绝对数值不可与文献或官方榜单比较。节点特征无时间戳，只能作静态快照假定；同配性诊断只覆盖两端均有标签的 12.5% 边。详见 [report.md](report.md) 第 9 节。
