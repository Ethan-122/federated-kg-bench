# DGraphFin 关系信息增益对照（真实图，时间切分）

> **场景声明**：这是公开欺诈图上的机制验证，**不是**跨售收益预期。

**问题**：在真实图上加关系特征，增益来自"关系内容"，还是只是"多知道了一个人有没有邻居"？

**三臂 + 两条诊断臂**：

| 臂 | 特征 |
|---|---|
| A | 仅节点自带 20 维特征 |
| B | A + 关系特征（按 `ts < cutoff` 截断的真实图：度数、类型度数、1/2 跳邻域均值、余弦、时间统计） |
| C | A + 关系特征（边在同类内随机重连，**保留每个节点出度**）——零对照 |
| D-leak | B + 邻域标签均值（用全部标签，故意泄漏，只作诊断） |
| D-hist | B + 邻域标签均值（只用评分时点之前已出现节点的标签，伪历史） |

**切分**：严格按边时间戳。训练用 `t_first < B0` 的已标注节点（728,596 个，评估时点 B0=369）；
测试分 3 个互不重叠期次（103,779 / 105,016 / 104,370 个），第 k 期名单 = 在
`[B_{k-1}, B_k)` 首次出现的节点，在 `B_k` 评分，特征只用 `ts < B_k` 的边。期边界取已标注
节点首次出现时间的 70%/80%/90% 分位。

## 复现

```bash
# 需要 DGraphFin 镜像（约 769 MB，不入库）：
# https://hf-mirror.com/datasets/cryoushiwo/DGraph → DGraph/raw/dgraph.npz
pip install -e ".[all]"     # 需要 scipy
python experiments/relation_lift_exp/run_experiment.py --data /path/to/dgraph.npz --out-dir experiments/relation_lift_exp/logs
python experiments/relation_lift_exp/decompose.py      --data /path/to/dgraph.npz --out-dir experiments/relation_lift_exp/logs
```

产物：`logs/result.json`（各臂指标）、`logs/decompose.json`（增益按列分组拆解）。

## 结果（`logs/result.json`）

| 指标 | A（仅节点特征） | B（+关系特征） | C（随机重连零对照） |
|---|---:|---:|---:|
| AUROC | 0.7132 | **0.7901** | 0.7774 |
| PR-AUC | 0.0265 | **0.0437** | — |
| Lift@1%（第 1 期） | 2.33 | **4.06** | 4.21 |

**负结果（这是本实验最重要的部分）**：

- **83% 的 AUROC 增益在真实拓扑被破坏后依然存在**（C 臂 0.7774 vs B 臂 0.7901）。
- 只加度数/时间特征就到 0.7794，占总增益 **86%**；真实邻域组成在度数之上只多 **+0.0127 AUROC**。
- 已标注节点间边的同配性 98.68%，按正例率 1.27% 的随机期望为 97.50%，仅高 1.18 个百分点。
- 因此这份图能证明"连接规模带来增益"，**不能**证明"客户关系本身带来增益"。
- 镜像数据版本与官方 README 不一致（20 维特征 / 欺诈 13,183 vs 官方 17 维 / 15,509），
  引用时必须注明"镜像实测版本"。

## 数据

`dgraph.npz` 不入库：镜像地址、版本说明与复现命令见上；体积约 769 MB。

## 文件

```
run_experiment.py   三臂 + 两条诊断臂
decompose.py        把 B 的增益按列拆成"度数/活跃度"与"邻域组成"
analyze.py          结果汇总
logs/               result.json / decompose.json / run.log / decompose.log
report.md           完整报告
config.json         参数快照
```

## 复现状态（2026-12-15）

- **无法验证**：本机没有 `dgraph.npz`（769 MB），仓库也不分发；`logs/*.json` 是历史产物，
  重构后没有再跑过。复现时按 `report.md` 的下载说明取数据后执行本目录脚本。
