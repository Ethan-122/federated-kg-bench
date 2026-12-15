# Pokec 真实社交图 + Santander 客户拼接（稀疏拼接实验）

> **先读这个语义妥协**：结构侧是 **Pokec 社交网络的朋友关系**，不是共同账户、家庭、担保或
> 联名产品关系。朋友关系与"两人是否持有同一银行产品"没有机制上的必然联系。把 Santander
> 客户拼到 Pokec 节点上，只能检验"真实社交图的朋友同配水平够不够让关系特征有用"，
> **不能**当成银行真实关系的效果估计。

**问题**：真实社交图的同配水平（而不是合成数据设定的 rho）够不够让多跳关系特征在名单上有用？
覆盖率只有 20% 时会怎样？

## 流程（4 个脚本，按序执行）

| 步骤 | 脚本 | 作用 |
|---|---|---|
| 1 | `01_graph.py` | 读 Pokec 全图（1,632,803 节点 / 30,622,564 有向边，去重后 22,301,964 无向边），BFS 取子图 |
| 2 | `02_splice.py` | 按年龄分箱 + 分位数分层把 Santander 客户拼到子图节点上，生成两版关系表与各分段数据 |
| 3 | `03_eval.py` | 用引擎跑 k=0..3；**前段（seg1）选 k，后段（seg2）只验一次**；右删失处理 |
| 4 | `04_diagnose.py` | 覆盖率、关系特征稀疏度、top-5% 名单影响诊断 |

```bash
# 需要 Pokec（不入库，见下）与仓库根目录的 santander_cross_sell.csv
python experiments/sparse_splice/01_graph.py
python experiments/sparse_splice/02_splice.py
python experiments/sparse_splice/03_eval.py
python experiments/sparse_splice/04_diagnose.py
```

数据来源与校验：

| 文件 | 体积 | SHA256 |
|---|---:|---|
| `soc-pokec-relationships.txt.gz` | 132,454,730 B | `1A23E0EC8A4E497752125F6B3F01696FEA7FCDB696FA61D1E822FAF4D0D69B14` |
| `soc-pokec-profiles.txt.gz` | 435,512,787 B | `D4C6B0151CFA3571A7864EA12B06A7C5367E33ECBFE20358CF5420D76E40BAD9` |

画像文件单连接约 0.3 MB/s，`dl_profiles.py` 用 8 段 Range 并发下载后拼接。

## 结果（`results/`，主口径剔除右删失）

**在真实社交图的同配水平下、20% 覆盖率时，关系特征对名单没有实质帮助。**

| 臂 | seg2 Lift@5% | AUROC |
|---|---:|---:|
| 自身特征（k=0） | **5.00** | **0.839** |
| +1 / +2 / +3 跳关系特征（A 版） | 4.74 / 5.04 / 4.89 | 0.832–0.840 |
| +1 / +2 / +3 跳关系特征（B 版） | 5.00 / 5.04 / 4.78 | 0.832–0.840 |
| **只用关系特征**（不含自身特征） | 0.82–1.78 | 0.492–0.510 |

自身特征模型本身已很强（Lift@1% = 8.39），加关系特征没有提升；只用关系特征时与随机无异。

**负结果（必须一起读）**：

- **前段选 k、后段只验一次：6 次里 5 次选到 k=0**。唯一一次非零选择（B 版 seed0 选 k=3，
  前段 5.69 vs 5.43）在后段验证为 **5.00 = k=0**，+0.26 的"提升"完全消失——正是"同一份切分
  上挑最大值"的选择偏差。
- **覆盖率 20% 的后果**：854 个持有者里只有 157 个（18.4%）在关系图里可见；有边客户 1 跳
  可见持有者平均只有 **0.30 个**，78.4% 的有边客户 1 跳一个持有者都看不到。
- 因此这里的负结果**不能**推广为"关系无用"，只能说"在朋友关系 + 20% 覆盖率下，关系侧信息
  进不了模型"。

完整表格见 [`results/tables.md`](results/tables.md)，推导与诊断见 [`report.md`](report.md)。

## 文件

```
01_graph.py / 02_splice.py / 03_eval.py / 04_diagnose.py / dl_profiles.py
results/   eval_metrics.csv / select_verify.csv / tables.md / eval_results.json / *_stats.json
logs/      四步运行日志
report.md  完整报告
config.json 参数快照
```

数据（Pokec / Berka / Santander 拼接产物，合计约 555 MB）不入库，由上述脚本现场生成。

## 复现状态（2026-12-15）

- `03_eval.py` 用本机 Pokec 拼接产物（`data/engine/` 已存在）重跑核心一档：87 个数值与旧
  `eval_results.json` 完全一致，`select_verify.csv` 逐字节一致，仅 `runtime_seconds` 变化。
- `01_graph.py` / `02_splice.py` 未重跑（要读 542 MB Pokec 原始边与画像，产物未入库）。
