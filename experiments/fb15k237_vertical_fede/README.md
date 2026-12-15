# FB15k-237 纵向联邦知识图谱嵌入（TransE / FedE）

**问题**：多机构共享客户实体、但每家的关系互不重叠时，只交换实体表示（不上传三元组）
能否恢复集中式训练的可用性？代价是什么？

**设定**：实体空间全局共享（14,541 个实体在所有客户端一致）；237 个关系按 seed 互斥地
分配给 N 个客户端；valid/test 全局不切分，所有方法都在完整 20,466 条 test 上做 filtered 评估。

## 三种对照

| 臂 | 训练数据 | 预算 |
|---|---|---|
| Local-only | 仅 client 0 的关系子集 | 100 epoch |
| Centralized | 全量训练集（上界参考） | 100 epoch |
| FedE | 每轮各客户端本地训练 10 epoch，服务器按实体出现次数加权平均实体表 | 10 轮 × 10 epoch = 100 |

FedE 聚合只上传实体嵌入（关系嵌入与优化器状态留在本地），因此每轮上传量为
`num_entities × dim × 4 bytes × num_clients`。

## 复现

```bash
pip install -e ".[kge]"          # 仓库根目录；需要 torch（CPU 版即可）

# 链路自检：epochs=2、rounds=2，约 30-60 秒，结果写 results/logs/quick/
bash experiments/fb15k237_vertical_fede/run_all.sh --quick

# 完整复现：3 seed × N=3/5/10，约 60-75 分钟
bash experiments/fb15k237_vertical_fede/run_all.sh
```

`run_all.sh` 幂等：数据已存在跳过下载、切分已存在跳过生成、正式模式下已有日志也跳过。
数据不随仓库分发，首次运行会下载 FB15k-237 并校验 sha256 与行数（见
[`data/README.md`](data/README.md)）。

只跑指定组合：

```bash
bash experiments/fb15k237_vertical_fede/run_all.sh --seeds "42" --clients "3 10"
```

## 结果（数字均来自 `results/logs/*.json`）

### 三种方法 × 三个 seed（R3 切分）

均值 ± 样本标准差（n=3）。来源：`results/logs/transe_local_client0_r3_seed{42,43,44}.json`、
`results/logs/transe_full_reference_seed{42,43,44}.json`、
`results/logs/fede_rel_r3_r10x10_seed{42,43,44}.json`。

| 方法 | MRR | Hits@1 | Hits@10 |
|---|---|---|---|
| Local-only (client 0) | 0.0765 ± 0.0073 | 0.0481 ± 0.0083 | 0.1345 ± 0.0029 |
| Centralized | 0.1920 ± 0.0006 | 0.1204 ± 0.0004 | 0.3326 ± 0.0022 |
| FedE（10×10） | 0.1963 ± 0.0013 | 0.1223 ± 0.0019 | 0.3414 ± 0.0017 |

FedE − Centralized 的 MRR 差值：+0.00397 / +0.00280 / +0.00603（范围 +0.0028 ~ +0.0061，
均值 +0.0043）。三 seed 全为正但幅度小，n=3 未做显著性检验，只表述为"持平并稳定小幅领先"。

### N=3/5/10：覆盖率与已覆盖精度（seed=42）

"覆盖率"= client 0 自有关系命中的 test 三元组占比；"已覆盖精度"只在该子集上评估。
来源：`data/splits/rel_r{3,5,10}_seed42/split.json`（可再生）、
`results/logs/transe_local_client0_r{3,5,10}_seed42.json`、
`results/logs/fede_rel_r{3,5,10}_r10x10_seed42.json`。

| N | 每客户端平均关系数 | client 0 覆盖 test | Local 已覆盖 MRR | FedE 同子集 MRR | Local 全量 MRR | FedE 全量 MRR |
|---|---|---|---|---|---|---|
| 3 | 79.0 | 6,942 / 20,466 = 33.92% | 0.2393 | 0.2223 | 0.0819 | 0.1957 |
| 5 | 47.4 | 5,022 / 20,466 = 24.54% | 0.1730 | 0.1649 | 0.0433 | 0.1961 |
| 10 | 23.7 | 2,360 / 20,466 = 11.53% | 0.2068 | 0.1974 | 0.0255 | 0.1996 |

**结论**：联邦买到的是覆盖面（33.9% / 24.5% / 11.5% → 100%），不是已覆盖关系上的精度。
在 client 0 自己的关系上 Local 反而更准（N=3：0.2393 vs 0.2223）；未覆盖部分 Local 仅
0.0011–0.0019，等同随机，而 FedE 全量仍有 0.1957–0.1996。

完整逐轮曲线与过程记录见 [`results/reports/纵向恢复率实验.md`](results/reports/纵向恢复率实验.md)
与 [`results/reports/纵向联邦KG_实验结论.md`](results/reports/纵向联邦KG_实验结论.md)。

## 已知限制

- **单数据集、单模型**：仅 FB15k-237 + TransE，未测 ComplEx / RotatE / 图神经网络。
- **未调参**：三种方法共用固定超参（dim=100、lr=1e-3、batch=1024、neg 1:1、margin=1.0），
  未按 test 选轮次；绝对数值不可与文献中调参后的结果直接比较。
- **未做隐私攻击评估**：只交换实体嵌入仍存在泄露面（成员/属性推断、嵌入反演）；
  本仓库只做 filtered 评估，没有差分隐私或攻击实验。
- **未做横向切分训练对照**：实体不重叠时实体表无法对齐，FedE 式聚合不适用
  （`make-splits --mode entity` 只生成切分，未训练）。
- **统计强度有限**：多 seed 只覆盖 R3（n=3）；N 扫描主表为 seed=42（N=10 另有 seed=43 复验）。

## 结果文件

```
results/
├── logs/                 14 份正式日志（transe_* / fede_*，JSON）
└── reports/              过程记录与结论文档
```
