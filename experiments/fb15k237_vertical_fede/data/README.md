# 数据说明（FB15k-237）

**数据不入库。** 本目录只保留下载/生成脚本的入口与校验信息，运行时由
`fkgb prepare-data` 下载并生成 ID 映射。

## 下载与校验

```bash
fkgb prepare-data --data-dir experiments/fb15k237_vertical_fede/data/FB15k-237
# 等价于 python -m fkgb.cli prepare-data --data-dir ...
```

下载源（按顺序回退）：

1. HuggingFace 镜像 `https://hf-mirror.com/datasets/KGraph/FB15k-237/resolve/main/data`
2. GitHub raw `https://raw.githubusercontent.com/DeepGraphLearning/KnowledgeGraphEmbedding/master/data/FB15k-237`

## 校验信息（下载/生成后由脚本强制校验）

| 文件 | 行数 | 来源 | sha256 |
|---|---:|---|---|
| `train.txt` | 272,115 | 下载 | `6e4c2782169af21e9743f3b1d200886f5d595bf6bc504ec1351720949c5cdfae` |
| `valid.txt` | 17,535 | 下载 | `749cbe9d923bac7b9354da5614ecfed2e0220256d442c3e04a6b303db1f273d9` |
| `test.txt` | 20,466 | 下载 | `e2e35e8e6113de220140b6f44dc71a5207b0fc6872d575e874aefe13259b655b` |
| `entity2id.txt` | 14,541 | 由三个划分并集字典序生成 | `965a9d49ed539d9062ed697408d8002d5e08cb588ec895326989cd31c79904b1` |
| `relation2id.txt` | 237 | 同上 | `fbead43b851392ec7df4caf1358cdfd3c4530cc660f3e35d966564a24973f48e` |

`entity2id` / `relation2id` / `dataset_stats.json` 是本仓库生成的派生文件；关系/实体 ID
按名称字典序排列，因此不同机器上生成结果一致（sha256 相同）。

## 切分（同样是生成物，不入库）

`data/splits/` 由 `fkgb make-splits` 生成，给定数据与 seed 完全确定：

| 切分 | 生成命令 | 说明 |
|---|---|---|
| `rel_r{3,5,10}_seed{42,43,44}` | `fkgb make-splits --mode relation --num-clients N --seed S` | 主实验：关系互斥、实体共享 |
| `ent_r3_seed42` | `fkgb make-splits --mode entity --num-clients 3 --seed 42` | 横向对照切分（只生成，未训练） |

## 引用

- Toutanova & Chen, 2015, *Observing the Time Dynamics of Knowledge Base Completion*
- Toutanova et al., 2015, *Representing Text for Joint Embedding of Text and Knowledge Bases*

原始数据来自 Freebase，仅限研究用途；使用前请自行确认原始许可。
