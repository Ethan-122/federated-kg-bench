# 数据说明：FB15k-237

## 数据集

FB15k-237 是 FB15k 的去冗余版本，常用于知识图谱补全/嵌入研究。

| 项目 | 数值 |
|---|---|
| 训练三元组 | 272,115 |
| 验证三元组 | 17,535 |
| 测试三元组 | 20,466 |
| 实体数 | 14,541 |
| 关系数 | 237 |

以上数值与 `FB15k-237/dataset_stats.json` 一致，由 `src/prepare_data.py` 在下载后按行数校验生成。

## 出处与引用

- 数据集出处（按本次实验约定引用）：Toutanova & Chen, 2015, *Observing the Time Dynamics of Knowledge Base Completion*。
- FB15k-237 通常也与 Toutanova et al., 2015, *Representing Text for Joint Embedding of Text and Knowledge Bases* 一并引用；投稿/引用前请按导师或期刊要求核对具体条目。
- 若使用本仓库，请同时注明代码与实验台来源。

## 下载地址

- 原始/官方分发（本仓库的格式来源）：
  <https://github.com/DeepGraphLearning/KnowledgeGraphEmbedding/tree/master/data/FB15k-237>
  对应 raw 文件：`https://raw.githubusercontent.com/DeepGraphLearning/KnowledgeGraphEmbedding/master/data/FB15k-237/{train,valid,test}.txt`
- 本仓库实际使用的镜像（国内网络）：
  `https://hf-mirror.com/datasets/KGraph/FB15k-237/resolve/main/data/{train,valid,test}.txt`
- `src/prepare_data.py` 会先尝试镜像、失败后回退到 GitHub raw；若目标文件已存在则跳过下载。

## 本目录文件

```
FB15k-237/
├── train.txt          # 272,115 行，每行 "head\trelation\ttail"
├── valid.txt          # 17,535 行
├── test.txt           # 20,466 行
├── entity2id.txt      # 14,541 行，"entity\tid"
├── relation2id.txt    # 237 行，"relation\tid"
└── dataset_stats.json # 规模统计与常见关系频次
```

- `train/valid/test.txt` 为原始三元组，tab 分隔。
- `entity2id.txt` / `relation2id.txt` 不是官方 id 映射，而是 `prepare_data.py` 对三个划分的实体/关系并集按名称字典序重新编号（保证可复现、与切分脚本一致）。
- `data/splits/` 下的 `split.json` 由 `src/make_splits.py` 生成，记录每个客户端的关系子集、训练三元组数与全局统计；实体 id 空间始终全局共享，valid/test 不切分。

## 许可与使用限制

- 本仓库仅将数据用于**学术研究**，不用于商业用途。
- 原始数据来自 Freebase；FB15k-237 的发布页未显式给出统一许可证。**使用前请自行确认原始许可、Freebase 条款及所在机构的合规要求**，本仓库不对许可作任何额外授权。
- 数据中不包含本仓库作者收集的个人信息；如涉及第三方数据权利，请以原始发布方声明为准。
