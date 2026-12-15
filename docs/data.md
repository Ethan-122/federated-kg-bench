# 数据要求与来源

## 总原则：数据不入库

本仓库**不提交任何原始数据、派生数据或实验中间产物**。纳入版本控制的只有：

- 下载 / 生成脚本（`fkgb.data`、`fkgb.synth`、各实验目录的数据准备脚本）；
- 校验信息（行数、sha256、体积）—— 写在本文件与各实验的 `config.json` 里；
- 实验结果（`experiments/*/results/`，JSON/CSV/MD，体积小、不可再生）。

`.gitignore` 对本仓库的数据目录做了显式排除，见根目录 `.gitignore`。

## 数据集清单

| 数据集 | 用于 | 体积 | 获取方式 | 校验 |
|---|---|---:|---|---|
| FB15k-237 | 联邦 KGE 主实验 | 约 23 MB | `fkgb prepare-data`（HF 镜像 → GitHub raw 回退） | 行数 + sha256，见 [`experiments/fb15k237_vertical_fede/data/README.md`](../experiments/fb15k237_vertical_fede/data/README.md) |
| FB15k-237 关系/实体切分 | 联邦切分 | < 1 MB | `fkgb make-splits`（确定性，seed 决定） | 由数据 + seed 完全决定 |
| DGraphFin（`dgraph.npz`） | 关系增益对照 | 约 769 MB | `https://hf-mirror.com/datasets/cryoushiwo/DGraph` → `DGraph/raw/dgraph.npz` | 镜像版本说明（20 维特征 / 欺诈 13,183） |
| Berka PKDD'99（8 张 `.asc`） | 真实关系锚点 | 约 66 MB | 镜像 tar.gz（21,221,515 B，sha256 `aa623a57…c18d9`） | `run_experiment.py` 启动时校验行数与 sha256 |
| SNAP soc-pokec（关系 + 画像） | 稀疏拼接 | 约 555 MB | SNAP 官方；画像用 `dl_profiles.py` 8 段并发下载 | sha256 `1A23E0EC…9B14`（关系）、`D4C6B015…BAD9`（画像） |
| Santander 客户产品宽表 | 业务侧 A/B、拼接 | 约 17 MB | 仓库所有者提供（不入库） | 无公开校验值 |
| 合成数据（客户/关系/持有） | 敏感性分析、工作台 demo | 按需生成 | `fkgb synth`、`experiments/potential_customer/synthetic.py` | seed + 参数决定，可完全复现 |

## 各实验的数据要求

### FB15k-237 联邦实验

- 三列 TSV（`head \t relation \t tail`），无表头，UTF-8。
- 期望行数：train 272,115 / valid 17,535 / test 20,466；实体 14,541 / 关系 237。
- `entity2id.txt` / `relation2id.txt` 由脚本按名称字典序生成（不同机器结果一致）。
- 目录约定：

```
experiments/fb15k237_vertical_fede/
├── data/FB15k-237/     # 下载产物（不入库）
└── data/splits/        # 生成的切分（不入库）
```

### 多跳挖掘 / 工作台

三张 CSV（列名可映射，工作台会自动识别）：

| 表 | 必需列 | 可选列 |
|---|---|---|
| 客户表 | `customer_id` + 任意特征列（数值直接用，低基数文本列 one-hot） | — |
| 关系表 | `src`, `dst`, `rel_type` | `ts`（时间，用于 `as_of` 截断） |
| 持有表 | `customer_id`, `product` | `date`（用于时间切分回测） |

`--target-product` 必须出现在持有表的 `product` 列里，且至少有一个客户持有。

### Berka 锚点

8 张表（`account` / `client` / `disp` / `loan` / `order` / `trans` / `card` / `district`），
`;` 分隔、无表头。标签只用 `loan.status` 的官方定义；关系只用 `disp` 的共同账户。

### Pokec 拼接

- 关系表是**有向**边表，需要无向化并去互惠重复（30,622,564 → 22,301,964）。
- 画像表 1,632,803 行，用于年龄分箱与分层匹配。
- Santander 客户按年龄分箱 + 分位数分层拼到子图节点上，覆盖率控制在 20%。

## 许可与引用

- FB15k-237：Toutanova & Chen, 2015；原始数据来自 Freebase，仅限研究用途，使用前请自行
  确认原始许可。
- DGraphFin：见官方仓库说明；本仓库使用的是 HF 镜像版本。
- Berka PKDD'99：学术数据集，官方源已下线，本仓库使用第三方镜像（无许可证声明）。
- Pokec：SNAP 公开数据集。
- Santander 数据：仓库所有者提供，不含在本仓库中。

本仓库尚未添加 `LICENSE` 文件；代码许可待仓库所有者确认。
