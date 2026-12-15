#!/usr/bin/env bash
# 一键复现：数据准备 → 关系切分 → Local / Centralized / FedE → 汇总
#
# 预计耗时（16 核 CPU、无 GPU）：
#   完整模式（seeds 42 43 44 × clients 3 5 10）：约 60-75 分钟
#   --quick（epochs=2、rounds=2，默认只跑 seed 42 / N=3）：约 30-60 秒
#
# 用法（需先 `pip install -e .` 或 `pip install -e ".[kge]"`）：
#   bash run_all.sh                          # 完整复现
#   bash run_all.sh --quick                  # 链路自检
#   bash run_all.sh --seeds "42 43" --clients "3 10"
#   PYTHON=/opt/sfenv/bin/python bash run_all.sh
#
# 幂等：数据已存在跳过下载；切分已存在跳过生成；完整模式下已有日志也跳过。
# 任何一步失败立即退出。

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
DATA_DIR="$ROOT/data/FB15k-237"
SPLIT_DIR="$ROOT/data/splits"
RESULT_DIR="$ROOT/results"

SEEDS="42 43 44"
CLIENTS="3 5 10"
QUICK=0
SEEDS_SET=0
CLIENTS_SET=0

while [ $# -gt 0 ]; do
  case "$1" in
    --seeds)
      SEEDS="$2"; SEEDS_SET=1; shift 2 ;;
    --clients)
      CLIENTS="$2"; CLIENTS_SET=1; shift 2 ;;
    --quick)
      QUICK=1; shift ;;
    -h|--help)
      sed -n '2,20p' "$0"; exit 0 ;;
    *)
      echo "[error] 未知参数：$1" >&2; exit 2 ;;
  esac
done

if [ "$QUICK" = "1" ]; then
  EPOCHS=2
  ROUNDS=2
  LOCAL_EPOCHS=2
  LOG_DIR="$RESULT_DIR/logs/quick"
  [ "$SEEDS_SET" = "0" ] && SEEDS="42"
  [ "$CLIENTS_SET" = "0" ] && CLIENTS="3"
else
  EPOCHS=100
  ROUNDS=10
  LOCAL_EPOCHS=10
  LOG_DIR="$RESULT_DIR/logs"
fi
FEDE_TAG="r${ROUNDS}x${LOCAL_EPOCHS}"

mkdir -p "$LOG_DIR"
trap 'echo "[error] 命令失败：$BASH_COMMAND" >&2' ERR

run() {
  echo "[cmd] $*"
  "$@"
}

fkgb() {
  run "$PYTHON" -m fkgb.cli "$@"
}

echo "experiment=$ROOT"
echo "python=$PYTHON"
echo "mode=$([ "$QUICK" = "1" ] && echo quick || echo full) seeds=[$SEEDS] clients=[$CLIENTS] epochs=$EPOCHS rounds=$ROUNDS local_epochs=$LOCAL_EPOCHS"
echo "logs=$LOG_DIR"

# 1) 数据：已存在则跳过下载（下载后会校验 sha256 与行数）
echo "== 1/5 数据 =="
if [ -s "$DATA_DIR/train.txt" ] && [ -s "$DATA_DIR/valid.txt" ] && [ -s "$DATA_DIR/test.txt" ]; then
  echo "[skip] $DATA_DIR 已存在训练/验证/测试文件"
else
  fkgb prepare-data --data-dir "$DATA_DIR"
fi

# 2) 切分：已存在则跳过
echo "== 2/5 关系切分 =="
for N in $CLIENTS; do
  for S in $SEEDS; do
    SPLIT_FILE="$SPLIT_DIR/rel_r${N}_seed${S}/split.json"
    if [ -s "$SPLIT_FILE" ]; then
      echo "[skip] $SPLIT_FILE 已存在"
    else
      fkgb make-splits --mode relation --num-clients "$N" --seed "$S" \
        --data-dir "$DATA_DIR" --out-dir "$SPLIT_DIR"
    fi
  done
done

# 3) Local-only：每个 N、每个 seed
echo "== 3/5 Local-only =="
for N in $CLIENTS; do
  for S in $SEEDS; do
    OUT="$LOG_DIR/transe_local_client0_r${N}_seed${S}.json"
    if [ "$QUICK" = "0" ] && [ -s "$OUT" ]; then
      echo "[skip] $OUT 已存在"
    else
      fkgb train --data-dir "$DATA_DIR" \
        --split-file "$SPLIT_DIR/rel_r${N}_seed${S}/split.json" --client 0 \
        --epochs "$EPOCHS" --seed "$S" --out "$OUT"
    fi
  done
done

# 4) Centralized：每个 seed（与切分无关）
echo "== 4/5 Centralized =="
for S in $SEEDS; do
  OUT="$LOG_DIR/transe_full_reference_seed${S}.json"
  if [ "$QUICK" = "0" ] && [ -s "$OUT" ]; then
    echo "[skip] $OUT 已存在"
  else
    fkgb train --data-dir "$DATA_DIR" --train-file "$DATA_DIR/train.txt" \
      --epochs "$EPOCHS" --seed "$S" --out "$OUT"
  fi
done

# 5) FedE：每个 N、每个 seed
echo "== 5/5 FedE =="
for N in $CLIENTS; do
  for S in $SEEDS; do
    OUT="$LOG_DIR/fede_rel_r${N}_${FEDE_TAG}_seed${S}.json"
    if [ "$QUICK" = "0" ] && [ -s "$OUT" ]; then
      echo "[skip] $OUT 已存在"
    else
      fkgb federated --data-dir "$DATA_DIR" \
        --split-file "$SPLIT_DIR/rel_r${N}_seed${S}/split.json" \
        --rounds "$ROUNDS" --local-epochs "$LOCAL_EPOCHS" --seed "$S" --out "$OUT"
    fi
  done
done

# 6) 汇总
echo "== 汇总 =="
run "$PYTHON" "$ROOT/scripts/summarize.py" \
  --log-dir "$LOG_DIR" --split-dir "$SPLIT_DIR" \
  --seeds $SEEDS --clients $CLIENTS --fede-tag "$FEDE_TAG"

echo "[done] 结果日志：$LOG_DIR"
