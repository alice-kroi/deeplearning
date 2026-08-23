#!/bin/bash
# ============================================================
# 训练脚本模板 - 自动生成
# 用法: bash train.sh [额外参数...]
# 示例: bash train.sh --batch_size 64
# ============================================================

set -euo pipefail

# ---- 配置参数 ----
LR=${LR:-0.001}
EPOCHS=${EPOCHS:-100}
DATA_DIR=${DATA_DIR:-/data/dataset}
GPU_IDS=${GPU_IDS:-0}
LOG_DIR="${LOG_DIR:-logs}"

# ---- 生成时间戳 ----
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="logs/run_${TIMESTAMP}.log"
PID_FILE="logs/run_${TIMESTAMP}.pid"

# ---- 创建日志目录 ----
mkdir -p "$LOG_DIR"

# ---- 参数校验 ----
if [ ! -d "$DATA_DIR" ]; then
    echo "[错误] 数据目录不存在: $DATA_DIR" >&2
    exit 1
fi

if [ ! -f "train.py" ]; then
    echo "[错误] train.py 不存在" >&2
    exit 1
fi

# ---- 打印配置 ----
echo "============================================"
echo "训练配置"
echo "============================================"
echo "学习率: $LR"
echo "训练轮数: $EPOCHS"
echo "数据目录: $DATA_DIR"
echo "GPU: $GPU_IDS"
echo "日志目录: $LOG_DIR"
echo "============================================"

# ---- 训练函数 ----
run_experiment() {
    local seed=$1
    echo ""
    echo "===== 开始实验: seed=$seed ====="
    CUDA_VISIBLE_DEVICES="$GPU_IDS" python train.py \
        --lr "$LR" \
        --epochs "$EPOCHS" \
        --seed "$seed" \
        --data "$DATA_DIR" \
        "${@:2}" 2>&1 | tee -a "$LOG_FILE"
}

# ---- 主流程 ----
if [ $# -gt 0 ]; then
    # 有额外参数时直接运行
    echo "使用自定义参数: $@"
    run_experiment 42 "$@"
else
    # 默认3个seed
    for seed in 1 2 3; do
        run_experiment "$seed"
    done
fi


# 后台运行并记录PID
nohup python train.py "$@" > $LOG_FILE 2>&1 &
echo $! > $PID_FILE
echo "训练已启动, PID=$(cat $PID_FILE)"
echo "日志文件: $LOG_FILE"
echo "使用 'tail -f $LOG_FILE' 跟踪日志"
echo "使用 'kill $(cat $PID_FILE)' 终止训练"


# ---- 汇总 ----
echo ""
echo "============================================"
echo "所有实验完成！"
echo "日志文件: $LOG_FILE"
echo "============================================"
