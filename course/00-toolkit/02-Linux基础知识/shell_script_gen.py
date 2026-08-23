import os
from typing import Optional


def generate_bash_script(
    script_name: str = "train.sh",
    train_command: str = "python train.py",
    epochs: int = 100,
    lr: float = 0.001,
    data_dir: str = "/data/dataset",
    gpu_ids: str = "0",
    use_nohup: bool = True,
    log_dir: str = "logs",
) -> str:
    """生成一个完整的训练脚本模板。"""
    timestamp = "${TIMESTAMP}"
    log_file = f"{log_dir}/run_{timestamp}.log"
    pid_file = f"{log_dir}/run_{timestamp}.pid"

    nohup_block = ""
    if use_nohup:
        nohup_block = f"""
# 后台运行并记录PID
nohup {train_command} "$@" > $LOG_FILE 2>&1 &
echo $! > $PID_FILE
echo "训练已启动, PID=$(cat $PID_FILE)"
echo "日志文件: $LOG_FILE"
echo "使用 'tail -f $LOG_FILE' 跟踪日志"
echo "使用 'kill $(cat $PID_FILE)' 终止训练"
"""

    script = f"""#!/bin/bash
# ============================================================
# 训练脚本模板 - 自动生成
# 用法: bash {script_name} [额外参数...]
# 示例: bash {script_name} --batch_size 64
# ============================================================

set -euo pipefail

# ---- 配置参数 ----
LR=${{LR:-{lr}}}
EPOCHS=${{EPOCHS:-{epochs}}}
DATA_DIR=${{DATA_DIR:-{data_dir}}}
GPU_IDS=${{GPU_IDS:-{gpu_ids}}}
LOG_DIR="${{LOG_DIR:-{log_dir}}}"

# ---- 生成时间戳 ----
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="{log_file}"
PID_FILE="{pid_file}"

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
run_experiment() {{
    local seed=$1
    echo ""
    echo "===== 开始实验: seed=$seed ====="
    CUDA_VISIBLE_DEVICES="$GPU_IDS" {train_command} \\
        --lr "$LR" \\
        --epochs "$EPOCHS" \\
        --seed "$seed" \\
        --data "$DATA_DIR" \\
        "${{@:2}}" 2>&1 | tee -a "$LOG_FILE"
}}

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

{nohup_block}

# ---- 汇总 ----
echo ""
echo "============================================"
echo "所有实验完成！"
echo "日志文件: $LOG_FILE"
echo "============================================"
"""
    return script


def generate_tmux_script(
    session_name: str = "training",
    commands: Optional[list] = None,
) -> str:
    """生成 tmux 会话启动脚本。"""
    if commands is None:
        commands = [
            "python train.py --seed 1",
            "python train.py --seed 2",
            "python train.py --seed 3",
        ]

    panes = ""
    for i, cmd in enumerate(commands):
        if i == 0:
            panes += f"    send-keys '{cmd}' C-m\n"
        else:
            panes += f"    split-window -h\n"
            panes += f"    send-keys '{cmd}' C-m\n"

    script = f"""#!/bin/bash
# ============================================================
# tmux 会话启动脚本 - 自动生成
# 用法: bash start_tmux.sh
# 然后使用 tmux attach -t {session_name} 接入会话
# ============================================================

SESSION="{session_name}"

# 如果会话已存在，先关闭
tmux kill-session -t "$SESSION" 2>/dev/null || true

# 创建新会话
tmux new-session -d -s "$SESSION" \\
    -x 200 -y 50

{panes}

# 同步布局
tmux select-layout -t "$SESSION" even-horizontal

echo "tmux 会话 '$SESSION' 已启动"
echo "使用 'tmux attach -t $SESSION' 接入会话"
echo "使用 Ctrl+B D 脱离会话"
"""
    return script


def generate_data_sync_script(
    source: str = "./data",
    destination: str = "user@server:/data/backup",
    exclude_patterns: Optional[list] = None,
) -> str:
    """生成数据同步脚本。"""
    if exclude_patterns is None:
        exclude_patterns = ["*.pyc", "__pycache__", ".git", "*.tmp"]

    exclude_block = "\n".join(
        f'    --exclude="{pat}" \\' for pat in exclude_patterns
    )

    script = f"""#!/bin/bash
# ============================================================
# 数据同步脚本 - 基于 rsync
# 用法: bash sync_data.sh
# ============================================================

SOURCE="{source}"
DEST="{destination}"

echo "从 $SOURCE 同步到 $DEST"
echo ""

rsync -avzP --partial \\
{exclude_block}
    "$SOURCE/" "$DEST/"

echo ""
echo "同步完成！"
"""
    return script


def generate_systemd_service(
    service_name: str = "model-server",
    exec_start: str = "/opt/conda/envs/LLM/bin/python -m uvicorn main:app",
    working_dir: str = "/opt/services/model-server",
    user: str = "www-data",
) -> str:
    """生成 systemd 服务配置。"""
    script = f"""[Unit]
Description={service_name} - ML Model Serving Service
After=network.target

[Service]
Type=simple
User={user}
WorkingDirectory={working_dir}
ExecStart={exec_start}
Restart=always
RestartSec=5
StandardOutput=journal
StandardError=journal
SyslogIdentifier={service_name}

# 环境变量
Environment=ENVIRONMENT=production
Environment=LOG_LEVEL=info

# 安全加固
NoNewPrivileges=true
ProtectSystem=strict
ReadWritePaths={working_dir} /var/log

[Install]
WantedBy=multi-user.target
"""
    return script


def generate_all(output_dir: str = "."):
    """生成所有脚本模板到指定目录。"""
    os.makedirs(output_dir, exist_ok=True)

    scripts = {
        "train.sh": generate_bash_script(),
        "start_tmux.sh": generate_tmux_script(),
        "sync_data.sh": generate_data_sync_script(),
        "model-server.service": generate_systemd_service(),
    }

    for filename, content in scripts.items():
        filepath = os.path.join(output_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"已生成: {filepath}")

    print(f"\n共生成 {len(scripts)} 个脚本模板到 {output_dir}")
    print("注意：在 Linux 环境中使用前需 chmod +x 添加执行权限")