#!/bin/bash
# ============================================================
# tmux 会话启动脚本 - 自动生成
# 用法: bash start_tmux.sh
# 然后使用 tmux attach -t training 接入会话
# ============================================================

SESSION="training"

# 如果会话已存在，先关闭
tmux kill-session -t "$SESSION" 2>/dev/null || true

# 创建新会话
tmux new-session -d -s "$SESSION" \
    -x 200 -y 50

    send-keys 'python train.py --seed 1' C-m
    split-window -h
    send-keys 'python train.py --seed 2' C-m
    split-window -h
    send-keys 'python train.py --seed 3' C-m


# 同步布局
tmux select-layout -t "$SESSION" even-horizontal

echo "tmux 会话 '$SESSION' 已启动"
echo "使用 'tmux attach -t $SESSION' 接入会话"
echo "使用 Ctrl+B D 脱离会话"
