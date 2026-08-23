#!/bin/bash
# ============================================================
# 数据同步脚本 - 基于 rsync
# 用法: bash sync_data.sh
# ============================================================

SOURCE="./data"
DEST="user@server:/data/backup"

echo "从 $SOURCE 同步到 $DEST"
echo ""

rsync -avzP --partial \
    --exclude="*.pyc" \
    --exclude="__pycache__" \
    --exclude=".git" \
    --exclude="*.tmp" \
    "$SOURCE/" "$DEST/"

echo ""
echo "同步完成！"
