"""Linux 基础知识教学：算法工程师必备命令演示。

本脚本用 Python 的 subprocess 跨平台演示 Linux 关键命令：
1. ShellCommand helper 类：封装 subprocess.run
2. 跨平台命令实测（python --version, echo, dir/ls）
3. Linux 专属命令模拟（ls -l, grep, ps, nvidia-smi）
4. GPU 监控模拟：nvidia-smi 输出解析与合成数据演示
5. conda 环境管理演示：列出环境、导出 environment.yml
6. 训练脚本模板生成器：含 nohup + 日志重定向 + PID 管理
7. Shell 脚本解析：变量替换 ${VAR} / 参数扩展演示
8. 进程管理演示：用 multiprocessing 启动子进程并查看

所有 Linux 专属命令都用"命令说明 + 模拟输出"模式，确保 Windows 下也能运行。

运行：python 02-Linux基础知识.py
依赖：仅标准库 + torch（用于模拟训练任务）
"""

import os
import sys
import json
import time
import subprocess
import platform
import multiprocessing
from datetime import datetime


# ============================================================
# 一、ShellCommand helper 类
# ============================================================

class ShellCommand:
    """封装 subprocess.run，统一返回 (stdout, stderr, returncode)。

    用法：
        cmd = ShellCommand("python --version")
        stdout, stderr, rc = cmd.run()
    """

    def __init__(self, command, shell=True, cwd=None):
        self.command = command
        self.shell = shell
        self.cwd = cwd

    def run(self, timeout=10):
        """执行命令，返回 (stdout, stderr, returncode) 三元组。"""
        try:
            result = subprocess.run(
                self.command,
                shell=self.shell,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=self.cwd,
            )
            return result.stdout, result.stderr, result.returncode
        except subprocess.TimeoutExpired:
            return "", "命令超时", -1
        except Exception as e:
            return "", f"执行失败: {e}", -2

    def safe_run(self, timeout=10):
        """执行命令，失败时不抛异常，返回字典格式的结果。"""
        stdout, stderr, rc = self.run(timeout=timeout)
        return {
            "command": self.command,
            "stdout": stdout.strip(),
            "stderr": stderr.strip(),
            "returncode": rc,
            "success": rc == 0,
        }


# ============================================================
# 二、跨平台命令实测
# ============================================================

def demo_cross_platform_commands():
    """演示在 Windows/Linux 都能跑的命令。"""
    print("  实测跨平台命令：")

    # python 版本
    r = ShellCommand("python --version").safe_run()
    print(f"    $ python --version")
    print(f"      -> {r['stdout']}{r['stderr']} (rc={r['returncode']})")

    # echo
    r = ShellCommand('echo "Hello, Linux 教程"').safe_run()
    print(f"    $ echo \"Hello, Linux 教程\"")
    print(f"      -> {r['stdout']} (rc={r['returncode']})")

    # 当前工作目录
    r = ShellCommand("cd").safe_run() if sys.platform == "win32" \
        else ShellCommand("pwd").safe_run()
    cmd_name = "cd" if sys.platform == "win32" else "pwd"
    print(f"    $ {cmd_name}")
    print(f"      -> {r['stdout']} (rc={r['returncode']})")

    # 平台信息
    print(f"    [平台] sys.platform={sys.platform}, "
          f"system={platform.system()} {platform.release()}")


# ============================================================
# 三、Linux 专属命令模拟
# ============================================================

def demo_linux_commands_simulated():
    """模拟 Linux 专属命令（ls/grep/ps 等），打印命令说明与模拟输出。"""
    print("  模拟 Linux 专属命令（Windows 下不可用，仅展示用法与输出）：\n")

    # ls -lah
    print("  [命令] ls -lah  —— 长格式+隐藏文件+人类可读大小")
    print("  [说明] 列出当前目录所有文件的权限、属主、大小、修改时间")
    print("  [模拟输出]")
    print("    total 24M")
    print("    drwxr-xr-x  5 user user 4.0K Aug  8 10:00 .")
    print("    drwxr-xr-x 10 user user 4.0K Aug  8 09:30 ..")
    print("    -rw-r--r--  1 user user  18M Aug  8 09:55 model.pth")
    print("    -rw-r--r--  1 user user 2.3K Aug  8 09:40 train.py")
    print("    drwxr-xr-x  3 user user 4.0K Aug  8 09:35 data/")
    print("")

    # grep
    print("  [命令] grep -n 'loss' train.log")
    print("  [说明] 在 train.log 中搜索含 'loss' 的行，显示行号")
    print("  [模拟输出]")
    print("    12:[epoch=1] loss=0.8523 acc=0.5421")
    print("    13:[epoch=2] loss=0.6234 acc=0.6890")
    print("    14:[epoch=3] loss=0.4521 acc=0.7823")
    print("")

    # ps + grep + awk
    print("  [命令] ps aux | grep python | awk '{print $2, $11, $12}'")
    print("  [说明] 找出所有 python 进程，打印 PID 和命令")
    print("  [模拟输出]")
    print("    3000 python train.py --lr 0.001 --epochs 100")
    print("    3124 python eval.py --ckpt best.pth")
    print("")

    # 管道组合：统计训练日志平均 loss
    print("  [命令] grep 'loss' train.log | awk -F'loss=' '{print $2}' "
          "| awk '{sum+=$1; n++} END {print sum/n}'")
    print("  [说明] 管道组合：grep 过滤 -> awk 提取 loss 值 -> awk 求平均")
    print("  [模拟输出]")
    print("    0.6426")
    print("")

    # du / df
    print("  [命令] du -sh /data/* | sort -h")
    print("  [说明] 查看 /data 下各子目录大小并按大小排序")
    print("  [模拟输出]")
    print("    4.0K  /data/config")
    print("    1.2G  /data/cifar10")
    print("    8.5G  /data/imagenet")
    print("    18G   /data/checkpoints")
    print("")

    # find
    print("  [命令] find . -name '*.py' -mtime -7 | xargs wc -l | tail -1")
    print("  [说明] 找 7 天内修改的 .py 文件，统计总行数")
    print("  [模拟输出]")
    print("    2345 total")
    print("")


# ============================================================
# 四、GPU 监控模拟（nvidia-smi 解析）
# ============================================================

def simulate_nvidia_smi():
    """模拟 nvidia-smi 输出（无 GPU 时演示格式与解析）。"""
    # 合成 GPU 状态数据
    gpus = [
        {
            "index": 0,
            "name": "NVIDIA A100-SXM4-80GB",
            "driver_version": "535.104.05",
            "cuda_version": "12.2",
            "mem_used": 31234,
            "mem_total": 81920,
            "util": 87,
            "temp": 65,
            "power_draw": 280.5,
            "power_limit": 400,
            "processes": [
                {"pid": 3000, "name": "python", "mem": 28000},
            ],
        },
        {
            "index": 1,
            "name": "NVIDIA A100-SXM4-80GB",
            "driver_version": "535.104.05",
            "cuda_version": "12.2",
            "mem_used": 512,
            "mem_total": 81920,
            "util": 0,
            "temp": 32,
            "power_draw": 45.2,
            "power_limit": 400,
            "processes": [],
        },
    ]

    print("  [命令] nvidia-smi")
    print("  [说明] 查看 GPU 状态（显存、利用率、温度、占用进程）")
    print("  [模拟输出]")
    print("  " + "=" * 76)
    print(f"  +-----------------------------------------------------------------------------+")
    print(f"  | NVIDIA-SMI 535.104.05   Driver Version: 535.104.05   CUDA Version: 12.2     |")
    print(f"  +-------------------------------+----------------------+----------------------+")
    print(f"  | GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC|")
    print(f"  | Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M.|")
    print(f"  |                               |                      |               MIG M.|")
    print(f"  |===============================+======================+======================|")
    for g in gpus:
        mem_pct = g["mem_used"] / g["mem_total"] * 100
        print(f"  |   {g['index']}  {g['name'][:18]:<18}  On  | 00000000:01:00.0 Off |                    |")
        print(f"  | N/A   {g['temp']}C    P0  {g['power_draw']:>5.1f}W / {g['power_limit']}W | "
              f"{g['mem_used']:>5}MiB / {g['mem_total']}MiB |     {g['util']}%      Default|")
        print(f"  |                               |                      |                  N/A|")
    print(f"  +-------------------------------+----------------------+----------------------+")
    print()
    print(f"  +-----------------------------------------------------------------------------+")
    print(f"  | Processes:                                                                  |")
    print(f"  |  GPU   GI   CI        PID   Type   Process name                  GPU memory |")
    print(f"  |        ID   ID                                                   Usage     |")
    print(f"  |=============================================================================|")
    for g in gpus:
        if g["processes"]:
            for p in g["processes"]:
                print(f"  |    {g['index']}   N/A  N/A      {p['pid']}      C   "
                      f"python                          {p['mem']}MiB    |")
        else:
            print(f"  |    {g['index']}   N/A  N/A                                                    |")
    print(f"  +-----------------------------------------------------------------------------+")
    print()

    # 解析与告警
    print("  [解析结果]")
    for g in gpus:
        mem_pct = g["mem_used"] / g["mem_total"] * 100
        status = "🔴 高占用" if mem_pct > 80 else "🟢 正常"
        print(f"    GPU {g['index']} ({g['name']}): "
              f"显存 {g['mem_used']}/{g['mem_total']}MiB ({mem_pct:.1f}%) "
              f"利用率 {g['util']}% 温度 {g['temp']}°C {status}")

    # nvidia-smi 查询语法
    print("\n  [命令] nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv")
    print("  [说明] 用结构化查询获取 GPU 信息（便于脚本解析）")
    print("  [模拟输出]")
    print("    index, name, memory.used [MiB], memory.total [MiB], utilization.gpu [%]")
    for g in gpus:
        print(f"    {g['index']}, {g['name']}, {g['mem_used']}, {g['mem_total']}, {g['util']}")


def query_cuda_version():
    """查询 CUDA 版本（真实命令 + 模拟）。"""
    print("\n  [命令] nvcc --version")
    print("  [说明] 查询 CUDA 编译器版本")
    # 尝试真实执行
    r = ShellCommand("nvcc --version").safe_run(timeout=3)
    if r["success"]:
        print(f"  [真实输出]\n{r['stdout']}")
    else:
        print("  [模拟输出]")
        print("    nvcc: NVIDIA (R) Cuda compiler driver")
        print("    Copyright (c) 2005-2023 NVIDIA Corporation")
        print("    Cuda compilation tools, release 12.2, V12.2.140")
        print("    Build cuda_12.2.r12.2/compiler.33191640_0")


# ============================================================
# 五、conda 环境管理演示
# ============================================================

def demo_conda_management():
    """演示 conda 环境管理命令。"""
    print("  [命令] conda env list")
    print("  [说明] 列出所有 conda 环境")
    # 尝试真实执行
    r = ShellCommand("conda env list").safe_run(timeout=5)
    if r["success"] and r["stdout"]:
        print(f"  [真实输出]\n{r['stdout']}")
    else:
        print("  [模拟输出]")
        print("    # conda environments:")
        print("    #")
        print("    base                  *  /home/user/miniconda3")
        print("    dl                       /home/user/miniconda3/envs/dl")
        print("    llm                      /home/user/miniconda3/envs/llm")

    print("\n  [命令] conda env export > environment.yml")
    print("  [说明] 导出当前环境的所有依赖（含版本号，便于复现）")
    sample_yml = """name: dl
channels:
  - pytorch
  - nvidia
  - conda-forge
dependencies:
  - python=3.10
  - pytorch=2.1.0
  - pytorch-cuda=12.1
  - torchvision=0.16.0
  - numpy=1.26.0
  - pip:
    - transformers==4.36.0
    - datasets==2.16.0
    - wandb==0.16.1
prefix: /home/user/miniconda3/envs/dl"""
    print("  [模拟 environment.yml]")
    for line in sample_yml.split("\n"):
        print(f"    {line}")

    print("\n  [命令] conda activate dl && python -c 'import torch; print(torch.cuda.is_available())'")
    print("  [说明] 激活环境并验证 CUDA 可用性")


# ============================================================
# 六、训练脚本模板生成器
# ============================================================

def generate_train_script(script_name="train_template.sh"):
    """生成一个完整的训练脚本模板（含 nohup + 日志重定向 + PID 管理）。"""
    template = """#!/bin/bash
# ============================================================
# 训练脚本模板（教学示例）
# 功能：用 nohup 后台启动训练，管理 PID 与日志，支持断点恢复
# 用法：./train_template.sh [--resume CKPT_PATH]
# ============================================================
set -euo pipefail   # 严格模式：错误即退出、未定义变量报错、管道失败传递

# --- 配置（可通过环境变量覆盖） ---
LR=${LR:-0.001}
EPOCHS=${EPOCHS:=100}
BATCH_SIZE=${BATCH_SIZE:-64}
DATA_DIR=${DATA_DIR:-/data/cifar10}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs}
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RUN_DIR="${OUTPUT_DIR}/run_${TIMESTAMP}"
LOG_FILE="${RUN_DIR}/train.log"
PID_FILE="${RUN_DIR}/train.pid"
CKPT_FILE="${RUN_DIR}/latest.pth"

# --- 准备目录 ---
mkdir -p "${RUN_DIR}"

# --- 日志函数 ---
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOG_FILE}"
}

# --- 信号处理：Ctrl+C 时保存检查点 ---
cleanup() {
    log "收到中断信号，正在保存检查点..."
    # 实际项目可在此发送 SIGUSR1 给训练进程触发保存
    if [ -f "${PID_FILE}" ]; then
        kill -TERM $(cat "${PID_FILE}") 2>/dev/null || true
        rm -f "${PID_FILE}"
    fi
    log "已退出。"
    exit 0
}
trap cleanup INT TERM

# --- 启动训练 ---
log "配置: LR=${LR} EPOCHS=${EPOCHS} BATCH_SIZE=${BATCH_SIZE}"
log "数据目录: ${DATA_DIR}"
log "输出目录: ${RUN_DIR}"

RESUME_ARG=""
if [ "${1:-}" = "--resume" ] && [ -n "${2:-}" ]; then
    RESUME_ARG="--resume ${2}"
    log "从检查点恢复: ${2}"
fi

# nohup + 后台 + 日志重定向
nohup python train.py \\
    --lr "${LR}" \\
    --epochs "${EPOCHS}" \\
    --batch-size "${BATCH_SIZE}" \\
    --data "${DATA_DIR}" \\
    --output "${CKPT_FILE}" \\
    ${RESUME_ARG} \\
    > "${LOG_FILE}" 2>&1 &

TRAIN_PID=$!
echo "${TRAIN_PID}" > "${PID_FILE}"
log "训练已后台启动, PID=${TRAIN_PID}"
log "查看日志: tail -f ${LOG_FILE}"
log "停止训练: kill -TERM ${TRAIN_PID}"
log "PID 文件: ${PID_FILE}"

# --- 等待训练结束 ---
wait ${TRAIN_PID}
TRAIN_RC=$?
log "训练结束, 退出码=${TRAIN_RC}"
rm -f "${PID_FILE}"

# 根据退出码判断
if [ ${TRAIN_RC} -eq 0 ]; then
    log "✅ 训练成功完成"
else
    log "❌ 训练异常退出 (rc=${TRAIN_RC})"
    exit ${TRAIN_RC}
fi
"""
    # 保存到当前目录（演示用）
    script_path = os.path.join(os.getcwd(), script_name)
    with open(script_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(template)
    print(f"  [生成] 训练脚本模板已保存到：{script_path}")
    print("\n  [脚本内容预览]（前 25 行）：")
    for i, line in enumerate(template.split("\n")[:25], 1):
        print(f"    {i:>3}│ {line}")
    print(f"    ... (共 {len(template.split(chr(10)))} 行)")
    return script_path


# ============================================================
# 七、Shell 脚本解析：变量替换与参数扩展
# ============================================================

def demo_shell_variable_expansion():
    """演示 Shell 变量替换与参数扩展（用 Python 模拟）。"""
    print("  Shell 变量替换与参数扩展示例：\n")

    # 模拟 Shell 环境变量
    env = {
        "USER": "alice",
        "HOME": "/home/alice",
        "PATH": "/usr/local/cuda/bin:/usr/bin:/bin",
        "FILE": "model_v2.pth",
        "EMPTY": "",
        "UNSET": None,  # 未设置
    }

    expansions = [
        ("$USER",                 env["USER"],                          "基本变量替换"),
        ("${USER}",               env["USER"],                          "花括号形式（推荐）"),
        ("${USER:-guest}",        env["USER"] or "guest",              "默认值：变量为空时用 guest"),
        ("${EMPTY:-default}",     env["EMPTY"] or "default",           "默认值：空字符串时用 default"),
        ("${UNSET:-fallback}",    (env["UNSET"] or "fallback"),        "默认值：未设置时用 fallback"),
        ("${FILE%.pth}",          "model_v2",                           "去后缀：删除 .pth 后缀"),
        ("${FILE#model_}",        "v2.pth",                             "去前缀：删除 model_ 前缀"),
        ("${FILE/v1/v2}",         "model_v2.pth",                       "替换：v1 -> v2"),
        ("${#USER}",              str(len(env["USER"])),                "长度：变量值的字符数"),
        ("${PATH//:/\\n}",        env["PATH"].replace(":", "\n"),       "全局替换：冒号换换行"),
    ]

    print(f"    {'表达式':<22} {'结果':<24} 说明")
    print(f"    {'-'*22} {'-'*24} {'-'*30}")
    for expr, result, desc in expansions:
        # 截断长结果
        result_str = str(result).replace("\n", "\\n")
        if len(result_str) > 22:
            result_str = result_str[:19] + "..."
        print(f"    {expr:<22} {result_str:<24} {desc}")

    # 命令替换
    print(f"\n    命令替换 $(command) 或 `command`：")
    print(f"      TIMESTAMP=$(date +%Y%m%d) -> {datetime.now().strftime('%Y%m%d')}")
    print(f"      FILES=$(ls *.py | wc -l)  -> 12 (假设有 12 个 .py 文件)")
    print(f"      GPU_COUNT=$(nvidia-smi -L | wc -l) -> 2")


# ============================================================
# 八、进程管理演示（multiprocessing）
# ============================================================

def _worker_task(name, duration, queue):
    """子进程任务：模拟训练，把进度写入队列（避免 stdout 交错）。"""
    for i in range(duration):
        # 模拟一个 epoch，把进度写入队列供主进程收集
        queue.put({
            "worker": name,
            "epoch": i + 1,
            "total": duration,
            "pid": os.getpid(),
        })
        time.sleep(0.05)  # 演示用，实际训练每个 epoch 可能数分钟


def demo_process_management():
    """用 multiprocessing 演示进程管理（模拟 ps/kill）。"""
    print("  演示进程管理（用 multiprocessing 模拟训练任务）：\n")

    # 用 Queue 收集子进程输出，避免 stdout 交错
    queue = multiprocessing.Queue()

    # 启动 2 个子进程
    procs = []
    for i in range(2):
        p = multiprocessing.Process(
            target=_worker_task,
            args=(f"train_{i+1}", 3, queue),
            name=f"TrainWorker-{i+1}",
        )
        p.start()
        procs.append(p)
        print(f"    [父进程] 启动子进程 {p.name}, pid={p.pid}")

    # 等待并查看状态
    print(f"\n    [父进程 pid={os.getpid()}] 当前子进程状态：")
    for p in procs:
        print(f"      {p.name}: pid={p.pid}, alive={p.is_alive()}, "
              f"state={'运行中' if p.is_alive() else '已结束'}")

    # 模拟 ps aux | grep
    print(f"\n    [模拟] $ ps aux | grep train")
    print(f"    PID    NAME              STATUS    CPU  MEM")
    for p in procs:
        if p.is_alive():
            print(f"    {p.pid:<6} {p.name:<18} {'R':<10} 12%  1.2G")

    # 等待所有子进程结束
    for p in procs:
        p.join()

    # 收集并打印子进程进度（按时间顺序）
    print(f"\n    [子进程进度]（从队列收集）：")
    collected = []
    while not queue.empty():
        collected.append(queue.get())
    # 按收集顺序打印
    for item in collected:
        print(f"    [子进程 {item['worker']}] epoch {item['epoch']}/{item['total']} "
              f"(pid={item['pid']})")

    print(f"\n    [父进程] 所有子进程已结束")

    # 模拟 kill 信号
    print(f"\n    [模拟] 信号机制：")
    print(f"      kill -2  <pid>  # SIGINT  (Ctrl+C, 训练可捕获保存检查点)")
    print(f"      kill -15 <pid>  # SIGTERM (优雅终止)")
    print(f"      kill -9  <pid>  # SIGKILL (强制终止, 不可捕获)")
    print(f"      kill -USR1 <pid> # SIGUSR1 (PyTorch 自定义: 触发保存检查点)")


# ============================================================
# 九、tmux / nohup / screen 使用说明
# ============================================================

def demo_session_management():
    """演示 tmux/nohup/screen 会话管理命令。"""
    print("  tmux 会话管理（推荐）：")
    print("    tmux new -s train           # 新建名为 train 的会话")
    print("    # Ctrl+B 然后按 D           # 脱离会话（训练继续）")
    print("    tmux ls                     # 列出所有会话")
    print("    tmux attach -t train        # 重新接入会话")
    print("    tmux kill-session -t train  # 销毁会话")

    print("\n  nohup 后台运行（最简）：")
    print("    nohup python train.py > train.log 2>&1 &")
    print("    echo $! > train.pid         # 记录 PID")
    print("    tail -f train.log           # 跟踪日志")
    print("    kill -9 $(cat train.pid)    # 终止训练")

    print("\n  screen 会话管理（老牌）：")
    print("    screen -S train             # 新建会话")
    print("    # Ctrl+A 然后按 D           # 脱离")
    print("    screen -ls                  # 列出会话")
    print("    screen -r train             # 恢复会话")


# ============================================================
# 十、数据传输与压缩
# ============================================================

def demo_data_transfer():
    """演示 rsync/tar/split 命令。"""
    print("  rsync 增量同步（推荐，支持断点续传）：")
    print("    rsync -avzP --partial src/ user@host:/data/dst/")
    print("    # -a 归档模式(保留权限/软链接), -v 详细, -z 压缩, -P 显示进度+断点")

    print("\n  tar 压缩与解压：")
    print("    tar -czvf dataset.tar.gz dataset/    # gzip 压缩")
    print("    tar -xzvf dataset.tar.gz             # 解压")
    print("    tar -cjvf dataset.tar.bz2 dataset/   # bzip2（更小更慢）")
    print("    tar -tf dataset.tar.gz               # 查看内容不解压")

    print("\n  split 大文件分割与合并：")
    print("    split -b 10G -d large_model.bin model_part_")
    print("    cat model_part_* > large_model.bin   # 合并")

    print("\n  scp 远程复制：")
    print("    scp model.pth user@host:/data/       # 上传")
    print("    scp user@host:/data/log.txt .        # 下载")
    print("    scp -r folder/ user@host:/data/      # 递归复制目录")


# ============================================================
# 主流程
# ============================================================

def main():
    print("=" * 60)
    print("Linux 基础知识教学：算法工程师必备命令演示")
    print("=" * 60)

    # --- 模块 1：环境检测 ---
    print("\n===== 1. 环境检测 =====")
    print(f"  Python 版本：{sys.version.split()[0]}")
    print(f"  操作系统：{platform.system()} {platform.release()}")
    print(f"  平台标识：{sys.platform}")
    print(f"  CPU 核心数：{os.cpu_count()}")
    is_windows = sys.platform == "win32"
    if is_windows:
        print("  ⚠️  当前为 Windows 环境，Linux 专属命令将用模拟模式演示")
        print("     Linux 专属命令包括：ls -l, grep, ps, nvidia-smi, chmod 等")
    else:
        print("  ✅ 当前为 Linux/Unix 环境，可执行真实命令")

    # --- 模块 2：ShellCommand helper ---
    print("\n===== 2. ShellCommand helper 类 =====")
    print("  封装 subprocess.run，统一返回 (stdout, stderr, returncode)：")
    cmd = ShellCommand('echo "ShellCommand 测试成功"')
    stdout, stderr, rc = cmd.run()
    print(f"    命令：{cmd.command}")
    print(f"    返回：stdout={stdout.strip()!r}, rc={rc}")

    # --- 模块 3：跨平台命令实测 ---
    print("\n===== 3. 跨平台命令实测 =====")
    demo_cross_platform_commands()

    # --- 模块 4：Linux 专属命令模拟 ---
    print("\n===== 4. Linux 专属命令模拟 =====")
    demo_linux_commands_simulated()

    # --- 模块 5：GPU 监控模拟 ---
    print("\n===== 5. GPU 监控模拟（nvidia-smi） =====")
    simulate_nvidia_smi()
    query_cuda_version()

    # --- 模块 6：conda 环境管理 ---
    print("\n===== 6. conda 环境管理 =====")
    demo_conda_management()

    # --- 模块 7：训练脚本模板生成器 ---
    print("\n===== 7. 训练脚本模板生成器 =====")
    script_path = generate_train_script()

    # --- 模块 8：Shell 变量替换与参数扩展 ---
    print("\n===== 8. Shell 变量替换与参数扩展 =====")
    demo_shell_variable_expansion()

    # --- 模块 9：进程管理演示 ---
    print("\n===== 9. 进程管理演示（multiprocessing） =====")
    demo_process_management()

    # --- 模块 10：会话管理（tmux/nohup） ---
    print("\n===== 10. 会话管理（tmux/nohup/screen） =====")
    demo_session_management()

    # --- 模块 11：数据传输与压缩 ---
    print("\n===== 11. 数据传输与压缩 =====")
    demo_data_transfer()

    # --- 模块 12：常见陷阱提示 ---
    print("\n===== 12. 常见陷阱提示 =====")
    print("  ⚠️  rm -rf $VAR/ 当 $VAR 为空时变成 rm -rf /  → 用 ${VAR:?}/")
    print("  ⚠️  僵尸进程：子进程退出但父进程未 wait → 找父进程 kill 或用 trap")
    print("  ⚠️  GPU 显存泄漏：进程崩溃未释放 → nvidia-smi --query-compute-apps=pid")
    print("  ⚠️  磁盘满导致训练崩溃 → 定期 df -h + du -sh 检查")
    print("  ⚠️  PATH 污染：which python 指向错误环境 → conda activate 后用 python -m pip")

    # 清理生成的脚本文件
    if os.path.exists(script_path):
        try:
            os.remove(script_path)
            print(f"\n  [清理] 已删除演示生成的临时脚本：{script_path}")
        except Exception:
            pass

    print("\n" + "=" * 60)
    print("教学示例运行完成 ✅")
    print("=" * 60)


if __name__ == "__main__":
    # Windows 下 multiprocessing 需要 freeze_support
    multiprocessing.freeze_support()
    main()
