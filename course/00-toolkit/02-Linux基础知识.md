---
title: "Linux 基础知识"
module: "toolkit"
stage: "toolkit"
difficulty: "入门-进阶"
duration: "4小时"
prerequisites: ["命令行基本概念", "操作系统基础", "Python 基础"]
learning_objectives:
  - "掌握 Linux 文件系统结构、Shell 命令行哲学与文本处理三剑客"
  - "理解进程模型、文件描述符、信号机制，能管理训练任务与后台进程"
  - "熟练使用 GPU 监控、conda 环境管理、tmux/nohup 等算法工程师必备工具"
status: "未开始"
created_at: "2026-08-08"
---

# Linux 基础知识

> 难度：入门-进阶 | 时长：4小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 在 Linux 命令行下完成文件操作、文本处理、管道组合，写出可复用的 Shell 脚本
2. 管理进程、内存、GPU 资源，使用 tmux/nohup 长跑训练任务并安全地后台化
3. 使用 conda/pip 管理环境，用 rsync/tar 高效传输训练数据，规避 rm -rf、僵尸进程等典型陷阱

## 前置知识

- 操作系统基本概念（进程、文件、权限）
- 命令行界面（CLI）的使用经验
- Python 基础（用于本课的演示脚本）

---

## 一、概念讲解

Linux 是算法工程师的主力工作环境。深度学习训练几乎都跑在 Linux 服务器上（CUDA、NCCL、Docker 生态均以 Linux 为一等公民）。掌握 Linux 不是"会用 ls"，而是建立"命令行哲学"：**每个程序做好一件事，通过管道组合完成复杂任务**。

### 1.1 文件系统结构

Linux 采用单根树形结构（`/` 为根），关键目录：

| 目录 | 用途 | 算法工程师场景 |
|------|------|---------------|
| `/home/<user>` | 用户主目录 | 代码、conda 环境、notebook |
| `/etc` | 系统配置文件 | CUDA、ssh、docker 配置 |
| `/var` | 可变数据（日志、缓存） | `/var/log` 训练日志 |
| `/proc` | 内核与进程信息（虚拟文件系统） | `/proc/<pid>/status`、`/proc/driver/nvidia/gpus` |
| `/dev` | 设备文件 | `/dev/nvidia0` GPU 设备 |
| `/tmp` | 临时文件（重启清空） | 中间缓存 |
| `/opt` | 第三方软件 | CUDA toolkit、conda 安装位置 |
| `/usr/local` | 本地编译安装软件 | 自定义 cuDNN、NCCL |

软链接 vs 硬链接：
- **软链接（symbolic link）**：`ln -s target name`，类似 Windows 快捷方式，指向路径，删除目标后链接失效，可跨文件系统
- **硬链接（hard link）**：`ln target name`，共享 inode，删除原文件后仍可访问，不能跨文件系统、不能链接目录

### 1.2 文件与目录操作

```bash
ls -lah          # 长格式+隐藏文件+人类可读大小
cd /path/to/dir  # 切换目录
pwd              # 显示当前目录
cp -r src dst    # 递归复制
mv old new       # 移动/重命名
rm -rf dir/      # 递归强制删除（⚠️ 危险！）
mkdir -p a/b/c   # 递归创建
touch file.txt   # 创建空文件/更新时间戳
find . -name "*.py" -mtime -7   # 找 7 天内修改的 .py 文件
locate pattern   # 从索引数据库快速查找（updatedb 更新）
```

通配符：
- `*` 匹配任意长度任意字符
- `?` 匹配单个字符
- `[abc]` 匹配 a/b/c 中任一
- `[0-9]` 匹配数字

### 1.3 文本处理三剑客：grep / sed / awk

这是 Linux 命令行哲学的精华。三个工具各司其职，通过管道组合：

**grep —— 搜索过滤**
```bash
grep "error" train.log            # 在文件中搜索 error
grep -i "error" train.log         # 忽略大小写
grep -n "loss" train.log          # 显示行号
grep -c "epoch" train.log         # 统计匹配行数
grep -E "loss|acc" train.log      # 扩展正则：匹配 loss 或 acc
grep -v "DEBUG" app.log           # 反向：排除 DEBUG 行
ps aux | grep python              # 管道：找 python 进程
```

**sed —— 流编辑（替换/删除/插入）**
```bash
sed 's/old/new/' file.txt             # 替换每行第一个 old
sed 's/old/new/g' file.txt            # 全局替换
sed -i 's/epoch/step/g' config.yaml   # 原地修改文件
sed '/^#/d' file.txt                  # 删除以 # 开头的行
sed -n '10,20p' file.txt              # 打印 10-20 行
```

**awk —— 列处理与统计**
```bash
awk '{print $1, $3}' file.txt          # 打印第 1、3 列
awk -F',' '{print $2}' data.csv        # 指定逗号分隔
awk 'NR>1 {sum+=$2} END {print sum}'   # 跳过表头，对第 2 列求和
awk '$3 > 0.9 {print $0}' metrics.txt  # 条件过滤
```

**管道与重定向**
```bash
command > out.txt       # 标准输出重定向（覆盖）
command >> out.txt      # 追加
command 2> err.txt      # 标准错误重定向
command > all.txt 2>&1  # 合并 stdout 与 stderr
command < input.txt     # 标准输入重定向
cmd1 | cmd2 | cmd3      # 管道：cmd1 的 stdout 作为 cmd2 的 stdin
find . -name "*.py" | xargs wc -l      # xargs 把 stdin 转为命令参数
```

**辅助工具**
```bash
cut -d',' -f1,2 data.csv     # 按分隔符切列
sort -n -k2 file.txt         # 按第 2 列数值排序
sort file.txt | uniq -c      # 去重并计数
wc -l file.txt               # 统计行数
head -n 20 file.txt          # 前 20 行
tail -f train.log            # 实时跟踪日志末尾
```

经典组合（统计训练日志中每个 epoch 的平均 loss）：
```bash
grep "loss" train.log | awk '{sum+=$4; n++} END {print sum/n}'
```

### 1.4 进程与资源管理

```bash
ps aux | grep python      # 查看所有进程
ps -ef | grep train.py
top                       # 交互式进程监控
htop                      # 更友好的 top（需安装）
kill -9 <pid>             # 强制杀进程（SIGKILL）
kill -15 <pid>            # 优雅终止（SIGTERM，默认）
kill -2 <pid>             # 中断（SIGINT，等同 Ctrl+C）
nice -n 10 python train.py    # 以优先级 10 启动（值越大优先级越低）
renice -n 5 -p <pid>          # 调整运行中进程优先级
command &                 # 后台运行
jobs                      # 列出当前 shell 的后台任务
fg %1                     # 把 1 号任务调到前台
bg %1                     # 让暂停的任务在后台继续
nohup python train.py &   # 忽略 SIGHUP，退出 shell 也不死
```

**systemd 服务**：管理长跑后台服务
```bash
systemctl status nginx
systemctl start/stop/restart nginx
systemctl enable nginx    # 开机自启
journalctl -u nginx -f    # 查看服务日志
```

### 1.5 网络与 IO

```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"features":[0.1,0.2,0.3,0.4]}'
wget https://example.com/model.pth
ssh user@gpu-server           # 远程登录
scp model.pth user@host:/data/  # 远程复制
rsync -avz --progress src/ user@host:dst/   # 增量同步（强烈推荐）
netstat -tlnp                 # 查看监听端口
ss -tlnp                      # 更快的 netstat 替代
lsof -i:8000                  # 看 8000 端口被谁占用
du -sh /data/*                # 查看各子目录大小
df -h                         # 查看磁盘使用
```

**防火墙**
```bash
ufw status                    # Ubuntu 简化防火墙
ufw allow 22/tcp              # 放行 SSH
ufw enable
# iptables 是底层工具，更强大但更复杂
```

### 1.6 算法工程师专题

#### 1.6.1 GPU 监控

```bash
nvidia-smi                     # 一次性查看所有 GPU 状态
nvidia-smi -l 5                # 每 5 秒刷新一次
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,used_memory --format=csv  # 查看占用 GPU 的进程
nvidia-smi dmon                # 设备监控（更细粒度）
nvcc --version                 # CUDA 编译器版本
cat /usr/local/cuda/version.json  # CUDA toolkit 版本
cat /usr/include/cudnn_version.h | grep CUDNN_MAJOR -A 2  # cuDNN 版本
```

`nvidia-smi` 输出关键列：
- `Memory-Usage`：显存占用 `used / total`
- `Volatile-Util`：GPU 计算利用率（%）
- `Processes`：占用 GPU 的进程列表（用于排查"显存去哪了"）

#### 1.6.2 环境管理

```bash
# conda
conda create -n dl python=3.10
conda activate dl
conda install pytorch pytorch-cuda=12.1 -c pytorch -c nvidia
conda env export > environment.yml      # 导出环境
conda env create -f environment.yml     # 复现环境
conda env list                          # 列出所有环境

# pip
pip install -r requirements.txt
pip freeze > requirements.txt
pip install package==1.2.3              # 锁定版本

# venv（轻量级，无需 conda）
python -m venv .venv
source .venv/bin/activate               # Linux/macOS
.venv\Scripts\activate                  # Windows
```

**requirements.txt 最佳实践**：用 `pip freeze` 全量导出，或手写顶层依赖并配合 `pip-compile` 生成锁定版本。

#### 1.6.3 训练任务管理：tmux 与 nohup

SSH 断开就会杀掉前台进程，必须用 tmux 或 nohup 保护长跑训练：

**tmux（推荐，可恢复会话）**
```bash
tmux new -s train              # 新建名为 train 的会话
# 在会话内启动训练
python train.py
# 按 Ctrl+B 然后按 D 脱离会话（训练继续）
tmux ls                        # 列出所有会话
tmux attach -t train           # 重新接入会话
tmux kill-session -t train     # 销毁会话
```

**nohup（最简，但无交互）**
```bash
nohup python train.py > train.log 2>&1 &
echo $! > train.pid              # 记录 PID 方便后续 kill
tail -f train.log                # 跟踪日志
kill -9 $(cat train.pid)         # 终止训练
```

**screen（tmux 的老前辈）**
```bash
screen -S train
# Ctrl+A 然后按 D 脱离
screen -r train
```

#### 1.6.4 数据传输与压缩

```bash
# rsync 增量同步（断点续传、只传变化部分）
rsync -avzP --partial src/ user@host:/data/dst/

# tar 压缩（保留权限、软链接）
tar -czvf dataset.tar.gz dataset/      # gzip 压缩
tar -xzvf dataset.tar.gz               # 解压
tar -cjvf dataset.tar.bz2 dataset/     # bzip2（更小但更慢）

# split 大文件分割（适合 FAT32 等限制单文件大小的场景）
split -b 10G -d large_model.bin model_part_
cat model_part_* > large_model.bin     # 合并
```

#### 1.6.5 Shell 脚本

```bash
#!/bin/bash
# train.sh —— 训练脚本模板
set -e                          # 任何命令失败立即退出
set -u                          # 引用未定义变量报错

# 变量
LR=${LR:-0.001}                 # 默认值
EPOCHS=${EPOCHS:-100}
DATA_DIR=${DATA_DIR:-/data/cifar10}
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs/run_${TIMESTAMP}"
mkdir -p "$LOG_DIR"

# 条件
if [ ! -d "$DATA_DIR" ]; then
    echo "数据目录不存在: $DATA_DIR" >&2
    exit 1
fi

# 循环
for seed in 1 2 3; do
    echo "=== seed=$seed ==="
    python train.py --lr "$LR" --epochs "$EPOCHS" --seed "$seed" \
        --data "$DATA_DIR" 2>&1 | tee "$LOG_DIR/seed_${seed}.log"
done

# 函数
kill_by_port() {
    local port=$1
    lsof -ti:$port | xargs kill -9
}
```

执行：
```bash
chmod +x train.sh
./train.sh
LR=0.0005 EPOCHS=50 ./train.sh   # 通过环境变量覆盖默认值
```

---

## 二、核心机制

### 2.1 Linux 进程模型

每个进程由 `task_struct` 描述（内核数据结构），包含：
- **PID**：进程 ID（`$$` 是当前 shell 的 PID）
- **PPID**：父进程 PID
- **状态**：R（运行）/ S（睡眠）/ D（不可中断睡眠）/ Z（僵尸）/ T（停止）
- **优先级（nice）**：-20 到 19，值越小优先级越高
- **文件描述符表**：进程打开的文件
- **内存映射**：代码段、数据段、堆、栈

进程创建采用 `fork()` + `exec()` 模型：
1. `fork()` 复制当前进程，子进程获得父进程内存与文件描述符的副本
2. `exec()` 加载新程序替换子进程的内存映像
3. Shell 执行命令时：fork 出子 shell → exec 命令

**僵尸进程**：子进程退出但父进程未调用 `wait()` 回收，子进程的 `task_struct` 残留，占用 PID。修复：父进程调用 `wait`/`waitpid`，或杀掉父进程让 init 接管。

### 2.2 文件描述符

每个进程维护一个文件描述符表（小整数）：
- `0` = stdin（标准输入）
- `1` = stdout（标准输出）
- `2` = stderr（标准错误）
- `3+` = 打开的文件、套接字、管道

重定向本质：在 fork 后、exec 前，把描述符表的某项指向文件而非终端。
- `> file` 等同 `1> file`：把 stdout 重定向到 file
- `2>&1`：把 stderr 复制到 stdout 当前指向的位置
- `|`：创建管道，左进程 stdout 接到右进程 stdin

```
进程 A: [stdin=0(终端), stdout=1(管道写端), stderr=2(终端)]
                                    │
                          管道内核缓冲区
                                    │
进程 B: [stdin=0(管道读端), stdout=1(终端), stderr=2(终端)]
```

### 2.3 信号机制

信号是异步事件通知，常用信号：

| 信号 | 编号 | 含义 | 默认行为 |
|------|------|------|---------|
| SIGINT | 2 | Ctrl+C | 终止 |
| SIGTERM | 15 | 优雅终止请求 | 终止 |
| SIGKILL | 9 | 强制终止 | 终止（**不可捕获/忽略**） |
| SIGHUP | 1 | 终端断开 | 终止（nohup 忽略它） |
| SIGSTOP | 19 | 暂停 | 暂停（不可捕获） |
| SIGCONT | 18 | 继续 | 恢复运行 |
| SIGUSR1/2 | 10/12 | 用户自定义 | 终止 |

PyTorch 训练常注册 SIGUSR1 触发检查点保存：`kill -USR1 <pid>` 让训练保存最新模型。

### 2.4 Shell 解析流程

Bash 读入一行命令后的处理：
1. **词法分析**：按空格/引号切分 token
2. **别名展开**：替换 `ll` 等别名
3. **变量替换**：`$VAR` / `${VAR}` 替换为值
4. **命令替换**：`$(cmd)` / 反引号替换为命令输出
5. **通配符展开**：`*.py` 展开为匹配的文件列表
6. **重定向处理**：解析 `>` `<` `|` 设置文件描述符
7. **执行**：内置命令直接执行；外部命令 fork+exec

理解这一流程能解释很多"为什么"：为什么变量赋值等号两边不能有空格（会被切成 3 个 token）、为什么通配符在引号内不展开、为什么 `*` 在没有匹配文件时会原样传递。

---

## 三、代码实现

完整可运行代码见 [`02-Linux基础知识.py`](./02-Linux基础知识.py)。脚本用 Python 的 `subprocess` 跨平台演示关键命令，并对 Linux 专属命令（`ls -l`、`grep`、`nvidia-smi`）采用"命令说明 + 模拟输出"模式，确保 Windows 下也能运行。

核心片段：

**ShellCommand helper 类：**
```python
class ShellCommand:
    """封装 subprocess.run，统一返回 (stdout, stderr, returncode)。"""
    def __init__(self, command, shell=True):
        self.command = command
        self.shell = shell

    def run(self, timeout=10):
        result = subprocess.run(self.command, shell=self.shell,
                                capture_output=True, text=True, timeout=timeout)
        return result.stdout, result.stderr, result.returncode
```

**GPU 监控模拟：**
```python
def simulate_nvidia_smi():
    """模拟 nvidia-smi 输出（无 GPU 时演示）。"""
    gpus = [
        {"index": 0, "name": "NVIDIA A100-SXM4-80GB",
         "mem_used": 31234, "mem_total": 81920, "util": 87},
        ...
    ]
    # 打印格式化表格，与真实 nvidia-smi 输出一致
```

**训练脚本模板生成器：**
```python
def generate_train_script(script_name="train.sh"):
    """生成一个完整的训练脚本模板（含 nohup + 日志重定向 + PID 管理）。"""
    template = '''#!/bin/bash
set -euo pipefail
...
nohup python train.py ... > $LOG_FILE 2>&1 &
echo $! > $PID_FILE
'''
```

**代码讲解**：
- `subprocess.run(capture_output=True, text=True)` 统一捕获 stdout/stderr 为字符串
- 跨平台命令用 `sys.platform` 判断，Linux 专属命令降级为模拟输出
- 生成的 bash 脚本含 `set -euo pipefail`（严格模式），避免静默错误

---

## 四、可视化说明

### Linux 进程树与资源关系

```
                    ┌──────────────┐
                    │  systemd(PID1) │   系统初始化进程
                    └──────┬───────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
  ┌─────┴─────┐     ┌──────┴──────┐    ┌──────┴──────┐
  │ sshd       │     │  conda      │    │  python     │
  │ (PID 1234) │     │  (PID 2000) │    │  train.py   │
  └─────┬─────┘     └─────────────┘    │  (PID 3000) │
        │                               └──────┬──────┘
  ┌─────┴─────┐                              │
  │ bash       │                  ┌───────────┴──────────┐
  │ (PID 1500) │                  │ 文件描述符表         │
  └───────────┘                  │ 0: stdin (终端)      │
                                 │ 1: stdout (train.log)│
                                 │ 2: stderr (train.log)│
                                 │ 3: /dev/nvidia0      │
                                 └──────────────────────┘
```

### 训练任务生命周期

```
SSH 登录 → tmux new -s train
              │
              ▼
        python train.py ──写──> train.log
              │                   │
              │ Ctrl+B D 脱离     │ tail -f 跟踪
              ▼                   │
        SSH 断开                  │
        tmux 会话保留 ────────────┘
              │
              │ SSH 重连
              ▼
        tmux attach -t train ──> 查看训练进度
```

---

## 五、常见问题与陷阱

1. **`rm -rf` 误删**：`rm -rf /` 或 `rm -rf $VAR/` 当 `$VAR` 为空时变成 `rm -rf /`。
   - **解决**：永远先 `ls` 确认；用 `rm -i` 交互确认；变量加保护 `rm -rf "${VAR:?未设置}/tmp"`（VAR 为空时报错）；重要机器设置 `alias rm='rm -i'`。

2. **权限混乱（chmod/chown）**：训练脚本无执行权限、数据目录无读权限、conda 环境被 root 拥有导致普通用户无法写入。
   - **解决**：`chmod +x script.sh` 加执行权限；`chmod -R 755 dir/` 批量改权限；`chown -R user:group dir/` 改属主；conda 环境永远用普通用户创建，不要 `sudo conda create`。

3. **软链接陷阱**：`cp -r` 复制软链接时默认复制链接本身而非目标；`tar` 默认保留软链接；删除软链接指向的目录用 `rm link/`（带斜杠）会删目录内容。
   - **解决**：复制软链接内容用 `cp -L`；删除软链接本身用 `rm link`（不带斜杠）；`ls -la` 查看链接指向。

4. **PATH 环境变量污染**：`which python` 指向 conda base 环境而非当前激活环境；`pip install` 装到错误环境；自编译 CUDA 不在 PATH 中导致 `nvcc` 找不到。
   - **解决**：`echo $PATH` 检查；`which -a python` 看所有候选；conda activate 后用 `python -m pip install` 确保装到当前环境；`export PATH=/usr/local/cuda/bin:$PATH` 加 CUDA。

5. **磁盘满导致训练崩溃**：`/tmp` 满了 torch 无法缓存；`/data` 满了 checkpoint 写不下；inode 用尽（小文件太多）。
   - **解决**：`df -h` 看磁盘；`df -i` 看 inode；`du -sh /* | sort -h` 找大目录；定期清理 checkpoint `find ckpt/ -mtime +7 -delete`。

6. **僵尸进程堆积**：训练脚本 fork 子进程但未 `wait`，子进程退出后变僵尸，长期累积耗尽 PID。
   - **解决**：`ps aux | awk '$8=="Z"'` 找僵尸；`ps -o ppid= -p <zombie_pid>` 找父进程；杀掉父进程让 init 回收；脚本里用 `wait` 或 `trap` 清理。

7. **GPU 显存"消失"**：进程崩溃但未释放显存，`nvidia-smi` 显示占用但 `ps` 找不到进程。
   - **解决**：`nvidia-smi --query-compute-apps=pid --format=csv` 找占用 PID；`fuser -v /dev/nvidia*` 找占用设备文件的进程；`kill -9` 强制清理；最坏 `nvidia-smi --gpu-reset -i 0`（需无进程占用）。

8. **nohup 与 SIGHUP 误解**：nohup 只忽略 SIGHUP，不防止 SSH 断开时终端关闭导致的 stdin/stdout 失效。
   - **解决**：nohup 必须配合 `> log 2>&1` 重定向输出；推荐用 `tmux`/`screen`，更健壮且可恢复会话。

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **🟢 文本处理练习**（入门）：给定一个训练日志 `train.log`（每行格式 `[epoch=5] loss=0.234 acc=0.912`），用一行管道命令：① 统计总行数；② 提取所有 loss 值并求平均；③ 找出 acc 最高的 epoch。
2. **🟡 GPU 监控脚本**（进阶）：写一个 bash 脚本 `gpu_watch.sh`，每 10 秒记录一次 `nvidia-smi` 的显存与利用率到 CSV 文件，并支持 `--alert` 参数在显存占用 >90% 时发邮件/写告警文件。
3. **🔴 训练任务管理**（高级）：用 tmux + nohup 启动一个多 seed 训练（seed=1,2,3），每个 seed 独立日志文件，脚本能在某 seed 失败时自动重试一次，全部完成后汇总结果到一个 CSV。要求 SSH 断开后训练继续。
4. **⚫ 环境复现**（专家）：在一台机器上用 conda 创建 `dl` 环境并安装 PyTorch+CUDA，导出 `environment.yml`；在另一台机器（不同 CUDA 版本）上复现，处理 CUDA 版本不匹配问题；写一份 `README.md` 记录复现步骤与坑点。

---

## 七、小结

本节核心要点：
- Linux 文件系统单根树，关键目录 `/home` `/etc` `/var` `/proc` `/dev` 各司其职
- 文本处理三剑客 `grep`/`sed`/`awk` + 管道是命令行哲学的精华
- 进程管理核心：`ps`/`top`/`kill` + 信号机制 + 前台后台切换
- 算法工程师四件套：`nvidia-smi` 监控 GPU + `conda` 管环境 + `tmux`/`nohup` 跑训练 + `rsync` 传数据
- 谨记三大陷阱：`rm -rf` 路径变量为空、僵尸进程堆积、GPU 显存泄漏

---

## 八、扩展阅读

- 📖 **书籍**：《鸟哥的 Linux 私房菜》——中文 Linux 入门经典
- 📖 **书籍**：《Linux 命令行与 Shell 脚本编程大全》——命令与脚本参考
- 🔗 **在线教程**：[Linux 命令大全](https://www.runoob.com/linux/linux-command-manual.html) - 菜鸟教程
- 🔗 **The Linux Documentation Project**：[tldp.org](https://tldp.org/) - 高级 Bash 脚本指南
- 🔗 **NVIDIA 文档**：[nvidia-smi 命令手册](https://developer.nvidia.com/nvidia-system-management-interface) - GPU 监控
- 🔗 **tmux 文档**：[github.com/tmux/tmux](https://github.com/tmux/tmux/wiki) - 终端复用器
- ➡️ **下一节**：[03-MCP开发](./03-MCP开发.md)
