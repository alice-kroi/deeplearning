import subprocess
import sys
import shlex
from typing import Tuple


class ShellCommand:
    """封装 subprocess.run，跨平台执行命令。"""

    def __init__(self, command: str, shell: bool = True):
        self.command = command
        self.shell = shell

    def run(self, timeout: int = 10) -> Tuple[str, str, int]:
        try:
            result = subprocess.run(
                self.command,
                shell=self.shell,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return result.stdout.strip(), result.stderr.strip(), result.returncode
        except subprocess.TimeoutExpired:
            return "", "命令超时", -1
        except Exception as e:
            return "", str(e), -1

    def __repr__(self) -> str:
        return f"ShellCommand({self.command!r})"


def run_command(command: str, timeout: int = 10) -> Tuple[str, str, int]:
    """快速执行命令的便捷方法。"""
    cmd = ShellCommand(command)
    return cmd.run(timeout)


def is_windows() -> bool:
    return sys.platform == "win32"


def is_linux() -> bool:
    return sys.platform.startswith("linux")


def demo_file_operations():
    print("=" * 60)
    print("文件与目录操作演示")
    print("=" * 60)

    commands = [
        ("ls -la" if not is_windows() else "dir", "列出当前目录"),
        ("pwd" if not is_windows() else "cd", "显示当前路径"),
        ("mkdir -p /tmp/demo_test" if not is_windows() else "mkdir tmp\\demo_test", "创建目录"),
        ("echo 'hello world' > /tmp/demo_test/test.txt" if not is_windows() else "echo hello world > tmp\\demo_test\\test.txt", "写入文件"),
        ("cat /tmp/demo_test/test.txt" if not is_windows() else "type tmp\\demo_test\\test.txt", "读取文件"),
        ("rm -rf /tmp/demo_test" if not is_windows() else "rmdir /s /q tmp\\demo_test", "清理目录"),
    ]

    for cmd, desc in commands:
        print(f"\n[{desc}]")
        print(f"  命令: {cmd}")
        stdout, stderr, rc = run_command(cmd)
        if stdout:
            print(f"  输出: {stdout}")
        if stderr:
            print(f"  错误: {stderr}")
        print(f"  返回码: {rc}")


def demo_text_processing():
    print("\n" + "=" * 60)
    print("文本处理三剑客演示")
    print("=" * 60)

    sample_content = """[epoch=1] loss=0.523 acc=0.712
[epoch=2] loss=0.341 acc=0.823
[epoch=3] loss=0.198 acc=0.891
[epoch=4] loss=0.134 acc=0.923
[epoch=5] loss=0.089 acc=0.945"""

    print("\n--- 模拟训练日志 ---")
    print(sample_content)

    lines = sample_content.strip().split("\n")

    print("\n[grep 模拟] 搜索 'loss'")
    for line in lines:
        if "loss" in line:
            print(f"  {line}")

    print("\n[awk 模拟] 提取 loss 值并求平均")
    losses = []
    for line in lines:
        for part in line.split():
            if part.startswith("loss="):
                losses.append(float(part.split("=")[1]))
    avg_loss = sum(losses) / len(losses) if losses else 0
    print(f"  loss 值: {losses}")
    print(f"  平均 loss: {avg_loss:.4f}")

    print("\n[sed 模拟] 替换 'epoch' 为 'step'")
    for line in lines:
        print(f"  {line.replace('epoch', 'step')}")

    print("\n[sort 模拟] 按 acc 排序")
    sorted_lines = sorted(lines, key=lambda l: float(l.split("acc=")[1]), reverse=True)
    for line in sorted_lines:
        print(f"  {line}")


def demo_process_management():
    print("\n" + "=" * 60)
    print("进程与资源管理演示")
    print("=" * 60)

    print("\n[ps 模拟] 列出当前进程")
    if is_windows():
        stdout, _, rc = run_command("tasklist /FI \"STATUS eq RUNNING\" /FO CSV /NH")
        if stdout:
            lines = stdout.split("\n")[:5]
            for line in lines:
                print(f"  {line}")
    else:
        stdout, _, rc = run_command("ps aux | head -5")
        if stdout:
            for line in stdout.split("\n"):
                print(f"  {line}")

    print("\n[进程信息] Python 进程")
    import os
    print(f"  PID: {os.getpid()}")
    print(f"  PPID: {os.getppid()}")
    print(f"  平台: {sys.platform}")