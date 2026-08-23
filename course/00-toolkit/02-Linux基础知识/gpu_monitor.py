import subprocess
import sys
import json
from typing import List, Dict, Optional


def get_nvidia_smi_output() -> Optional[str]:
    """尝试获取真实 nvidia-smi 输出。"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


def get_gpu_info() -> List[Dict]:
    """获取 GPU 信息，优先使用 nvidia-smi，否则返回模拟数据。"""
    real_output = get_nvidia_smi_output()
    if real_output:
        return parse_nvidia_smi(real_output)
    else:
        return get_simulated_gpus()


def parse_nvidia_smi(output: str) -> List[Dict]:
    """解析 nvidia-smi CSV 输出。"""
    gpus = []
    for line in output.strip().split("\n"):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "mem_used": float(parts[2]),
                "mem_total": float(parts[3]),
                "utilization": float(parts[4]),
            })
    return gpus


def get_simulated_gpus() -> List[Dict]:
    """返回模拟 GPU 数据（教学演示用）。"""
    return [
        {"index": 0, "name": "NVIDIA A100-SXM4-80GB", "mem_used": 31234, "mem_total": 81920, "utilization": 87},
        {"index": 1, "name": "NVIDIA A100-SXM4-80GB", "mem_used": 45678, "mem_total": 81920, "utilization": 92},
        {"index": 2, "name": "NVIDIA V100-SXM2-32GB", "mem_used": 12456, "mem_total": 32768, "utilization": 45},
        {"index": 3, "name": "NVIDIA V100-SXM2-32GB", "mem_used": 8901, "mem_total": 32768, "utilization": 23},
    ]


def print_gpu_table(gpus: List[Dict]):
    """格式化打印 GPU 信息表格。"""
    print("\n" + "=" * 80)
    print("GPU 状态监控")
    print("=" * 80)

    header = f"{'ID':<4} {'型号':<30} {'显存占用':<20} {'利用率':<10}"
    print(header)
    print("-" * 80)

    for gpu in gpus:
        mem_pct = gpu["mem_used"] / gpu["mem_total"] * 100
        mem_str = f"{gpu['mem_used']:.0f}/{gpu['mem_total']:.0f} MiB ({mem_pct:.1f}%)"
        util_str = f"{gpu['utilization']:.0f}%"
        bar_len = int(gpu["utilization"] / 5)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        print(f"{gpu['index']:<4} {gpu['name']:<30} {mem_str:<20} {util_str} {bar}")

    print("-" * 80)
    total_mem_used = sum(g["mem_used"] for g in gpus)
    total_mem = sum(g["mem_total"] for g in gpus)
    avg_util = sum(g["utilization"] for g in gpus) / len(gpus) if gpus else 0
    print(f"总显存: {total_mem_used:.0f}/{total_mem:.0f} MiB ({total_mem_used/total_mem*100:.1f}%)")
    print(f"平均利用率: {avg_util:.1f}%")


def print_nvidia_smi_style(gpus: List[Dict]):
    """以 nvidia-smi 风格输出。"""
    print("\n" + "=" * 80)
    print("nvidia-smi 风格输出")
    print("=" * 80)
    print("+-----------------------------------------------------------------------------+")
    print("| NVIDIA-SMI 535.104.05   Date: 2026-08-14                                    |")
    print("|-------------------------------+----------------------+----------------------+")
    print("| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC: |")
    print("| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |")
    print("|===============================+======================+======================|")

    for gpu in gpus:
        mem_used_gb = gpu["mem_used"] / 1024
        mem_total_gb = gpu["mem_total"] / 1024
        print(f"|  {gpu['index']}   {gpu['name']:<26}  | Bus-Id: 0x{gpu['index']:016x} |     0 |")
        print(f"|{'':>4}{'':>26}  |     0     |    {mem_used_gb:.1f}/{mem_total_gb:.1f} GiB  |     {gpu['utilization']:>3}%      |")

    print("+-------------------------------+----------------------+----------------------+")


def check_gpu_availability() -> bool:
    """检查是否有可用的 GPU。"""
    gpus = get_gpu_info()
    return any(gpu["mem_used"] > 0 for gpu in gpus)


def monitor_gpus(interval: int = 2, duration: int = 10):
    """监控 GPU 使用率（教学演示，实际环境用 nvidia-smi -l）。"""
    import time
    print(f"\n监控 GPU 使用率（间隔 {interval}s，持续 {duration}s）...")
    end_time = time.time() + duration
    while time.time() < end_time:
        gpus = get_gpu_info()
        timestamp = time.strftime("%H:%M:%S")
        for gpu in gpus:
            print(f"  [{timestamp}] GPU{gpu['index']}: 利用率={gpu['utilization']:.0f}%, 显存={gpu['mem_used']:.0f}/{gpu['mem_total']:.0f}MiB")
        time.sleep(interval)
    print("监控结束。")