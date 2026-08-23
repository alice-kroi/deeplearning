import subprocess
import sys
import os
import json
from typing import List, Dict, Optional


def get_conda_envs() -> List[Dict]:
    """获取 conda 环境列表。"""
    try:
        result = subprocess.run(
            ["conda", "env", "list", "--json"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            data = json.loads(result.stdout)
            envs = []
            for env_path in data.get("envs", []):
                env_name = os.path.basename(env_path)
                envs.append({"name": env_name, "path": env_path})
            return envs
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
        pass
    return get_simulated_envs()


def get_simulated_envs() -> List[Dict]:
    """返回模拟环境列表（当 conda 不可用时）。"""
    return [
        {"name": "base", "path": "C:\\ProgramData\\anaconda3"},
        {"name": "LLM", "path": "C:\\ProgramData\\anaconda3\\envs\\LLM"},
        {"name": "dl-pytorch", "path": "C:\\Users\\user\\miniconda3\\envs\\dl-pytorch"},
        {"name": "dl-tensorflow", "path": "C:\\Users\\user\\miniconda3\\envs\\dl-tensorflow"},
    ]


def check_package(env_name: str, package: str) -> Optional[str]:
    """检查指定环境中是否安装了包。"""
    try:
        result = subprocess.run(
            ["conda", "list", "-n", env_name, package, "--json"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            data = json.loads(result.stdout)
            if data:
                return data[0].get("version", "unknown")
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
        pass
    return None


def get_env_packages(env_name: str, top_n: int = 10) -> List[Dict]:
    """获取环境中已安装的包。"""
    try:
        result = subprocess.run(
            ["conda", "list", "-n", env_name, "--json"],
            capture_output=True, text=True, timeout=15,
        )
        if result.returncode == 0:
            data = json.loads(result.stdout)
            packages = []
            for pkg in data:
                packages.append({
                    "name": pkg.get("name", "unknown"),
                    "version": pkg.get("version", "unknown"),
                    "build": pkg.get("build", ""),
                })
            return packages[:top_n]
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
        pass
    return []


def print_env_report(env_name: str):
    """打印环境详细报告。"""
    print(f"\n{'='*60}")
    print(f"Conda 环境报告: {env_name}")
    print(f"{'='*60}")

    envs = get_conda_envs()
    target = None
    for e in envs:
        if e["name"] == env_name:
            target = e
            break

    if not target:
        print(f"环境 '{env_name}' 不存在")
        print(f"可用环境: {[e['name'] for e in envs]}")
        return

    print(f"路径: {target['path']}")

    key_packages = ["python", "pytorch", "torch", "numpy", "fastapi", "uvicorn", "pydantic"]
    print("\n关键包检查:")
    for pkg in key_packages:
        version = check_package(env_name, pkg)
        status = f"✓ {version}" if version else "✗ 未安装"
        print(f"  {pkg}: {status}")

    packages = get_env_packages(env_name, top_n=5)
    if packages:
        print(f"\n已安装包（前5个，共{len(packages)}个）:")
        for pkg in packages:
            print(f"  {pkg['name']}=={pkg['version']}")


def conda_commands_cheatsheet():
    """打印 conda 命令速查表。"""
    print(f"\n{'='*60}")
    print("Conda 命令速查表")
    print(f"{'='*60}")
    cheatsheet = [
        ("conda env list", "列出所有环境"),
        ("conda create -n dl python=3.10", "创建新环境"),
        ("conda activate dl", "激活环境"),
        ("conda deactivate", "退出环境"),
        ("conda install pytorch pytorch-cuda=12.1 -c pytorch -c nvidia", "安装 PyTorch"),
        ("conda install numpy pandas", "安装常用包"),
        ("conda env export > environment.yml", "导出环境配置"),
        ("conda env create -f environment.yml", "从配置文件创建环境"),
        ("conda env remove -n old_env", "删除环境"),
        ("conda clean --all", "清理缓存"),
        ("pip freeze > requirements.txt", "导出 pip 包列表"),
        ("pip install -r requirements.txt", "从文件安装包"),
    ]
    for cmd, desc in cheatsheet:
        print(f"  {cmd:<55} # {desc}")


def demo_python_version():
    """演示 Python 版本信息。"""
    print(f"\n{'='*60}")
    print("Python 环境信息")
    print(f"{'='*60}")
    print(f"Python 版本: {sys.version}")
    print(f"平台: {sys.platform}")
    print(f"可执行文件: {sys.executable}")
    print(f"标准库路径: {os.path.dirname(os.__file__)}")

    try:
        import torch
        print(f"\nPyTorch 版本: {torch.__version__}")
        print(f"CUDA 可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA 版本: {torch.version.cuda}")
            print(f"GPU 数量: {torch.cuda.device_count()}")
    except ImportError:
        print("\nPyTorch: 未安装")

    try:
        import fastapi
        print(f"FastAPI 版本: {fastapi.__version__}")
    except ImportError:
        print("FastAPI: 未安装")

    try:
        import pydantic
        print(f"Pydantic 版本: {pydantic.__version__}")
    except ImportError:
        print("Pydantic: 未安装")