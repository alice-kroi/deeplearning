import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from shell_utils import demo_file_operations, demo_text_processing, demo_process_management, is_windows
from gpu_monitor import get_gpu_info, print_gpu_table, print_nvidia_smi_style
from conda_manager import (
    get_conda_envs, print_env_report,
    conda_commands_cheatsheet, demo_python_version,
)
from shell_script_gen import generate_bash_script, generate_all


def main():
    print("=" * 60)
    print("课程02：Linux 基础知识 - 演示程序")
    print(f"当前平台: {sys.platform}")
    print(f"当前系统: {'Windows' if is_windows() else 'Linux/macOS'}")
    print("=" * 60)

    print("\n" + "█" * 20)
    print("第一部分：Shell 命令与文件操作")
    print("█" * 20)
    demo_file_operations()
    demo_text_processing()
    demo_process_management()

    print("\n" + "█" * 20)
    print("第二部分：GPU 监控")
    print("█" * 20)
    gpus = get_gpu_info()
    print_gpu_table(gpus)
    print_nvidia_smi_style(gpus)

    print("\n" + "█" * 20)
    print("第三部分：Conda 环境管理")
    print("█" * 20)
    envs = get_conda_envs()
    print(f"\n检测到 {len(envs)} 个 conda 环境:")
    for env in envs:
        print(f"  - {env['name']} ({env['path']})")

    active_env = "LLM"
    if any(e["name"] == active_env for e in envs):
        print_env_report(active_env)
    else:
        print(f"\n环境 '{active_env}' 不存在，打印第一个环境:")
        if envs:
            print_env_report(envs[0]["name"])

    conda_commands_cheatsheet()

    print("\n" + "█" * 20)
    print("第四部分：Python 环境信息")
    print("█" * 20)
    demo_python_version()

    print("\n" + "█" * 20)
    print("第五部分：Shell 脚本生成")
    print("█" * 20)
    print("\n[1] 生成训练脚本模板")
    script = generate_bash_script(
        epochs=50, lr=0.0005,
        data_dir="/data/cifar10",
        gpu_ids="0,1",
    )
    print(f"脚本长度: {len(script)} 字符")
    print("\n脚本预览（前30行）:")
    for i, line in enumerate(script.split("\n")[:30]):
        print(f"  {i+1:2d}: {line}")

    print("\n[2] 生成所有脚本模板到 ./generated_scripts")
    output_dir = os.path.join(os.path.dirname(__file__), "generated_scripts")
    generate_all(output_dir)

    print("\n[3] 查看生成的脚本内容")
    for fname in os.listdir(output_dir):
        fpath = os.path.join(output_dir, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            content = f.read()
        lines = content.split("\n")
        print(f"\n  {fname}: {len(lines)} 行")
        print(f"  前3行预览:")
        for line in lines[:3]:
            print(f"    | {line}")

    print("\n" + "=" * 60)
    print("所有演示完成！")
    print("=" * 60)
    print("\n核心要点回顾:")
    print("  1. Linux 文件系统: 单根树结构，/home, /etc, /var, /proc 各司其职")
    print("  2. 文本处理三剑客: grep (搜索), sed (替换), awk (列处理)")
    print("  3. 进程管理: ps/top/kill + 信号 + 前台后台切换")
    print("  4. GPU 监控: nvidia-smi 是你的好朋友")
    print("  5. 环境管理: conda env list / create / export")
    print("  6. 训练保护: nohup / tmux 防止 SSH 断开丢失进程")


if __name__ == "__main__":
    main()