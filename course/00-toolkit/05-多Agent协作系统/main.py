import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from message import Message
from agent import Agent
from agents import (
    OrchestratorAgent, CoderAgent, ReviewerAgent, TesterAgent,
    DebaterProAgent, DebaterConAgent,
)
from channel import CommunicationChannel
from groupchat import GroupChat
from patterns import PipelinePattern, DebatePattern, OrchestratorPattern


def demo_multi_agent_coding():
    """演示：多 Agent 协作完成编码任务。"""
    print("=" * 60)
    print("演示1：多 Agent 协作编码")
    print("=" * 60)

    channel = CommunicationChannel()
    orchestrator = OrchestratorAgent()
    coder = CoderAgent()
    reviewer = ReviewerAgent()
    tester = TesterAgent()

    channel.register_agents([orchestrator, coder, reviewer, tester])

    print("\n初始化 Agent...")
    print(f"  注册的 Agent: {channel.get_agent_names()}")

    orchestrator_pattern = OrchestratorPattern(orchestrator, channel)
    task = "写一个排序函数并验证"

    print(f"\n任务: {task}")
    print("开始执行编排...")

    result = orchestrator_pattern.execute(task)

    print(f"\n执行结果:")
    print(f"  总轮数: {result['rounds']}")
    print(f"  是否完成: {result['finished']}")
    print(f"  消息总数: {result['messages_count']}")

    print(f"\n对话记录:")
    for conv in result["conversations"]:
        print(f"\n  [第{conv['round']}轮] {conv['speaker']}:")
        content_preview = conv['message'][:100].replace('\n', ' ')
        print(f"    {content_preview}...")

    return result


def demo_debate():
    """演示：辩论模式。"""
    print("\n" + "=" * 60)
    print("演示2：辩论模式")
    print("=" * 60)

    channel = CommunicationChannel()
    pro = DebaterProAgent()
    con = DebaterConAgent()

    channel.register_agents([pro, con])

    debate = DebatePattern(pro, con, channel, max_rounds=3)
    topic = "是否应该广泛使用 AI"

    print(f"\n辩论主题: {topic}")
    print(f"正方: {pro.name}")
    print(f"反方: {con.name}")
    print(f"轮数: {debate.max_rounds}")

    result = debate.execute(topic)

    print(f"\n辩论结果:")
    print(f"  正方票数: {result['pro_votes']}")
    print(f"  反方票数: {result['con_votes']}")
    print(f"  获胜方: {result['winner']}")
    print(f"  总结: {result['result']}")

    channel.print_history(limit=20)

    return result


def demo_pipeline():
    """演示：流水线模式。"""
    print("\n" + "=" * 60)
    print("演示3：流水线模式")
    print("=" * 60)

    channel = CommunicationChannel()
    coder = CoderAgent()
    reviewer = ReviewerAgent()
    tester = TesterAgent()

    channel.register_agents([coder, reviewer, tester])

    pipeline = PipelinePattern([coder, reviewer, tester], channel)
    task = "实现一个求和函数"

    print(f"\n流水线任务: {task}")
    print(f"阶段: Coder → Reviewer → Tester")

    messages = pipeline.execute(task)

    print(f"\n执行过程:")
    for msg in messages:
        if msg.msg_type:
            print(f"  [{msg.role}] {msg.sender}: {msg.content[:80]}...")

    return messages


def main():
    print("=" * 60)
    print("课程05：多 Agent 协作系统 - 演示程序")
    print("=" * 60)

    demo_multi_agent_coding()
    demo_debate()
    demo_pipeline()

    print("\n" + "=" * 60)
    print("所有演示完成！")
    print("=" * 60)
    print("\n核心要点回顾:")
    print("  1. 多 Agent 协作 = 角色分工 + 消息传递 + 编排模式")
    print("  2. 四种拓扑: 中心化/去中心化/层级化/群聊")
    print("  3. 通信机制: 广播/点对点/消息总线")
    print("  4. 编排模式: 流水线/辩论/fan-out/fan-in")
    print("  5. 关键防护: 轮数上限 + 终止条件 + 消息去重")
    print("  6. LLM 模拟: RuleBasedLLM 基于模板的规则引擎")
    print("\n注意：本课程使用 RuleBasedLLM（规则模板引擎），")
    print("    而非真实 LLM API，这是有意的设计选择。")


if __name__ == "__main__":
    main()