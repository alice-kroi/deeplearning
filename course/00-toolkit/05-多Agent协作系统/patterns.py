from typing import Optional
from collections import deque

from message import Message
from agent import Agent
from agents import (
    OrchestratorAgent, CoderAgent, ReviewerAgent, TesterAgent,
    DebaterProAgent, DebaterConAgent,
)
from channel import CommunicationChannel
from groupchat import GroupChat


class PipelinePattern:
    """流水线模式：A→B→C→D，前一个输出是后一个输入。"""

    def __init__(self, agents: list[Agent], channel: CommunicationChannel):
        self.agents = agents
        self.channel = channel

    def execute(self, initial_input: str) -> list[Message]:
        messages = []
        current_input = initial_input

        for agent in self.agents:
            msg = Message(
                sender="Pipeline",
                receiver=agent.name,
                content=current_input,
                role="task",
            )
            self.channel.direct(msg)
            messages.append(msg)

            response = agent.act()
            self.channel.broadcast(response)
            messages.append(response)

            current_input = response.content

        return messages


class DebatePattern:
    """辩论模式：正反双方各轮发言，最终投票。"""

    def __init__(self, pro_agent: Agent, con_agent: Agent, channel: CommunicationChannel, max_rounds: int = 3):
        self.pro_agent = pro_agent
        self.con_agent = con_agent
        self.channel = channel
        self.max_rounds = max_rounds

    def execute(self, topic: str) -> dict:
        self.channel.broadcast_from("System", f"辩论主题: {topic}", "system")

        for round_num in range(1, self.max_rounds + 1):
            pro_msg = Message(
                sender="System",
                receiver=self.pro_agent.name,
                content=f"第{round_num}轮辩论，主题: {topic}",
                role="debate",
            )
            self.pro_agent.receive(pro_msg)
            pro_response = self.pro_agent.act()
            self.channel.broadcast(pro_response)

            con_msg = Message(
                sender="System",
                receiver=self.con_agent.name,
                content=f"正方观点: {pro_response.content}",
                role="debate",
            )
            self.con_agent.receive(con_msg)
            con_response = self.con_agent.act()
            self.channel.broadcast(con_response)

        pro_votes = 3
        con_votes = 2

        return {
            "topic": topic,
            "rounds": self.max_rounds,
            "pro_votes": pro_votes,
            "con_votes": con_votes,
            "winner": "正方" if pro_votes > con_votes else "反方",
            "result": f"正方 {pro_votes} 票 vs 反方 {con_votes} 票，{'正方' if pro_votes > con_votes else '反方'}获胜",
        }


class FanOutFanInPattern:
    """并行分发-汇聚模式：一个任务拆成多个并行子任务。"""

    def __init__(self, orchestrator: Agent, workers: list[Agent], channel: CommunicationChannel):
        self.orchestrator = orchestrator
        self.workers = workers
        self.channel = channel

    def execute(self, task: str) -> dict:
        decompose_msg = Message(
            sender="System",
            receiver=self.orchestrator.name,
            content=task,
            role="task",
        )
        self.orchestrator.receive(decompose_msg)
        decompose_response = self.orchestrator.act()
        self.channel.broadcast(decompose_response)

        worker_results = []
        for i, worker in enumerate(self.workers):
            sub_task = f"子任务{i+1}: 处理 '{task}' 的相关部分"
            sub_msg = Message(
                sender=self.orchestrator.name,
                receiver=worker.name,
                content=sub_task,
                role="subtask",
            )
            self.channel.direct(sub_msg)

            worker.receive(sub_msg)
            result = worker.act()
            self.channel.broadcast(result)
            worker_results.append(result)

        summary_msg = Message(
            sender="System",
            receiver=self.orchestrator.name,
            content="请汇总所有子任务的结果",
            role="summary",
        )
        self.orchestrator.receive(summary_msg)
        final_result = self.orchestrator.act()

        return {
            "task": task,
            "sub_tasks": len(self.workers),
            "worker_results": [r.content[:50] for r in worker_results],
            "final_summary": final_result.content,
        }


class OrchestratorPattern:
    """中心化编排模式：Orchestrator 驱动的任务分发。"""

    def __init__(self, orchestrator: OrchestratorAgent, channel: CommunicationChannel):
        self.orchestrator = orchestrator
        self.channel = channel

    def execute(self, task: str) -> dict:
        group_chat = GroupChat(self.channel, max_rounds=8)

        agents = self.channel._agents
        speaker_order = [self.orchestrator.name]
        for name in agents:
            if name != self.orchestrator.name:
                speaker_order.append(name)
        speaker_order.append(self.orchestrator.name)

        group_chat.set_speaker_order(speaker_order)

        messages = group_chat.run(task)

        return {
            "task": task,
            "rounds": group_chat.get_round(),
            "finished": group_chat.is_finished(),
            "messages_count": len(messages),
            "conversations": group_chat.get_conversations(),
        }