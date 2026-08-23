from typing import Optional
from collections import defaultdict

from message import Message
from agent import Agent


class CommunicationChannel:
    """通信通道：支持广播和点对点消息传递。"""

    def __init__(self):
        self._agents: dict[str, Agent] = {}
        self._history: list[Message] = []
        self._subscriptions: dict[str, list[str]] = defaultdict(list)

    def register_agent(self, agent: Agent) -> None:
        self._agents[agent.name] = agent

    def register_agents(self, agents: list[Agent]) -> None:
        for agent in agents:
            self.register_agent(agent)

    def broadcast(self, msg: Message) -> None:
        self._history.append(msg)
        for agent_name, agent in self._agents.items():
            if agent_name != msg.sender:
                agent.receive(msg)

    def direct(self, msg: Message) -> None:
        self._history.append(msg)
        if msg.receiver and msg.receiver in self._agents:
            self._agents[msg.receiver].receive(msg)

    def send_to(self, sender: str, receiver: str, content: str, role: str = "") -> Message:
        msg = Message(
            sender=sender,
            receiver=receiver,
            content=content,
            role=role,
        )
        self.direct(msg)
        return msg

    def broadcast_from(self, sender: str, content: str, role: str = "") -> Message:
        msg = Message(
            sender=sender,
            content=content,
            role=role,
        )
        self.broadcast(msg)
        return msg

    def get_history(self, limit: int = 50) -> list[Message]:
        return self._history[-limit:]

    def get_agent(self, name: str) -> Optional[Agent]:
        return self._agents.get(name)

    def get_agent_names(self) -> list[str]:
        return list(self._agents.keys())

    def message_count(self) -> int:
        return len(self._history)

    def clear_history(self) -> None:
        self._history.clear()

    def print_history(self, limit: int = 20) -> None:
        history = self.get_history(limit)
        print(f"\n消息历史（最近 {len(history)} 条）:")
        for msg in history:
            print(f"  {msg}")