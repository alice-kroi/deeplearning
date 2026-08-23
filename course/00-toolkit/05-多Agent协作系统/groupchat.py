from typing import Optional
from collections import deque

from message import Message
from agent import Agent
from agents import OrchestratorAgent, CoderAgent, ReviewerAgent, TesterAgent
from channel import CommunicationChannel


class GroupChat:
    """群聊编排器：管理多 Agent 群聊的发言顺序、轮数限制和终止条件。"""

    def __init__(self, channel: CommunicationChannel, max_rounds: int = 10):
        self.channel = channel
        self.max_rounds = max_rounds
        self._round = 0
        self._speaker_queue: deque[str] = deque()
        self._speaker_order: list[str] = []
        self._conversations: list[dict] = []
        self._finished = False

    def set_speaker_order(self, order: list[str]) -> None:
        self._speaker_order = order
        self._speaker_queue = deque(order)

    def add_speaker(self, name: str) -> None:
        if name not in self._speaker_order:
            self._speaker_order.append(name)
            self._speaker_queue.append(name)

    def run(self, initial_message: str) -> list[Message]:
        self._round = 0
        self._finished = False
        all_messages = []

        initial_msg = Message(
            sender="System",
            content=initial_message,
            role="system",
        )
        self.channel.broadcast(initial_msg)
        all_messages.append(initial_msg)

        while not self._finished and self._round < self.max_rounds:
            self._round += 1
            speaker_name = self._get_next_speaker()

            if speaker_name is None:
                break

            agent = self.channel.get_agent(speaker_name)
            if agent is None:
                continue

            response_msg = agent.act()
            response_msg.receiver = None
            self.channel.broadcast(response_msg)
            all_messages.append(response_msg)

            self._conversations.append({
                "round": self._round,
                "speaker": speaker_name,
                "message": response_msg.content,
            })

            if self._should_terminate(response_msg):
                self._finished = True

        return all_messages

    def _get_next_speaker(self) -> Optional[str]:
        if not self._speaker_queue:
            return None
        return self._speaker_queue.popleft()

    def _should_terminate(self, msg: Message) -> bool:
        content_lower = msg.content.lower()
        if "final" in content_lower and "报告" in msg.content:
            return True
        if "FINAL" in msg.content:
            return True
        if msg.msg_type == "final_report":
            return True
        return False

    def get_round(self) -> int:
        return self._round

    def is_finished(self) -> bool:
        return self._finished

    def get_conversations(self) -> list[dict]:
        return self._conversations.copy()

    def print_conversations(self) -> None:
        print(f"\n{'='*60}")
        print(f"群聊对话记录（共 {self._round} 轮）")
        print(f"{'='*60}")
        for conv in self._conversations:
            print(f"\n[第{conv['round']}轮] {conv['speaker']}:")
            for line in conv['message'].split('\n')[:8]:
                print(f"  {line}")

    def reset(self) -> None:
        self._round = 0
        self._finished = False
        self._conversations.clear()
        self._speaker_queue = deque(self._speaker_order)