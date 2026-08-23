import time
import uuid
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Message:
    sender: str
    content: str
    receiver: Optional[str] = None
    role: str = "message"
    message_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: float = field(default_factory=time.time)
    msg_type: str = "normal"

    def to_dict(self) -> dict:
        return {
            "sender": self.sender,
            "receiver": self.receiver,
            "role": self.role,
            "content": self.content,
            "message_id": self.message_id,
            "timestamp": time.strftime("%H:%M:%S", time.localtime(self.timestamp)),
            "msg_type": self.msg_type,
        }

    def __repr__(self) -> str:
        receiver = self.receiver or "广播"
        ts = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
        return f"[{ts}] {self.sender} -> {receiver}: {self.content[:80]}"


class MessageBus:
    """简化版消息总线，用于直接消息传递。"""

    def __init__(self):
        self._queues: dict[str, list[Message]] = {}

    def send(self, msg: Message) -> None:
        if msg.receiver:
            if msg.receiver not in self._queues:
                self._queues[msg.receiver] = []
            self._queues[msg.receiver].append(msg)

    def receive(self, agent_name: str) -> list[Message]:
        return self._queues.pop(agent_name, [])

    def has_messages(self, agent_name: str) -> bool:
        return bool(self._queues.get(agent_name))