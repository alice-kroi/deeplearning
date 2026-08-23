from typing import Optional

from message import Message
from agent import Agent, RuleBasedLLM, STATE_IDLE, STATE_THINKING, STATE_ACTING, STATE_DONE


class OrchestratorAgent(Agent):
    """编排者：任务分解、调度和汇总。"""

    def __init__(self):
        super().__init__(
            name="Orchestrator",
            role="orchestrator",
            system_prompt="你是一个任务编排专家，负责分解任务、调度Agent并汇总结果。",
        )
        self._task_decomposed = False
        self._round_count = 0

    def act(self) -> Message:
        self._round_count += 1
        context = self._build_context()
        last_msg = self._message_history[-1] if self._message_history else None

        if last_msg and "汇总" in last_msg.content:
            response = self.llm.respond(self.role, last_msg.content, context)
            self._last_response = response
            self.state = STATE_DONE
            return Message(
                sender=self.name,
                content=response,
                role=self.role,
                msg_type="final_report",
            )

        if not self._task_decomposed and last_msg:
            self._task_decomposed = True
            response = self.llm.respond(self.role, last_msg.content, context)
            self._last_response = response
            self.state = STATE_DONE
            return Message(
                sender=self.name,
                content=response,
                role=self.role,
                msg_type="task_decomposition",
            )

        if self._task_decomposed:
            coder_result = context.get("code", "")
            reviewer_result = context.get("review", "")
            tester_result = context.get("test", "")

            if coder_result and reviewer_result and tester_result:
                response = self.llm.respond(self.role, "汇总", context)
                self._last_response = response
                self.state = STATE_DONE
                return Message(
                    sender=self.name,
                    content=response,
                    role=self.role,
                    msg_type="final_report",
                )

        response = "等待其他 Agent 完成任务..."
        self._last_response = response
        self.state = STATE_DONE
        return Message(sender=self.name, content=response, role=self.role)


class CoderAgent(Agent):
    """编码者：根据任务要求生成代码实现。"""

    def __init__(self):
        super().__init__(
            name="Coder",
            role="coder",
            system_prompt="你是一个资深软件工程师，负责根据需求生成高质量代码实现。",
        )

    def act(self) -> Message:
        self.state = STATE_ACTING
        context = self._build_context()
        last_msg = self._message_history[-1] if self._message_history else None

        if last_msg:
            response = self.llm.respond(self.role, last_msg.content, context)
        else:
            response = "等待任务分配..."

        self._last_response = response
        self.state = STATE_DONE

        return Message(
            sender=self.name,
            content=response,
            role=self.role,
            msg_type="code_implementation",
        )


class ReviewerAgent(Agent):
    """审查者：检查代码质量并提供反馈。"""

    def __init__(self):
        super().__init__(
            name="Reviewer",
            role="reviewer",
            system_prompt="你是一个代码审查专家，负责检查代码质量、正确性和最佳实践。",
        )

    def act(self) -> Message:
        self.state = STATE_ACTING
        context = self._build_context()
        last_msg = self._message_history[-1] if self._message_history else None

        if last_msg:
            response = self.llm.respond(self.role, last_msg.content, context)
        else:
            response = "等待代码提交..."

        self._last_response = response
        self.state = STATE_DONE

        return Message(
            sender=self.name,
            content=response,
            role=self.role,
            msg_type="code_review",
        )


class TesterAgent(Agent):
    """测试者：生成测试用例并模拟运行。"""

    def __init__(self):
        super().__init__(
            name="Tester",
            role="tester",
            system_prompt="你是一个测试工程师，负责生成测试用例并验证代码正确性。",
        )

    def act(self) -> Message:
        self.state = STATE_ACTING
        context = self._build_context()
        last_msg = self._message_history[-1] if self._message_history else None

        if last_msg:
            response = self.llm.respond(self.role, last_msg.content, context)
        else:
            response = "等待测试任务..."

        self._last_response = response
        self.state = STATE_DONE

        return Message(
            sender=self.name,
            content=response,
            role=self.role,
            msg_type="test_result",
        )


class DebaterProAgent(Agent):
    """正方辩论者。"""

    def __init__(self):
        super().__init__(
            name="Pro",
            role="debater_pro",
            system_prompt="你是正方辩论者，支持用户议题。",
        )
        self._round = 0

    def act(self) -> Message:
        self._round += 1
        context = self._build_context()
        context["round"] = self._round
        last_msg = self._message_history[-1] if self._message_history else None

        if last_msg:
            response = self.llm.respond(self.role, last_msg.content, context)
        else:
            response = "正方准备就绪，等待辩论开始..."

        self._last_response = response
        self.state = STATE_DONE

        return Message(
            sender=self.name,
            content=response,
            role=self.role,
            msg_type="debate_speech",
        )


class DebaterConAgent(Agent):
    """反方辩论者。"""

    def __init__(self):
        super().__init__(
            name="Con",
            role="debater_con",
            system_prompt="你是反方辩论者，反对用户议题。",
        )
        self._round = 0

    def act(self) -> Message:
        self._round += 1
        context = self._build_context()
        context["round"] = self._round
        last_msg = self._message_history[-1] if self._message_history else None

        if last_msg:
            response = self.llm.respond(self.role, last_msg.content, context)
        else:
            response = "反方准备就绪，等待辩论开始..."

        self._last_response = response
        self.state = STATE_DONE

        return Message(
            sender=self.name,
            content=response,
            role=self.role,
            msg_type="debate_speech",
        )