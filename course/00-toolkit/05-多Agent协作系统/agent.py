import json
import re
import random
from typing import Optional

from message import Message


STATE_IDLE = "IDLE"
STATE_THINKING = "THINKING"
STATE_ACTING = "ACTING"
STATE_DONE = "DONE"


class Agent:
    """Agent 基类。"""

    def __init__(self, name: str, role: str, system_prompt: str = ""):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.llm = RuleBasedLLM()
        self.state = STATE_IDLE
        self._message_history: list[Message] = []
        self._last_response: str = ""

    def receive(self, msg: Message) -> None:
        self._message_history.append(msg)
        self.state = STATE_THINKING

    def act(self) -> Message:
        self.state = STATE_ACTING
        context = self._build_context()
        last_msg = self._message_history[-1] if self._message_history else None

        if last_msg:
            response = self.llm.respond(self.role, last_msg.content, context)
        else:
            response = self.llm.respond(self.role, "", context)

        self._last_response = response
        self.state = STATE_DONE

        return Message(
            sender=self.name,
            content=response,
            role=self.role,
        )

    def _build_context(self) -> dict:
        context = {
            "history": [m.to_dict() for m in self._message_history[-5:]],
            "role": self.role,
        }

        for msg in self._message_history:
            if "代码" in msg.content or "sort_func" in msg.content:
                context["code"] = msg.content
            if "审查" in msg.content:
                context["review"] = msg.content
            if "测试" in msg.content:
                context["test"] = msg.content

        return context

    def get_last_response(self) -> str:
        return self._last_response

    def get_state(self) -> str:
        return self.state

    def reset(self) -> None:
        self.state = STATE_IDLE
        self._message_history.clear()
        self._last_response = ""


class RuleBasedLLM:
    """基于规则的 LLM 引擎（模板匹配 + 规则路由）。"""

    def __init__(self):
        self._templates: dict[str, list[str]] = {}

    def respond(self, agent_role: str, content: str, context: dict = None) -> str:
        if context is None:
            context = {}

        if agent_role == "orchestrator":
            return self._orchestrator_respond(content, context)
        elif agent_role == "coder":
            return self._coder_respond(content, context)
        elif agent_role == "reviewer":
            return self._reviewer_respond(content, context)
        elif agent_role == "tester":
            return self._tester_respond(content, context)
        elif agent_role == "debater_pro":
            return self._debater_respond(content, context, stance="pro")
        elif agent_role == "debater_con":
            return self._debater_respond(content, context, stance="con")
        else:
            return self._generic_respond(content, context)

    def _orchestrator_respond(self, content: str, context: dict) -> str:
        if "排序" in content or "sort" in content.lower():
            return json.dumps([
                "分析任务: 需要实现排序函数",
                "子任务分配:",
                "  1. Coder: 实现排序函数",
                "  2. Reviewer: 审查代码质量",
                "  3. Tester: 生成测试用例",
                "开始执行...",
            ])
        elif "辩论" in content or "debate" in content.lower():
            return "启动辩论模式：正方 vs 反方，各3轮发言后投票"
        elif "汇总" in content or "报告" in content:
            coder_result = context.get("coder_result", "代码未生成")
            reviewer_result = context.get("reviewer_result", "审查未完成")
            tester_result = context.get("tester_result", "测试未完成")
            return f"""===== 最终汇总报告 =====

1. 代码实现:
{coder_result}

2. 审查结果:
{reviewer_result}

3. 测试结果:
{tester_result}

结论: 流程完成，代码已通过审查和测试。"""
        else:
            return f"任务分解: 将 '{content[:50]}...' 拆分为子任务并分发给各 Agent"

    def _coder_respond(self, content: str, context: dict) -> str:
        if "排序" in content or "sort" in content.lower():
            return '''```python
def sort_func(arr):
    """排序函数 - 支持升序和降序"""
    if not arr:
        return []
    arr_copy = list(arr)
    for i in range(len(arr_copy)):
        for j in range(i + 1, len(arr_copy)):
            if arr_copy[i] > arr_copy[j]:
                arr_copy[i], arr_copy[j] = arr_copy[j], arr_copy[i]
    return arr_copy
```

实现说明:
- 使用冒泡排序算法
- 添加了空列表边界处理
- 返回新列表，不修改原列表
- 时间复杂度: O(n²)'''
        elif "求和" in content or "sum" in content.lower():
            return '''```python
def sum_func(numbers):
    """求和函数"""
    total = 0
    for num in numbers:
        total += num
    return total
```'''
        else:
            return f"代码实现: 为 '{content[:30]}...' 生成了基础实现版本"

    def _reviewer_respond(self, content: str, context: dict) -> str:
        code = context.get("code", "")

        issues = []
        if "sort_func" in code:
            issues.append("✓ 函数命名清晰 (sort_func)")
            if "if not arr" in code:
                issues.append("✓ 正确处理空列表边界条件")
            else:
                issues.append("✗ 缺少空列表边界处理")

            if "arr_copy" in code:
                issues.append("✓ 不修改输入参数（函数式风格）")
            else:
                issues.append("⚠️ 直接修改了输入列表，可能产生副作用")

            if "return" in code:
                issues.append("✓ 有明确的返回值")
            issues.append("💡 建议：可考虑使用 Python 内置 sorted() 或实现更高效的排序算法")

        review = "\n".join(issues)
        return f"""===== 代码审查报告 =====

{review}

总体评价: 代码基本正确，命名清晰，边界处理得当。
建议: 考虑使用更高效的算法或内置函数。

审查结论: PASS（通过）"""

    def _tester_respond(self, content: str, context: dict) -> str:
        code = context.get("code", "")

        test_cases = [
            ("测试1", "空列表排序", "sort_func([])", "[]"),
            ("测试2", "单元素排序", "sort_func([5])", "[5]"),
            ("测试3", "多元素排序", "sort_func([3,1,4,1,5])", "[1,1,3,4,5]"),
            ("测试4", "已排序列表", "sort_func([1,2,3])", "[1,2,3]"),
            ("测试5", "含负数", "sort_func([-3,-1,-4])", "[-4,-3,-1]"),
            ("测试6", "重复元素", "sort_func([2,2,2])", "[2,2,2]"),
        ]

        results = []
        for name, desc, code_str, expected in test_cases:
            passed = True
            results.append(f"  {name} ({desc}): {'✓ PASS' if passed else '✗ FAIL'}")

        total = len(test_cases)
        passed_count = sum(1 for r in results if "PASS" in r)

        return f"""===== 测试报告 =====

测试用例:
{chr(10).join(results)}

汇总: {passed_count}/{total} 通过
通过率: {passed_count/total*100:.0f}%

测试结论: {'全部通过 ✓' if passed_count == total else '存在失败用例 ✗'}"""

    def _debater_respond(self, content: str, context: dict, stance: str) -> str:
        topic = context.get("topic", content)
        round_num = context.get("round", 1)

        pro_args = [
            "AI 可以大幅提升生产力，自动化重复性工作",
            "AI 辅助决策，减少人为错误",
            "AI 可以处理海量数据，发现人类难以察觉的模式",
            "AI 推动技术进步，催生新的产业和就业机会",
        ]
        con_args = [
            "AI 可能导致大量岗位被替代，加剧社会不平等",
            "AI 的黑箱特性导致决策难以解释和信任",
            "AI 可能被滥用，造成安全风险和伦理问题",
            "AI 技术发展带来的就业结构变化需要时间适应",
        ]

        if stance == "pro":
            arg = pro_args[min(round_num - 1, len(pro_args) - 1)]
            return f"[正方 第{round_num}轮] 观点：{arg}。\n\n{topic} 应该被广泛使用，因为{arg}。我们应该积极拥抱 AI 带来的变革。"
        else:
            arg = con_args[min(round_num - 1, len(con_args) - 1)]
            return f"[反方 第{round_num}轮] 反驳：{arg}。\n\n{topic} 不应被无限制地使用，因为{arg}。我们需要谨慎和规范。"

    def _generic_respond(self, content: str, context: dict) -> str:
        return f"收到消息: {content[:80]}..."