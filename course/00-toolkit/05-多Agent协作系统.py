# -*- coding: utf-8 -*-
"""
多 Agent 协作系统 - 可运行代码演示
用纯 Python 标准库实现一个简化版多 Agent 框架：
  - Message / Agent / RuleBasedLLM 基础设施
  - OrchestratorAgent / CoderAgent / ReviewerAgent / TesterAgent 四个专职 Agent
  - CommunicationChannel 消息总线（broadcast + direct + 历史记录）
  - GroupChat 群聊管理（发言顺序 + 轮数限制 + 终止条件）
两个完整 demo：
  1) Coder + Reviewer + Tester 协作完成"写排序函数并验证"
  2) 正反两方辩论"是否应该使用 AI"，3 轮后投票
所有"LLM 调用"为规则模拟，无网络下载，CPU 友好。
运行：python 05-多Agent协作系统.py
"""
import time
import random
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum


# ============================================================
# (a) Message：Agent 间通信的基本单元
# ============================================================
class AgentState(Enum):
    """Agent 状态机"""
    IDLE = "IDLE"            # 空闲
    THINKING = "THINKING"   # 思考中
    ACTING = "ACTING"        # 行动中
    DONE = "DONE"            # 本轮完成


@dataclass
class Message:
    """消息数据类"""
    role: str                # 消息角色：user / assistant / system
    content: str             # 消息内容
    sender: str              # 发送者 Agent 名
    receiver: str            # 接收者 Agent 名（"ALL" 表示广播）
    timestamp: float = field(default_factory=time.time)
    msg_type: str = "text"   # 消息类型：text / code / review / test_result / final / vote

    def brief(self, max_len: int = 80) -> str:
        """简短预览"""
        c = self.content.replace("\n", " ")
        return c if len(c) <= max_len else c[:max_len - 3] + "..."

    def format(self) -> str:
        """格式化打印"""
        recv = self.receiver if self.receiver != "ALL" else "ALL"
        return (f"[{self.msg_type:5}] {self.sender:>14} -> {recv:<14} "
                f"| {self.brief()}")


# ============================================================
# (b) RuleBasedLLM：规则模拟的"LLM 大脑"
# ============================================================
class RuleBasedLLM:
    """
    规则匹配 + 模板生成的极简 LLM 模拟。
    所有 Agent 共用同一个"大脑"，但行为由各自的 system_prompt 约束。
    """

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)

    def think(self, system_prompt: str, history: List[Message],
              task: str = "") -> str:
        """根据 system_prompt 与历史消息生成回复"""
        # 把历史拼成文本便于规则匹配
        joined = " ".join(m.content for m in history if m.role != "system").lower()

        # —— 规则 1：任务分解 ——
        if "分解任务" in system_prompt or "orchestrator" in system_prompt.lower():
            return self._orchestrate(task, joined)

        # —— 规则 2：写代码 ——
        if "写代码" in system_prompt or "coder" in system_prompt.lower():
            return self._generate_code(task or joined)

        # —— 规则 3：审查 ——
        if "审查" in system_prompt or "reviewer" in system_prompt.lower():
            return self._review_code(joined)

        # —— 规则 4：测试 ——
        if "测试" in system_prompt or "tester" in system_prompt.lower():
            return self._generate_tests(joined)

        # —— 规则 5：辩论 ——
        if "辩论" in system_prompt or "debate" in system_prompt.lower():
            stance = "正方" if "正方" in system_prompt else "反方"
            return self._debate(stance, joined)

        # —— 默认回声 ——
        return f"[规则LLM] 已收到任务: {task or joined[:40]}，暂无专用规则。"

    # -------- 任务分解 --------
    def _orchestrate(self, task: str, history: str) -> str:
        if not task:
            # 从历史推断当前阶段
            if "测试" in history and "审查" in history:
                return "FINAL"
            if "审查" in history:
                return "NEXT:tester"
            if "def " in history:
                return "NEXT:reviewer"
            return "NEXT:coder"
        # 初始分解
        return ("子任务清单:\n"
                "1. 写一个排序函数（支持升序，处理空列表与单元素）\n"
                "2. 审查代码：边界处理、命名、复杂度\n"
                "3. 生成测试用例并运行，报告通过率")

    # -------- 生成代码 --------
    def _generate_code(self, task: str) -> str:
        # 根据任务关键词选择模板
        if "排序" in task or "sort" in task:
            return ("```python\n"
                    "def sort_func(arr):\n"
                    "    \"\"\"对列表升序排序（插入排序实现）\"\"\"\n"
                    "    if not arr:\n"
                    "        return []\n"
                    "    result = list(arr)\n"
                    "    for i in range(1, len(result)):\n"
                    "        key = result[i]\n"
                    "        j = i - 1\n"
                    "        while j >= 0 and result[j] > key:\n"
                    "            result[j + 1] = result[j]\n"
                    "            j -= 1\n"
                    "        result[j + 1] = key\n"
                    "    return result\n"
                    "```")
        return "```python\ndef placeholder():\n    pass\n```"

    # -------- 审查代码 --------
    def _review_code(self, code: str) -> str:
        findings = []
        # 规则 1：边界处理
        if "if not arr" in code:
            findings.append("[INFO] 边界处理: 已处理空列表，符合规范")
        else:
            findings.append("[WARN] 边界处理: 缺少空列表检查，建议补充")
        # 规则 2：命名规范
        if "sort_func" in code or "def " in code:
            findings.append("[INFO] 命名: 函数命名清晰")
        # 规则 3：复杂度
        if "while" in code and "for" in code:
            findings.append("[INFO] 复杂度: O(n^2) 插入排序，小规模可用")
        # 规则 4：文档
        if '"""' in code:
            findings.append("[INFO] 文档: 含 docstring")
        else:
            findings.append("[WARN] 文档: 缺少 docstring")
        passed = sum(1 for f in findings if f.startswith("[INFO]"))
        return "审查反馈:\n" + "\n".join(findings) + f"\n通过率: {passed}/{len(findings)}"

    # -------- 生成测试 --------
    def _generate_tests(self, code: str) -> str:
        cases = [
            ("空列表", "[]", "[]"),
            ("单元素", "[5]", "[5]"),
            ("已排序", "[1,2,3]", "[1,2,3]"),
            ("逆序", "[3,2,1]", "[1,2,3]"),
            ("重复", "[2,1,2]", "[1,2,2]"),
        ]
        results = []
        passed = 0
        for name, inp, exp in cases:
            try:
                arr = eval(inp)
                # 模拟运行 sort_func
                if not arr:
                    got = []
                else:
                    result = list(arr)
                    for i in range(1, len(result)):
                        key = result[i]
                        j = i - 1
                        while j >= 0 and result[j] > key:
                            result[j + 1] = result[j]
                            j -= 1
                        result[j + 1] = key
                    got = result
                ok = got == eval(exp)
                results.append(f"  {name}: 输入{inp} 期望{exp} 实际{got} -> {'PASS' if ok else 'FAIL'}")
                if ok:
                    passed += 1
            except Exception as e:
                results.append(f"  {name}: 执行错误 {e}")
        return f"测试结果（通过率 {passed}/{len(cases)}）:\n" + "\n".join(results)

    # -------- 辩论 --------
    def _debate(self, stance: str, history: str) -> str:
        # 判断是否已有对方观点
        if stance == "正方":
            points = [
                "AI 大幅提升生产效率，让人类从重复劳动中解放",
                "AI 在医疗、科研等领域带来突破，加速创新",
                "历史上每次技术革命都带来阵痛但最终造福社会",
            ]
        else:
            points = [
                "AI 取代大量岗位，加剧失业与不平等",
                "AI 决策黑箱化，难以问责与监管",
                "过度依赖 AI 会削弱人类独立思考能力",
            ]
        # 简单轮次：根据历史长度选观点
        idx = (history.count("AI") + history.count("ai")) % len(points)
        return f"[{stance}] {points[idx]}"


# ============================================================
# (c) Agent 基类
# ============================================================
class Agent:
    """Agent 基类：拥有角色、上下文与 act 行为"""

    def __init__(self, name: str, role_description: str, system_prompt: str,
                 llm: RuleBasedLLM):
        self.name = name
        self.role_description = role_description
        self.system_prompt = system_prompt
        self.llm = llm
        self.state = AgentState.IDLE
        self.inbox: List[Message] = []   # 收件箱
        self.history: List[Message] = [] # 已处理的历史

    def receive(self, msg: Message) -> None:
        """接收消息"""
        self.inbox.append(msg)

    def act(self) -> Optional[Message]:
        """处理收件箱并产出一个动作（返回 Message 或 None）"""
        if not self.inbox:
            return None
        self.state = AgentState.THINKING
        # 合并收件箱到历史
        while self.inbox:
            self.history.append(self.inbox.pop(0))
        # 用 LLM 思考
        self.state = AgentState.ACTING
        task = self._extract_task()
        reply_text = self.llm.think(self.system_prompt, self.history, task)
        self.state = AgentState.DONE
        return self._build_reply(reply_text)

    def _extract_task(self) -> str:
        """从最近一条非系统消息提取任务描述"""
        for m in reversed(self.history):
            if m.role != "system" and m.msg_type in ("text", "code"):
                return m.content
        return ""

    def _build_reply(self, text: str) -> Message:
        """子类可覆盖：把 LLM 输出包装为 Message"""
        # 解析 msg_type
        if text.startswith("FINAL") or "汇总" in text:
            mtype = "final"
        elif "```" in text:
            mtype = "code"
        elif "审查" in text or "通过率" in text:
            mtype = "review"
        elif "测试" in text or "PASS" in text:
            mtype = "test_result"
        else:
            mtype = "text"
        return Message(role="assistant", content=text, sender=self.name,
                       receiver="ALL", msg_type=mtype)


# ============================================================
# (d) 专职 Agent
# ============================================================
class OrchestratorAgent(Agent):
    """任务分解 + 分发 + 汇总。基于"最新收到的消息来自谁"驱动派发。"""

    def __init__(self, llm: RuleBasedLLM, task: str = ""):
        super().__init__(
            name="Orchestrator",
            role_description="任务分解与汇总",
            system_prompt="你是 Orchestrator，负责分解任务、分发给 Coder/Reviewer/Tester，最后汇总。",
            llm=llm,
        )
        self.task = task
        self.plan: List[str] = []
        self.collected: Dict[str, str] = {}
        self._new_from: Optional[str] = None   # 本轮最新收到消息的发送者

    def act(self) -> Optional[Message]:
        # 阶段 0：尚未分解任务 -> 生成计划并派给 Coder
        if not self.plan:
            plan_text = self.llm.think(self.system_prompt, [], self.task)
            self.plan = [line for line in plan_text.splitlines()
                         if line.strip() and line[0].isdigit()]
            return Message(role="assistant", content=plan_text, sender=self.name,
                           receiver="Coder", msg_type="text")
        # 处理收件箱，记录本轮"最新来自谁"
        self._new_from = None
        while self.inbox:
            msg = self.inbox.pop(0)
            self.history.append(msg)
            if msg.sender == "Coder":
                self.collected["code"] = msg.content
                self._new_from = "Coder"
            elif msg.sender == "Reviewer":
                self.collected["review"] = msg.content
                self._new_from = "Reviewer"
            elif msg.sender == "Tester":
                self.collected["test"] = msg.content
                self._new_from = "Tester"
        # 根据最新来源决定派发对象（消息驱动，无 phase 计数器）
        if self._new_from == "Coder" and "code" in self.collected:
            # 收到代码 -> 派给 Reviewer 审查
            return Message(role="assistant", content=self.collected["code"],
                           sender=self.name, receiver="Reviewer", msg_type="code")
        if self._new_from == "Reviewer" and "review" in self.collected:
            # 收到审查 -> 把代码+审查要点派给 Tester
            payload = self.collected["code"] + "\n\n审查要点:\n" + self.collected["review"]
            return Message(role="assistant", content=payload,
                           sender=self.name, receiver="Tester", msg_type="code")
        if self._new_from == "Tester" and "test" in self.collected:
            # 收到测试结果 -> 汇总最终报告
            return self._summarize()
        return None

    def _summarize(self) -> Message:
        code = self.collected.get("code", "(无)")
        review = self.collected.get("review", "(无)")
        test = self.collected.get("test", "(无)")
        report = (
            "===== 最终汇总报告 =====\n"
            f"【任务】{self.task}\n\n"
            f"【代码】\n{code}\n\n"
            f"【审查反馈】\n{review}\n\n"
            f"【测试结果】\n{test}\n\n"
            "【结论】三 Agent 协作完成，代码已通过审查与测试。"
        )
        return Message(role="assistant", content=report, sender=self.name,
                       receiver="ALL", msg_type="final")


class CoderAgent(Agent):
    def __init__(self, llm: RuleBasedLLM):
        super().__init__(
            name="Coder",
            role_description="代码生成",
            system_prompt="你是 Coder，负责写代码。任务含'写代码'或'coder'时生成对应实现。",
            llm=llm,
        )


class ReviewerAgent(Agent):
    def __init__(self, llm: RuleBasedLLM):
        super().__init__(
            name="Reviewer",
            role_description="代码审查",
            system_prompt="你是 Reviewer，负责审查代码。从边界处理、命名、复杂度、文档四维度给反馈。",
            llm=llm,
        )


class TesterAgent(Agent):
    def __init__(self, llm: RuleBasedLLM):
        super().__init__(
            name="Tester",
            role_description="生成测试并运行",
            system_prompt="你是 Tester，负责为代码生成测试用例并模拟运行，报告通过率。",
            llm=llm,
        )


# ============================================================
# (e) CommunicationChannel：消息总线
# ============================================================
class CommunicationChannel:
    """消息总线：支持广播、点对点，保留完整历史"""

    def __init__(self):
        self.history: List[Message] = []
        self.agents: Dict[str, Agent] = {}

    def register(self, agent: Agent) -> None:
        self.agents[agent.name] = agent

    def broadcast(self, msg: Message) -> None:
        """广播给除发送者外的所有 Agent"""
        self.history.append(msg)
        for name, agent in self.agents.items():
            if name != msg.sender:
                agent.receive(msg)

    def direct(self, msg: Message) -> None:
        """点对点投递"""
        self.history.append(msg)
        target = self.agents.get(msg.receiver)
        if target:
            target.receive(msg)
        else:
            print(f"  [警告] 找不到接收者: {msg.receiver}")

    def print_history(self, title: str = "消息历史") -> None:
        print(f"\n  --- {title} (共 {len(self.history)} 条) ---")
        for m in self.history:
            print(f"  {m.format()}")


# ============================================================
# (f) GroupChat：多 Agent 群聊管理
# ============================================================
class GroupChat:
    """
    管理多 Agent 群聊：发言顺序、轮数限制、终止条件。
    支持 Orchestrator 指派模式与轮询模式。
    """

    def __init__(self, channel: CommunicationChannel, max_rounds: int = 10):
        self.channel = channel
        self.max_rounds = max_rounds
        self.terminated = False
        self.termination_reason = ""

    def run_sequential(self, order: List[str], initial_msg: Message) -> Optional[Message]:
        """
        顺序流水线：按 order 依次唤醒各 Agent，前一个输出作为后一个输入。
        initial_msg 投递给第一个 Agent。返回最后一条消息。
        """
        last_msg = initial_msg
        self.channel.direct(initial_msg)
        for round_idx in range(self.max_rounds):
            if self.terminated:
                break
            speaker_name = order[round_idx % len(order)]
            speaker = self.channel.agents[speaker_name]
            reply = speaker.act()
            if reply is None:
                continue
            self.channel.broadcast(reply)
            last_msg = reply
            # 检测终止：final 消息
            if reply.msg_type == "final":
                self.terminated = True
                self.termination_reason = "Orchestrator 输出 FINAL"
                break
        if not self.terminated:
            self.terminated = True
            self.termination_reason = f"达到最大轮数 {self.max_rounds}"
        return last_msg

    def run_debate(self, pro: Agent, con: Agent, topic: str,
                   rounds: int = 3) -> Dict[str, Any]:
        """
        辩论模式：正反双方各发言 rounds 轮，然后投票。
        返回 {pro_points, con_points, votes, winner}
        """
        pro_points: List[str] = []
        con_points: List[str] = []
        # 初始议题
        topic_msg = Message(role="user", content=f"辩论议题: {topic}",
                            sender="Moderator", receiver="ALL", msg_type="text")
        self.channel.broadcast(topic_msg)
        pro.receive(topic_msg)
        con.receive(topic_msg)
        # 交替发言
        for i in range(rounds):
            pro_reply = pro.act()
            if pro_reply:
                self.channel.broadcast(pro_reply)
                pro_points.append(pro_reply.content)
            con_reply = con.act()
            if con_reply:
                self.channel.broadcast(con_reply)
                con_points.append(con_reply.content)
        # 投票（用 LLM 随机+倾向模拟）
        votes = self._vote(pro_points, con_points)
        winner = "正方" if votes["pro"] > votes["con"] else ("反方" if votes["con"] > votes["pro"] else "平局")
        self.terminated = True
        self.termination_reason = f"辩论 {rounds} 轮后投票完成"
        return {
            "topic": topic,
            "pro_points": pro_points,
            "con_points": con_points,
            "votes": votes,
            "winner": winner,
        }

    def _vote(self, pro_points: List[str], con_points: List[str]) -> Dict[str, int]:
        """模拟投票：基于论点数量 + 随机扰动"""
        rng = random.Random(123)
        base_pro = len(pro_points)
        base_con = len(con_points)
        # 5 个虚拟投票者
        pro_votes = sum(1 for _ in range(5) if rng.random() < (base_pro / (base_pro + base_con + 0.1)))
        return {"pro": pro_votes, "con": 5 - pro_votes}


# ============================================================
# 演示主流程
# ============================================================
def print_section(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def demo_coder_reviewer_tester():
    """演示 1：Coder + Reviewer + Tester 协作完成排序函数任务"""
    print_section("演示 1：Coder + Reviewer + Tester 三 Agent 协作")
    print("任务: 写一个排序函数并验证")
    print("-" * 70)

    llm = RuleBasedLLM(seed=42)
    orchestrator = OrchestratorAgent(llm, task="写一个排序函数并验证")
    coder = CoderAgent(llm)
    reviewer = ReviewerAgent(llm)
    tester = TesterAgent(llm)

    channel = CommunicationChannel()
    for a in (orchestrator, coder, reviewer, tester):
        channel.register(a)

    chat = GroupChat(channel, max_rounds=12)

    # Orchestrator 指派模式：每步让 Orchestrator 自己决定派给谁，全程消息驱动
    # （不手动修改 orchestrator 内部状态，避免状态机错乱）
    print("\n[步骤 1] Orchestrator 分解任务")
    plan_msg = orchestrator.act()
    if plan_msg:
        channel.history.append(plan_msg)
        print(f"  {plan_msg.format()}")
        coder.receive(plan_msg)          # 派给 Coder

    print("\n[步骤 2] Coder 生成代码")
    code_msg = coder.act()
    if code_msg:
        channel.history.append(code_msg)
        print(f"  {code_msg.format()}")
        orchestrator.receive(code_msg)  # Coder 把代码交回 Orchestrator

    print("\n[步骤 3] Orchestrator 把代码派给 Reviewer 审查")
    dispatch_review = orchestrator.act()   # _new_from==Coder -> 派给 Reviewer
    if dispatch_review:
        channel.history.append(dispatch_review)
        print(f"  {dispatch_review.format()}")
        reviewer.receive(dispatch_review)

    print("\n[步骤 4] Reviewer 审查代码")
    review_msg = reviewer.act()
    if review_msg:
        channel.history.append(review_msg)
        print("  " + review_msg.content.replace("\n", "\n  "))
        orchestrator.receive(review_msg)  # 审查反馈交回 Orchestrator

    print("\n[步骤 5] Orchestrator 把代码派给 Tester 测试")
    dispatch_test = orchestrator.act()    # _new_from==Reviewer -> 派给 Tester
    if dispatch_test:
        channel.history.append(dispatch_test)
        print(f"  {dispatch_test.format()}")
        tester.receive(dispatch_test)

    print("\n[步骤 6] Tester 生成测试并运行")
    test_msg = tester.act()
    if test_msg:
        channel.history.append(test_msg)
        print("  " + test_msg.content.replace("\n", "\n  "))
        orchestrator.receive(test_msg)    # 测试结果交回 Orchestrator

    print("\n[步骤 7] Orchestrator 汇总最终报告")
    final_msg = orchestrator.act()        # _new_from==Tester -> 汇总
    if final_msg:
        channel.history.append(final_msg)
        print("\n" + final_msg.content)

    print(f"\n[消息历史] 演示 1 共记录消息数: {len(channel.history)}")
    print("  流程全程消息驱动，Orchestrator 据『最新收到来自谁』决定下一步派发对象。")


def demo_debate():
    """演示 2：正反方辩论'是否应该使用 AI'"""
    print_section("演示 2：辩论模式 - 是否应该使用 AI")
    print("规则: 正反双方各发言 3 轮，然后投票")
    print("-" * 70)

    llm = RuleBasedLLM(seed=7)
    pro_agent = Agent(
        name="ProAI",
        role_description="正方：支持广泛使用 AI",
        system_prompt="你是辩论正方，主张广泛使用 AI。任务含'辩论'时给出正方观点。",
        llm=llm,
    )
    con_agent = Agent(
        name="ConAI",
        role_description="反方：反对广泛使用 AI",
        system_prompt="你是辩论反方，反对广泛使用 AI。任务含'辩论'时给出反方观点。",
        llm=llm,
    )
    channel = CommunicationChannel()
    channel.register(pro_agent)
    channel.register(con_agent)
    chat = GroupChat(channel, max_rounds=20)

    result = chat.run_debate(pro_agent, con_agent,
                             topic="是否应该广泛使用 AI", rounds=3)

    print("\n[正方观点]")
    for i, p in enumerate(result["pro_points"], 1):
        print(f"  轮 {i}: {p}")

    print("\n[反方观点]")
    for i, p in enumerate(result["con_points"], 1):
        print(f"  轮 {i}: {p}")

    print(f"\n[投票结果] 正方 {result['votes']['pro']} 票 vs 反方 {result['votes']['con']} 票")
    print(f"[结论] {result['winner']}")
    print(f"[终止原因] {chat.termination_reason}")
    print(f"[消息总数] {len(channel.history)}")


def demo_group_chat_sequential():
    """演示 3：用 GroupChat.run_sequential 驱动一次精简流水线"""
    print_section("演示 3：GroupChat 顺序流水线（含轮数上限保护）")
    llm = RuleBasedLLM(seed=99)
    orch = OrchestratorAgent(llm, task="写一个排序函数并验证")
    coder = CoderAgent(llm)
    reviewer = ReviewerAgent(llm)
    channel = CommunicationChannel()
    for a in (orch, coder, reviewer):
        channel.register(a)
    chat = GroupChat(channel, max_rounds=6)
    initial = Message(role="user", content="写一个排序函数并验证",
                      sender="User", receiver="Orchestrator", msg_type="text")
    print(f"最大轮数上限: {chat.max_rounds}（防止无限循环）")
    last = chat.run_sequential(["Orchestrator", "Coder", "Reviewer"], initial)
    print(f"\n终止原因: {chat.termination_reason}")
    print(f"消息总数: {len(channel.history)}")
    if last:
        print(f"最后一条: {last.format()}")


def main():
    print("=" * 70)
    print("  多 Agent 协作系统 - 可运行代码演示")
    print("  本程序用纯 Python 标准库模拟多 Agent 框架（规则 LLM）")
    print("=" * 70)

    # 演示 1：三 Agent 协作
    demo_coder_reviewer_tester()

    # 演示 2：辩论模式
    demo_debate()

    # 演示 3：GroupChat 顺序流水线
    demo_group_chat_sequential()

    print("\n" + "=" * 70)
    print("  全部演示完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
