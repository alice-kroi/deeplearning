---
title: "多 Agent 协作系统"
module: "toolkit"
stage: "toolkit"
difficulty: "高级"
duration: "3-4小时"
prerequisites: ["Python 面向对象基础", "Agent 与 Tool Calling 概念", "Skill 开发基础"]
learning_objectives:
  - "理解单 Agent 的局限与多 Agent 协作动机，掌握中心化/去中心化/层级化/群聊四种拓扑"
  - "掌握消息传递、共享黑板、消息路由等通信机制与 ReAct/流水线/辩论等编排模式"
  - "能用纯 Python 实现一个简化版多 Agent 框架，包含消息总线、状态机与终止条件"
status: "未开始"
created_at: "2026-08-08"
---

# 多 Agent 协作系统

> 难度：高级 | 时长：3-4小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 区分中心化、去中心化、层级化、群聊四种协作拓扑，并说明各自适用场景
2. 描述 Agent 状态机、消息路由、终止条件与共识达成机制
3. 用纯 Python 实现一个包含 Orchestrator/Coder/Reviewer/Tester 的多 Agent 协作框架

## 前置知识

- Python 面向对象（类、继承、组合）
- Agent 基本概念（感知-决策-行动循环、Tool Calling）
- 了解 ReAct、Plan-and-Solve 等 Agent 范式
- Skill 开发基础（`04-Skill开发.md`）

---

## 一、概念讲解

单个 LLM Agent 虽然能完成不少任务，但在复杂工程场景下面临明显瓶颈：

- **上下文窗口限制**：一个 Agent 把需求分析、写代码、审查、测试全做了，prompt 越堆越长，关键信息被淹没。
- **角色冲突**：同一 Agent 既当"编码者"又当"审查者"，自我审查容易自我盲区。
- **难以并行**：单 Agent 是串行思考的，无法让多个视角同时推进。
- **错误难定位**：一个超长 Agent 链路出错时，难以判断是哪一步出了问题。

**多 Agent 协作系统** 通过把复杂任务拆解给多个专职 Agent，每个 Agent 只扮演一个角色、维护自己的上下文，再通过消息机制协同完成整体目标。这模拟了真实软件团队中"产品经理拆需求、开发写代码、测试写用例、评审提反馈"的分工模式。

### 1.1 协作拓扑

多 Agent 协作的连接方式（拓扑）决定了信息流方向和耦合度：

| 拓扑 | 结构 | 特点 | 典型场景 |
|------|------|------|---------|
| **中心化（Orchestrator）** | 一个中心 Agent 调度其余 | 控制清晰、易终止 | 流水线任务、任务分解 |
| **去中心化（P2P）** | Agent 两两直接对话 | 灵活、难收敛 | 头脑风暴、谈判 |
| **层级化（Manager-Worker）** | 多级树状派发 | 适合分层任务 | 大型项目分解 |
| **群聊（Group Chat）** | 所有 Agent 共享一条消息总线 | 信息透明、易爆炸 | 多角色讨论、辩论 |

**中心化拓扑示意**：

```
        ┌──────────────┐
        │ Orchestrator │
        └──────┬───────┘
     ┌─────────┼─────────┐
     ▼         ▼         ▼
 ┌──────┐ ┌──────┐ ┌──────┐
 │Coder │ │Tester│ │Review│
 └──────┘ └──────┘ └──────┘
```

**群聊拓扑示意**：

```
 ┌──────┐  broadcast  ┌──────┐
 │Coder │◄───────────►│Tester│
 └──┬───┘             └───▲──┘
    │                       │
    ▼  broadcast            │
 ┌──┴────┐      ┌────────────┴─┐
 │Reviewer◄────►│  Orchestrator│
 └───────┘      └──────────────┘
```

### 1.2 通信机制

Agent 之间交换信息的方式主要有四种：

1. **直接消息传递**：Agent A 发一条带接收方的 Message 给 Agent B。语义清晰、耦合高。
2. **共享黑板（Blackboard）**：所有 Agent 读写同一个共享内存区域，谁有新发现就写上去，其他人按需读取。松耦合、并发友好。
3. **消息队列**：Agent 往队列里投递消息，接收方按 FIFO 取。适合异步、削峰。
4. **事件驱动**：Agent 订阅感兴趣的事件类型，事件发生时被回调。解耦彻底但调试难。

本课 `.py` 用 **消息总线（CommunicationChannel）** 实现直接消息 + 广播两种方式，并保留历史记录便于回放调试。

### 1.3 角色分工

常见的 Agent 角色（每个角色对应一套 system prompt 与行为约束）：

| 角色 | 职责 | 输入 | 输出 |
|------|------|------|------|
| **Planner** | 把目标拆成可执行子任务 | 用户目标 | 任务清单 |
| **Orchestrator** | 调度任务、汇总结果 | 任务清单 + 各 Agent 输出 | 最终报告 |
| **Coder** | 生成代码实现 | 子任务描述 | 代码 |
| **Reviewer** | 审查代码给反馈 | 代码 | 修改建议 |
| **Tester** | 生成测试并验证 | 代码 | 测试用例 + 通过率 |
| **Researcher** | 检索资料补充上下文 | 问题 | 资料/结论 |

### 1.4 编排模式

把多个 Agent 串起来的"控制流"叫编排模式：

- **顺序流水线**：A→B→C→D，前一个输出是后一个输入。最简单、最可控。
- **并行 fan-out / fan-in**：一个任务拆成 N 个并行子任务，各自完成后汇总。适合无依赖的子任务。
- **ReAct 循环**：思考→行动→观察→再思考，直到完成或达到轮数上限。
- **辩论**：两方或多方针锋相对，最后投票或由裁判裁决。适合需要权衡的决策。
- **投票**：多个 Agent 各自给答案，多数表决。提升鲁棒性。

### 1.5 框架对比

主流多 Agent 框架的设计思想：

| 框架 | 核心思想 | 拓扑倾向 |
|------|---------|---------|
| **AutoGen** | 可对话的 Agent + GroupChat，通用对话编排 | 群聊 |
| **CAMEL** | Role-Playing 双 Agent 协同完成任务 | P2P 对话 |
| **CrewAI** | "Crew（团队）"概念，角色 + 任务 + 流程 | 层级化 |
| **LangGraph** | 把 Agent 流程建模为状态图（节点+边） | 图（任意拓扑） |
| **MetaGPT** | 模拟软件公司 SOP（PM/架构师/工程师） | 层级 SOP |

本课不依赖这些框架，而是用纯 Python 从零实现一个简化版，便于理解其内核。

### 1.6 实战：Coder + Reviewer + Tester 三 Agent

目标：给定"写一个排序函数并验证"，构建：
- Orchestrator 分解任务
- Coder 写出排序代码
- Reviewer 检查代码（规则：是否有边界处理、命名是否合理）
- Tester 生成测试用例并"运行"（模拟）
- Orchestrator 汇总最终报告

本课 `.py` 完整实现了这个流程，并额外实现了一个"辩论模式"演示。

---

## 二、核心机制

### 2.1 Agent 状态机

每个 Agent 在协作中处于某个状态，状态转移由消息驱动：

```
        ┌──────────┐  收到任务消息
        │  IDLE    │ ──────────────► ┌──────────┐
        └──────────┘                 │ THINKING │
              ▲                      └────┬─────┘
              │ 任务完成                   │ 决策完成
              │                           ▼
        ┌─────┴──────┐             ┌──────────┐
        │  DONE      │ ◄────────── │  ACTING  │ (调用 Tool/生成回复)
        └────────────┘  发送结果   └──────────┘
```

**状态定义**：
- `IDLE`：空闲，等待消息。
- `THINKING`：分析输入、决定下一步。
- `ACTING`：执行动作（生成代码/审查/测试）。
- `DONE`：本轮完成，回到 IDLE 等下一条消息。

**终止条件**（避免无限循环）：
1. Orchestrator 输出 `FINAL` 标记。
2. 达到最大轮数上限（如 10 轮）。
3. 连续 N 轮无新信息（早熟检测）。
4. 出现不可恢复错误。

### 2.2 消息路由

群聊中决定"谁下一个发言"是关键问题，常见策略：

- **轮询**：按固定顺序循环。
- **优先级**：高优先级 Agent 先发言。
- **相关性**：根据上一条消息内容路由给最相关的 Agent（本课用规则匹配）。
- **Orchestrator 指派**：中心 Agent 明确指定下一个发言者（本课主用）。

### 2.3 共识达成

当多个 Agent 给出不同结论时，需要共识机制：

- **多数投票**：N 个 Agent 中多数同意即通过。
- **裁判裁决**：指定一个 Agent（如 Orchestrator）做最终判断。
- **阈值通过**：审查通过率超过阈值（如 ≥ 80%）即通过。

本课辩论 demo 用"正反双方各 3 轮发言后投票"的简化共识机制。

### 2.4 避免无限循环

循环是多 Agent 系统最头疼的问题，典型表现是两个 Agent 互相说"请你修改"→"请你先说明"。防护手段：

- **硬性轮数上限**：超过 N 轮强制终止。
- **消息去重**：检测完全相同的消息重复出现。
- **进度检测**：连续 K 轮无状态变化则终止。
- **"break"指令**：允许任意 Agent 主动提议结束。

---

## 三、代码实现

配套文件：`05-多Agent协作系统.py`。用纯 Python 标准库实现一个最小多 Agent 框架，核心组件：

- **`Message`**：消息数据类（role/content/sender/receiver/timestamp）。
- **`RuleBasedLLM`**：规则匹配 + 模板生成的"LLM 大脑"模拟。
- **`Agent` 基类**：含 name/role_description/system_prompt，`receive(msg)` + `act()` 返回 Message。
- **`OrchestratorAgent`**：任务分解 + 分发 + 汇总。
- **`CoderAgent`**：按规则模板生成代码。
- **`ReviewerAgent`**：规则检查代码并给反馈。
- **`TesterAgent`**：生成测试用例并模拟运行。
- **`CommunicationChannel`**：消息总线，支持 broadcast / direct，保留历史。
- **`GroupChat`**：管理多 Agent 群聊，发言顺序 + 轮数限制 + 终止条件。

关键片段（消息总线）：

```python
class CommunicationChannel:
    def broadcast(self, msg: Message) -> None:
        # 所有 Agent 都收到
        self.history.append(msg)
        for agent in self.agents:
            if agent.name != msg.sender:
                agent.receive(msg)

    def direct(self, msg: Message) -> None:
        # 点对点：只有 receiver 收到
        self.history.append(msg)
        target = self._find(msg.receiver)
        if target:
            target.receive(msg)
```

关键片段（Orchestrator 编排）：

```python
def act(self) -> Message:
    # 1. 若还没分解任务 -> 输出子任务清单
    # 2. 依次派给 Coder / Reviewer / Tester
    # 3. 全部完成 -> 输出 FINAL 汇总报告
```

运行 `python 05-多Agent协作系统.py` 可看到完整消息流（含 sender/receiver/content）与最终汇总报告，以及辩论模式的投票结果。

---

## 四、可视化说明

**Coder+Reviewer+Tester 协作时序**：

```
用户任务: "写一个排序函数并验证"
   │
   ▼
Orchestrator ──分解──► [1.写排序函数, 2.审查代码, 3.生成测试]
   │
   ├─(派发1)──► Coder      ──► def sort_func(arr): ...
   │                              │
   │                              ▼ 代码
   ├─(派发2)──► Reviewer   ◄──────┘
   │                  │ 审查反馈
   │                  ▼
   ├─(派发3)──► Tester      ◄── 代码（含 Reviewer 修正）
   │                  │ 测试结果（通过率）
   │                  ▼
   └─────────► Orchestrator ──► FINAL 汇总报告
```

**辩论模式时序**：

```
议题: "是否应该广泛使用AI"
   │
   ▼
正方 Agent ──观点1──►  反方 Agent
                              │
                              ▼
反方 Agent ──反驳1──►  正方 Agent
   │
   ▼  (3 轮往返)
所有 Agent 投票 ──► 正方N票 / 反方M票 ──► 结论
```

---

## 五、常见问题与陷阱

1. **无限循环**：两个 Agent 互相推诿。解决：硬性轮数上限 + 进度检测 + break 指令。
2. **角色混乱**：Agent 既写代码又审查自己，失去分工价值。解决：严格 system prompt 约束角色边界，一个 Agent 一个职责。
3. **消息爆炸**：群聊中每条消息广播给所有人，上下文迅速膨胀。解决：限制每轮发言数、用摘要替代全量历史。
4. **上下文窗口溢出**：长对话累积超出模型上限。解决：滑动窗口 + 历史摘要 + 关键信息提取。
5. **早熟收敛**：第一轮就达成"共识"但其实是跟风，缺乏深入探讨。解决：强制多轮反驳 + 拓展思考时间。
6. **调试困难**：消息流交错，难定位哪条消息导致错误。解决：保留完整消息历史 + 每条消息带 trace_id，支持回放。
7. **死锁**：A 等 B 的输出，B 等 A 的输出。解决：超时机制 + Orchestrator 主动介入打破死锁。

---

## 六、实践练习

完成以下练习巩固所学内容（配套代码见 `05-多Agent协作系统.py`）：

1. **扩展角色**（🟢入门）：在现有框架基础上增加一个 `ResearcherAgent`，负责"检索"排序算法的参考资料（规则模拟），并把资料喂给 Coder。
2. **修改终止条件**（🟡进阶）：给 `GroupChat` 增加"早熟检测"——连续 2 轮无新信息即终止，观察对辩论 demo 输出的影响。
3. **实现并行 fan-out**（🔴高级）：让 Orchestrator 把一个任务拆成 3 个无依赖子任务，3 个 Worker Agent 并行处理（用 `concurrent.futures`），最后 fan-in 汇总。
4. **加入 LangGraph 风格状态图**（⚫专家）：把现有框架改造为显式的状态机（节点=Agent，边=消息路由），用邻接表描述拓扑，并支持条件分支（如 Reviewer 说"通过"则跳过 Tester）。

---

## 七、小结

本节核心要点：
- 多 Agent 协作通过角色分工 + 消息机制解决单 Agent 上下文爆炸、角色冲突、难并行问题。
- 四种拓扑：中心化（清晰可控）、去中心化（灵活）、层级化（分层任务）、群聊（多视角）。
- 通信机制：直接消息、共享黑板、消息队列、事件驱动；本课用消息总线实现前两者。
- 编排模式：流水线、fan-out/fan-in、ReAct、辩论、投票。
- 工程红线：必须设硬性轮数上限 + 进度检测 + 死锁超时，否则系统会陷入无限循环。

---

## 八、扩展阅读

- 🔗 **资源**：[AutoGen 文档](https://microsoft.github.io/autogen/) - 微软通用多 Agent 对话框架
- 🔗 **资源**：[CrewAI 文档](https://docs.crewai.com/) - 角色化团队协作框架
- 🔗 **资源**：[LangGraph 文档](https://langchain-ai.github.io/langgraph/) - 把 Agent 流程建模为状态图
- 📄 **论文**：[CAMEL: Communicative Agents for Mind Exploration](https://arxiv.org/abs/2303.17760) - Role-Playing 双 Agent 协同
- 📄 **论文**：[MetaGPT: Meta Programming for Multi-Agent Collaborative Framework](https://arxiv.org/abs/2308.00352) - 模拟软件公司 SOP
- 📄 **论文**：[Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442) - 25 个 Agent 模拟小镇
- ➡️ **相关**：[Skill 开发](./04-Skill开发.md) - 单个 Agent 的"思考流程"由 Skill 定义
