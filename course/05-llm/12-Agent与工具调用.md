---
title: "Agent与工具调用"
module: "llm"
stage: "advanced"
difficulty: "专家"
duration: "4小时"
prerequisites: ["RAG进阶", "大语言模型", "Transformer解码", "强化学习基础", "提示工程基础"]
learning_objectives:
  - "理解 Agent 的感知-决策-行动循环，LLM 作为推理引擎的本质"
  - "掌握 ReAct / Function Calling / Toolformer 的工具调用机制与格式标准"
  - "熟悉规划（Plan-and-Solve / ToT / ReWOO）与反思（Reflexion）算法"
  - "了解多智能体协作（AutoGen / CAMEL）与 MCP 协议"
  - "掌握 Agent 记忆系统（短期 / 长期 / 经验回放）的设计"
  - "能用 AgentBench / 轨迹评估指标量化 Agent 性能"
status: "未开始"
created_at: "2026-08-08"
---

# Agent与工具调用

> 难度：专家 | 时长：4小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 解释 LLM Agent 的核心循环，区分 ReAct、Plan-and-Execute、Reflexion 三大范式
2. 设计符合 OpenAI / Anthropic Function Calling 规范的工具 schema 与解析逻辑
3. 实现带规划、反思、记忆的完整 Agent，并处理工具调用失败与重试
4. 在多智能体场景中编排角色分工与消息传递
5. 评估 Agent 的工具选择准确率、轨迹合理性、最终任务完成率

## 前置知识

- 大语言模型与 prompt 工程
- RAG 与向量检索
- 强化学习 MDP 基础（状态、动作、奖励）
- JSON Schema 基础
- 图搜索（BFS / DFS）概念

---

## 一、概念讲解

**LLM Agent（智能体）** 把大模型从"被动回答"升级为"主动完成任务"——它能感知环境（用户输入 + 工具返回），自主决策下一步动作（思考 / 调用工具 / 终止），并基于观察修正行动。本质上，Agent 是一个以 LLM 为策略函数 $\pi_\theta(a | s)$ 的离散动作空间决策系统。

### 1.1 Agent 核心循环

Agent 的标准运行循环可抽象为：

```
┌──────────────────────────────────────────┐
│ 1. 感知 (Perception)                     │
│    接收用户输入 / 工具返回 / 环境状态       │
├──────────────────────────────────────────┤
│ 2. 思考 (Reasoning)                      │
│    LLM 基于历史轨迹思考下一步             │
│    输出：Thought + Action                │
├──────────────────────────────────────────┤
│ 3. 行动 (Action)                         │
│    调用工具 / 修改环境 / 调用 LLM 生成    │
├──────────────────────────────────────────┤
│ 4. 观察 (Observation)                    │
│    获取行动结果，写回记忆                 │
├──────────────────────────────────────────┤
│ 5. 判断终止 / 继续                        │
└──────────────────────────────────────────┘
```

**Agent 的三要素**（Lilian Weng 综述）：

1. **规划 (Planning)**：分解任务、子目标设定
2. **记忆 (Memory)**：短期（上下文窗口）+ 长期（外部存储）
3. **工具使用 (Tool Use)**：调用搜索、计算器、API、代码执行

**与传统 RL Agent 的区别**：
- 传统 RL Agent 用神经网络拟合策略，需要大量训练样本
- LLM Agent 把 LLM 直接当策略（zero/few-shot），用 prompt 编码状态
- "训练" = 上下文学习 / 少量微调，无需 RL 的大规模交互

### 1.2 ReAct：Reasoning + Acting

ReAct（Yao et al. 2022）是 Agent 的奠基范式，让 LLM 在每步交替输出 **Thought**（推理）与 **Action**（动作）：

```
Question: 北京和上海的人口差是多少？
Thought 1: 我需要查北京和上海的人口
Action 1: Search["北京 人口"]
Observation 1: 约 2189 万 (2023)
Thought 2: 现在查上海
Action 2: Search["上海 人口"]
Observation 2: 约 2487 万 (2023)
Thought 3: 计算差值 2487 - 2189 = 298
Action 3: Finish["约 298 万"]
```

**为什么有效**：
- Thought 让模型"显式思考"，减少 token 上的链式错误
- Observation 提供环境反馈，纠正幻觉
- 比纯"先规划再执行"更灵活，能边做边调

**Prompt 模板**（ReAct 原始格式）：

```
Answer the question using these tools: {tool_descriptions}
Use this format:
Question: <input>
Thought 1: <reasoning>
Action 1: <tool_name>[<args>]
Observation 1: <result>
...
Thought N: <final reasoning>
Action N: Finish[<answer>]

Begin!
Question: {question}
```

### 1.3 Function Calling：结构化工具调用

ReAct 用自由文本格式（如 `Action: Search["..."]`），需要正则解析，易错且脆弱。**Function Calling** 让 LLM 直接输出结构化 JSON，由运行时调用对应函数。

**OpenAI Function Calling 协议**：

```json
// 1. 在请求中声明可用工具
{
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "查询某城市天气",
        "parameters": {
          "type": "object",
          "properties": {
            "city": {"type": "string", "description": "城市名"},
            "date": {"type": "string", "format": "date"}
          },
          "required": ["city"]
        }
      }
    }
  ],
  "tool_choice": "auto"
}

// 2. 模型响应中选择调用工具
{
  "role": "assistant",
  "tool_calls": [
    {
      "id": "call_abc",
      "type": "function",
      "function": {
        "name": "get_weather",
        "arguments": "{\"city\":\"北京\",\"date\":\"2026-08-08\"}"
      }
    }
  ]
}

// 3. 运行时执行后回填
{
  "role": "tool",
  "tool_call_id": "call_abc",
  "content": "{\"temp\":25,\"condition\":\"晴\"}"
}
```

**Anthropic Tool Use** 与 OpenAI 类似，但用 `tool_use` / `tool_result` 内容块结构，支持并行工具调用与流式输出。

**关键设计**：
- **JSON Schema** 描述参数，模型在训练时学会遵守
- `tool_choice` 控制：`auto` / `required` / 指定函数 / `none`
- `parallel_tool_calls`：让模型一次输出多个工具调用（适合独立子任务）

**为何优于 ReAct 文本**：
- 训练时已学会结构化输出（OpenAI / Anthropic / Qwen 等都做了专门微调）
- 解析无歧义，无需正则
- 工具 schema 可复用，便于自动生成 API 文档

### 1.4 Toolformer：让模型自学使用工具

Toolformer（Schick et al. 2023）让 LLM 在预训练阶段就学会"何时调用工具"。流程：

1. 在文本中候选插入工具调用位置
2. 让模型调用 API 拿到结果
3. 用困惑度比较"有 API 结果"与"无 API 结果"的语言模型似然
4. 仅保留降低困惑度的调用作为训练数据
5. 微调模型预测 `<API>工具名(args)<RESP>结果</RESP></API>` 这种特殊 token

效果：模型能自主在合适位置触发工具调用，无需 prompt 引导。

### 1.5 规划 (Planning)

**1. Plan-and-Solve (Wang et al. 2023)**
- 先让 LLM 把任务分解为子任务列表，再依次执行
- 解决 CoT 中"中间步骤规划不足"的问题

```
Plan:
1. 查北京人口
2. 查上海人口
3. 计算差值
4. 输出答案
```

**2. Tree of Thoughts (ToT, Yao et al. 2023)**
- 把推理视为搜索树，每个节点是一个"思考状态"
- 评估每个状态，用 BFS / DFS 探索
- 状态可回溯（与 ReAct 单线推进不同）

**3. ReWOO (Reasoning WithOut Observation, Xu et al. 2023)**
- 一次性生成完整计划 + 工具调用占位符（如 `#E1 = Search["北京人口"]`）
- 工具并行执行
- 最后用所有结果一次性合成答案
- 优势：减少上下文 token、工具并行、降低错误传播

**4. LATS (Language Agent Tree Search, Zhou et al. 2023)**
- 把 MCTS 思想引入 Agent：选择 → 扩展 → 评估 → 回溯
- 用 LLM 自评 + 外部奖励作为价值函数
- 适合需要回溯的复杂任务（如 WebArena）

### 1.6 反思 (Reflection)

**Reflexion（Shinn et al. 2023）**：Agent 失败后生成自然语言反思，加入下一轮上下文：

```
Trial 1:
  [Action chain ... ] → 失败
  Reflection: "我应该先检查变量是否为 None，再调用 .split()"
Trial 2:
  [带上反思的 prompt] → 成功
```

**Self-Refine（Madaan et al. 2023）**：模型先生成答案，再生成反馈，再根据反馈改进，循环 K 次。

**关键差异**：
- Reflexion：跨 episode 的反思积累（多轮试错）
- Self-Refine：单 episode 内的迭代精炼

### 1.7 多智能体 (Multi-Agent)

**协作模式**：
1. **角色分工**：Planner / Researcher / Coder / Reviewer
2. **辩论 (Debate)**：多 Agent 对同一问题各持立场，相互质疑
3. **层级 (Hierarchical)**：Manager Agent 派任务给 Worker Agent
4. **流水线 (Pipeline)**：Agent A 的输出是 Agent B 的输入

**框架**：
- **AutoGen（Microsoft）**：通过 `ConversableAgent` 对话，支持群聊（GroupChat）
- **CAMEL**：User Agent 与 Assistant Agent 角色扮演，自动协作
- **MetaGPT**：模拟软件公司 SOP（产品经理 → 架构师 → 工程师 → QA）
- **CrewAI**：基于角色的轻量级多 Agent 编排

**何时需要多 Agent**：
- 单 Agent 上下文窗口不够装下所有信息
- 不同子任务需要不同专长（不同 prompt / 不同模型）
- 需要交叉验证（辩论降低单点错误）

### 1.8 记忆系统

**1. 短期记忆 (Short-term)**
- 即上下文窗口：完整轨迹（Thought-Action-Observation 序列）
- 受 token 上限约束；过长会"中段遗忘"
- 管理：滑动窗口、摘要压缩、关键事件提取

**2. 长期记忆 (Long-term)**
- 向量数据库存储过往 episode / 反思 / 经验
- 检索：用当前状态作为 query，召回相关历史
- 代表：Generative Agents（Park et al. 2023）的"反思 + 检索"双层记忆

**3. 经验回放 (Experience Replay)**
- 把成功轨迹作为 few-shot 示例存入记忆
- 后续类似任务检索成功案例作为参考
- Voyager（Wang et al. 2023，Minecraft Agent）的"技能库"

**4. 工作记忆管理策略**
- 摘要压缩：当上下文超过阈值，让 LLM 把旧部分总结成短文
- LRU 删除：直接丢弃最旧的观察（粗糙但有效）
- 重要度评分：LLM 给每条记忆打分，按分值保留

### 1.9 MCP (Model Context Protocol)

**MCP（Anthropic 2024）** 是开放协议，标准化 LLM 应用与外部工具 / 数据源的接入。

**架构**：

```
┌─────────────┐      JSON-RPC      ┌──────────────┐
│  MCP Client │ ←────────────────→ │  MCP Server  │
│  (LLM App)  │                     │  (Tool/Data) │
└─────────────┘                     └──────────────┘
```

**核心能力**：
- **Tools**：可调用函数（如 `query_database`）
- **Resources**：可读取数据（如文件、URL）
- **Prompts**：可复用的 prompt 模板

**为何重要**：
- 解决"每家厂商自定义 Function Calling 格式"的碎片化
- 工具一次实现，多客户端复用（Claude Desktop / Cursor / Continue 都支持）
- 类比 USB-C：统一的接入层

### 1.10 Agent 类型谱系

| 类型 | 代表 | 特点 | 适合 |
|------|------|------|------|
| ReAct | Yao 2022 | 思考-行动交替 | 通用 QA |
| Plan-and-Execute | BabyAGI | 先规划后执行 | 多步任务 |
| Reflexion | Shinn 2023 | 失败反思 | 调试、复杂任务 |
| ReWOO | Xu 2023 | 计划+并行 | 工具并行 |
| LATS | Zhou 2023 | MCTS 搜索 | 需回溯任务 |
| AutoGPT | Significant Gravitas | 自主循环 | 开放任务（不稳定） |
| Voyager | Wang 2023 | 技能库 + 程序 | 长期任务 |

---

## 二、数学原理

### 2.1 Agent 作为 MDP

把 Agent 形式化为 MDP $(\mathcal{S}, \mathcal{A}, T, R, \gamma)$：

- 状态 $s_t$：包含原始问题 $q$、历史轨迹 $(a_1, o_1, \dots, a_{t-1}, o_{t-1})$、记忆 $M$
- 动作 $a_t \in \mathcal{A}$：工具调用 / 生成文本 / 终止
- 转移 $T(s_{t+1} | s_t, a_t)$：由环境（工具执行 + LLM 内部状态变化）决定
- 奖励 $R(s_t, a_t)$：稀疏，通常只有终止时给出（任务完成 = 1）
- 折扣 $\gamma$：长任务折扣

LLM 作为策略：

$$
a_t \sim \pi_\theta(a_t | s_t) = \text{LLM}_\theta(\text{prompt}(s_t))
$$

### 2.2 ReAct 的概率分解

设第 $t$ 步生成 Thought $h_t$ 与 Action $a_t$：

$$
P(h_t, a_t | s_t) = P_\theta(h_t | s_t) \cdot P_\theta(a_t | s_t, h_t)
$$

ReAct 用自回归 LLM 一次性生成"Thought: ... Action: ..."，可视为上述两步联合分布的近似。Thought 起到"内部计算"作用，类似隐变量。

### 2.3 Function Calling 的约束生成

设工具集合 $\mathcal{T} = \{T_1, \dots, T_K\}$，每个工具 $T_k$ 有参数 schema $\mathcal{S}_k$。LLM 输出动作分布：

$$
P(a_t = (T_k, \text{args}) | s_t) = P_\theta(T_k | s_t) \cdot P_\theta(\text{args} | s_t, T_k)
$$

约束：
- $\text{args}$ 必须满足 $\mathcal{S}_k$ 的 JSON Schema（类型、必填、范围）
- 模型在训练时用 schema-conditioned SFT 学会该约束

### 2.4 ToT 的状态评估与搜索

ToT 把推理建模为搜索树，状态 $s$ 的价值 $V(s)$ 由 LLM 评估：

$$
V(s) = \text{LLM}_\phi(\text{prompt}(\text{"评估状态"} s))
$$

可用"打分（1-10）"或"两两比较"。

**BFS**：每层保留 Top-B 状态（按 $V$ 排序），扩展 $N$ 个候选。
**DFS**：深度优先，遇到剪枝阈值（$V < \tau$）回溯。

搜索复杂度：
- BFS：$O(B^D)$，$B$ 为分支宽度，$D$ 为深度
- DFS：$O(B \cdot D)$（带剪枝）

### 2.5 Reflexion 的更新规则

设第 $i$ 次 episode 的反思为 $r_i$，下一轮的策略：

$$
\pi_\theta^{(i+1)}(a | s) = \text{LLM}_\theta(\text{prompt}(s, r_1, \dots, r_i))
$$

反思累积形成"经验记忆"。本质是用文本作为"参数外记忆"模拟策略更新，避免显式梯度。

### 2.6 LATS 的 MCTS 更新

LATS 借鉴 MCTS：
1. **选择 (Selection)**：用 UCB 公式选节点
$$
\text{UCB}(s) = Q(s) + c \sqrt{\frac{\ln N_{\text{parent}}}{N_s}}
$$
2. **扩展 (Expansion)**：LLM 生成 $N$ 个候选动作，扩展子节点
3. **评估 (Evaluation)**：LLM 自评 + 环境奖励 + 折扣
4. **回传 (Backpropagation)**：把评估值沿路径更新到根

### 2.7 LLM 作为策略的样本复杂度

LLM Agent 的"训练"主要是 in-context learning，样本复杂度（episode 数）极低，但单次推理成本高（长 prompt + 多步）。形式化：

$$
\text{Cost} \approx N_{\text{episodes}} \cdot T_{\text{avg\_steps}} \cdot C_{\text{token}}
$$

与 RL 相比：RL 需百万级样本，LLM Agent 通常 1-10 次试错即可（借助反思）。

### 2.8 工具调用的损失函数

SFT 阶段训练 Function Calling：

$$
\mathcal{L}_{\text{tool}} = -\sum_t \log P_\theta(a_t | s_{<t}) \cdot \mathbb{1}[\text{valid}(a_t)]
$$

- 只在工具调用 token 上计算损失（mask 其他 token）
- $\text{valid}$：参数符合 schema

可加 RL 微调（用任务完成率作为奖励），代表：ToolRL、Reinforced Tool Learning。

---

## 三、代码实现

### 3.1 ReAct Agent

```python
import re
from typing import List, Callable, Dict

REACT_TEMPLATE = """你是一个能调用工具解决问题的 Agent。可用工具：
{tools}

请按以下格式回答：
Question: {question}
Thought 1: <你的推理>
Action 1: <工具名>[<参数>]
Observation 1: <工具返回>
...
Thought N: <总结>
Action N: Finish[<最终答案>]

开始！
Question: {question}
"""

class ReActAgent:
    """ReAct 风格 Agent：解析 Thought/Action/Observation 交替输出"""
    ACTION_PATTERN = re.compile(r"Action \d+:\s*(\w+)\[(.*?)\]")

    def __init__(self, llm_generate: Callable, tools: Dict[str, Callable], max_steps=8):
        self.llm = llm_generate
        self.tools = tools
        self.max_steps = max_steps

    def run(self, question: str) -> str:
        tool_desc = "\n".join(f"- {name}: {fn.__doc__}" for name, fn in self.tools.items())
        prompt = REACT_TEMPLATE.format(tools=tool_desc, question=question)
        history = ""
        for step in range(1, self.max_steps + 1):
            # 1. 让 LLM 生成下一步
            output = self.llm(prompt + history, stop=["Observation"])  # 在 Observation 前截断
            # 2. 解析 Action
            match = self.ACTION_PATTERN.search(output)
            if not match:
                history += output + "\n"
                continue
            tool_name, args_str = match.group(1), match.group(2)
            # 3. 执行或终止
            if tool_name == "Finish":
                return args_str
            tool = self.tools.get(tool_name)
            if tool is None:
                obs = f"未知工具：{tool_name}"
            else:
                try:
                    args = eval(f"({args_str},)") if args_str else ()
                    obs = str(tool(*args))
                except Exception as e:
                    obs = f"调用失败：{e}"
            # 4. 拼接 Observation，进入下一步
            history += output + f"\nObservation {step}: {obs}\n"
        return "达到最大步数，未完成"

# 工具定义
def search(q: str) -> str:
    """搜索网页，返回摘要"""
    return f"搜索结果：{q} 的相关信息..."

def calc(expr: str) -> str:
    """计算数学表达式"""
    try:
        return str(eval(expr))
    except Exception as e:
        return f"计算错误：{e}"

agent = ReActAgent(llm_generate=lambda p, **kw: mock_llm(p), tools={"Search": search, "Calc": calc})
```

### 3.2 OpenAI Function Calling 风格

```python
import json
from typing import Any, Callable

class FunctionCallingAgent:
    """基于 OpenAI Function Calling 协议的 Agent"""
    def __init__(self, client, model: str, tools: List[Dict], tool_map: Dict[str, Callable]):
        self.client = client
        self.model = model
        self.tools = tools
        self.tool_map = tool_map

    def run(self, user_message: str, max_turns=6) -> str:
        messages = [
            {"role": "system", "content": "你是严谨的助手，按需调用工具完成任务。"},
            {"role": "user", "content": user_message}
        ]
        for _ in range(max_turns):
            resp = self.client.chat.completions.create(
                model=self.model, messages=messages,
                tools=self.tools, tool_choice="auto"
            )
            msg = resp.choices[0].message
            messages.append(msg)
            if not msg.tool_calls:
                return msg.content
            # 并行执行所有工具调用
            for call in msg.tool_calls:
                fn = self.tool_map[call.function.name]
                args = json.loads(call.function.arguments)
                try:
                    result = fn(**args)
                except Exception as e:
                    result = {"error": str(e)}
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result, ensure_ascii=False)
                })
        return "达到最大轮数"
```

### 3.3 Plan-and-Execute / ReWOO

```python
def rewoo_planner(question: str, llm, tools_desc: str) -> str:
    """ReWOO：一次性生成完整计划，工具并行执行，最后合成"""
    plan_prompt = f"""请为以下问题生成计划，用占位符表示工具调用结果：
问题: {question}
可用工具: {tools_desc}

格式:
Plan: <自然语言计划>
#E1 = Tool1[args]
#E2 = Tool2[#E1]  # 可引用前面的结果
...
#EN = ...
"""
    return llm(plan_prompt)

def rewoo_executor(plan: str, tools: Dict[str, Callable], llm):
    """按依赖顺序执行工具调用，存储中间结果 #E1, #E2, ..."""
    import re
    evidences = {}
    lines = plan.strip().split("\n")
    for line in lines:
        m = re.match(r"#E(\d+)\s*=\s*(\w+)\[(.*?)\]", line)
        if not m:
            continue
        eid, tool_name, args = m.group(1), m.group(2), m.group(3)
        # 替换引用 #Ek 为实际值
        for k, v in evidences.items():
            args = args.replace(f"#E{k}", str(v))
        # 调用工具
        result = tools[tool_name](args) if args else tools[tool_name]()
        evidences[eid] = result
    # 合成最终答案
    synthesis = f"原始问题:\n{plan}\n\n证据:\n"
    synthesis += "\n".join(f"#E{k}: {v}" for k, v in evidences.items())
    return llm(f"{synthesis}\n\n请基于以上证据给出最终答案：")
```

### 3.4 Reflexion

```python
class ReflexionAgent:
    """失败反思 Agent：跨 episode 累积经验"""
    def __init__(self, llm, tools, max_episodes=3, max_steps=6):
        self.llm = llm
        self.tools = tools
        self.max_episodes = max_episodes
        self.max_steps = max_steps
        self.reflections = []  # 累积反思

    def run(self, question: str, evaluator: Callable[[str], bool]) -> str:
        for ep in range(self.max_episodes):
            # 把累积反思加入 prompt
            reflection_text = "\n".join(f"- {r}" for r in self.reflections)
            prompt = self._build_prompt(question, reflection_text)
            # 单次尝试
            answer, trajectory = self._execute_once(prompt, question)
            if evaluator(answer):
                return answer
            # 失败则生成反思
            reflection = self._reflect(question, trajectory, answer)
            self.reflections.append(reflection)
        return answer

    def _execute_once(self, prompt, question):
        # 复用 ReActAgent 逻辑（省略）
        ...

    def _reflect(self, question, trajectory, answer) -> str:
        reflect_prompt = f"""你刚完成任务但失败了。请反思：
问题: {question}
轨迹: {trajectory}
最终答案: {answer}
请用 2-3 句话总结失败原因与改进策略："""
        return self.llm(reflect_prompt)
```

### 3.5 长期记忆

```python
class LongTermMemory:
    """向量数据库存储 episode 与反思"""
    def __init__(self, embed_fn, vector_db):
        self.embed = embed_fn
        self.db = vector_db

    def add(self, text: str, metadata: dict):
        emb = self.embed(text)
        self.db.add(emb, payload={"text": text, **metadata})

    def retrieve(self, query: str, topk=3):
        q_emb = self.embed(query)
        results = self.db.search(q_emb, topk=topk)
        return [r.payload["text"] for r in results]

class AgentWithMemory:
    def __init__(self, llm, tools, memory: LongTermMemory):
        self.llm = llm
        self.tools = tools
        self.memory = memory

    def run(self, question: str) -> str:
        # 检索相关历史
        history = self.memory.retrieve(question, topk=3)
        prompt = f"参考历史经验:\n{history}\n\n当前任务: {question}"
        # 执行 ReAct ...
        answer = self._react(prompt, question)
        # 存入记忆
        self.memory.add(f"Q: {question}\nA: {answer}", {"type": "episode"})
        return answer
```

### 3.6 多智能体（AutoGen 风格）

```python
class ConversableAgent:
    def __init__(self, name, role, llm):
        self.name = name
        self.role = role
        self.llm = llm

    def reply(self, history: str) -> str:
        prompt = f"你是{self.name}，职责：{self.role}\n对话历史:\n{history}\n你的回复："
        return self.llm(prompt)

class GroupChat:
    """群聊式多 Agent 协作"""
    def __init__(self, agents: List[ConversableAgent], max_rounds=6):
        self.agents = agents
        self.max_rounds = max_rounds

    def run(self, task: str) -> str:
        history = f"任务: {task}\n"
        for r in range(self.max_rounds):
            speaker = self.agents[r % len(self.agents)]
            msg = speaker.reply(history)
            history += f"{speaker.name}: {msg}\n"
            if "FINAL:" in msg:
                return msg.replace("FINAL:", "").strip()
        return history
```

### 3.7 Agent 评估指标

```python
def tool_selection_accuracy(predicted_tools, ground_truth_tools):
    """工具选择准确率"""
    correct = sum(1 for t in predicted_tools if t in ground_truth_tools)
    return correct / max(len(ground_truth_tools), 1)

def trajectory_efficiency(trajectory, optimal_length):
    """轨迹效率：最优长度 / 实际长度"""
    return optimal_length / max(len(trajectory), 1)

def task_success_rate(answer, expected):
    """任务完成率（依任务定义）"""
    return 1.0 if is_match(answer, expected) else 0.0
```

---

## 四、可视化说明

### 4.1 ReAct 循环

```
        ┌────────────────┐
        │  User Question │
        └────────┬───────┘
                 ▼
   ┌──────────────────────────┐
   │  LLM(prompt + history)   │
   └─────────┬─────────┬──────┘
             │         │
        Thought       Action
             │         │
             │         ▼
             │    ┌─────────┐
             │    │ Tool    │
             │    │ Execute │
             │    └────┬────┘
             │         │
             │     Observation
             │         │
             ▼         ▼
        ┌─────────────────┐
        │  Append to hist │
        └────────┬────────┘
                 ▼
        ┌────────────┐
        │ Finish?    │
        └─┬──────┬───┘
          是│    否│
            ▼      └──→ (循环)
        Output
```

### 4.2 ReWOO vs ReAct

```
【ReAct 串行】              【ReWOO 并行】
                            
Thought1 → Action1 → Obs1   Plan: #E1=Tool1[q]
Thought2 → Action2 → Obs2         #E2=Tool2[q]
Thought3 → Action3 → Obs3         #E3=Tool3[#E1]
...                          ┌────┴────┐
                             ▼         ▼
                         执行#E1     执行#E2 (并行)
                         执行#E3 (依赖#E1)
                             ▼
                          LLM 合成答案
```

### 4.3 ToT 搜索树

```
                    [根状态 s0]
                   /     |     \
              扩展1   扩展2   扩展3
              V=8      V=6    V=3 (剪枝)
              / \       |
            s1   s2    s3
           V=7  V=9    V=4
                |
               s4 V=10 ← 最优解
```

### 4.4 Reflexion 跨 Episode 学习

```
Episode 1: 失败 → 生成反思 r1
Episode 2: (prompt + r1) → 失败 → r2
Episode 3: (prompt + r1 + r2) → 成功 ✓

反思累积形成"经验记忆"，类似策略网络的"梯度更新"
```

### 4.5 多智能体协作（AutoGen 群聊）

```
        ┌──────────┐
        │  User    │
        └────┬─────┘
             ▼
   ┌───────────────────────┐
   │  GroupChat Manager   │
   └─┬──────┬──────┬──────┘
     ▼      ▼      ▼
  Planner Coder  Reviewer
     │      │      │
     └──────┼──────┘
            ▼
        最终答案
```

---

## 五、常见问题与陷阱

1. **Agent 陷入循环**：模型反复调用同一工具或生成相同 Thought。**对策**：设置最大步数；在 prompt 中加入"避免重复"提示；检测重复 Action 提前终止。

2. **工具描述不清导致误选**：`"search: 搜索"` 太模糊，模型不知何时用。**对策**：详细描述何时用、参数含义、返回格式；提供 few-shot 示例。

3. **JSON 解析失败**：模型输出 JSON 字符串语法错误（缺引号、尾逗号）。**对策**：用 JSON mode（强制 JSON 输出）；容错解析（json5、jsonrepair）；失败时让模型自我修正。

4. **工具调用参数幻觉**：模型编造不存在的参数值（如假的城市名）。**对策**：参数校验 + 失败重试；让模型先查必要信息再调用。

5. **上下文爆炸**：长任务中 Observation 越积越多，超出 token 上限。**对策**：摘要压缩旧 Observation；只保留关键事件；用长期记忆外存。

6. **规划-执行脱节**：Plan 阶段生成的子任务在执行时发现不可行，但不重新规划。**对策**：允许执行失败后回退到 Planner；ReWOO 加 fallback 检测。

7. **反思变成"借口"**：反思文本泛泛（"下次注意"），无实质改进。**对策**：在反思 prompt 中要求"具体到下一步动作的修改"；评估反思质量。

8. **多 Agent 串话**：群聊中 Agent 互相打断、主题漂移。**对策**：明确发言顺序；Manager 控制发言权；限制每轮发言长度。

9. **MCP Server 安全风险**：恶意 Server 可读取本地文件、执行代码。**对策**：沙箱运行；权限白名单；用户确认敏感操作。

10. **过度依赖 Agent**：简单问题也走多步循环，延迟与成本上升。**对策**：先判断复杂度，简单问题直接答；缓存常见任务轨迹。

---

## 六、实践练习

1. **ReAct Agent 实现**（🟢入门）：用本地 LLM 或 OpenAI API 实现 ReAct Agent，配备 Search / Calc 两个工具，解决 3 个多步推理问题，记录 Thought-Action-Observation 轨迹。

2. **Function Calling 与并行工具**（🟡进阶）：用 OpenAI / Qwen Function Calling 协议实现 Agent，支持 `parallel_tool_calls`；对比 ReAct 文本解析与结构化调用的稳定性。

3. **Reflexion + 长期记忆**（🔴高级）：实现 Reflexion Agent，把反思与成功轨迹存入向量数据库；在 HotpotQA 或自建任务集上对比"有反思 vs 无反思"的成功率提升。

4. **多智能体协作 + LATS 搜索**（⚫专家）：用 AutoGen 或自实现多 Agent 编排（Planner + Coder + Reviewer）；对失败任务用 LATS 风格的树搜索回溯，评估在 WebArena / SWE-bench-lite 上的完成率。

---

## 七、小结

本节核心要点：
- Agent = LLM 作为策略的 MDP，核心循环为 **感知 → 思考 → 行动 → 观察 → 终止判断**
- **ReAct** 是基础范式（Thought/Action/Observation），**Function Calling** 是结构化升级
- **规划**（Plan-and-Solve / ToT / ReWOO / LATS）解决长任务分解与搜索
- **反思**（Reflexion / Self-Refine）让 Agent 用文本经验模拟策略更新
- **记忆系统**：短期用上下文窗口，长期用向量库，经验可作 few-shot 示例
- **多智能体**通过角色分工与辩论降低单点错误，**MCP** 标准化工具接入
- Agent 评估关注工具选择准确率、轨迹效率、任务完成率三维度

---

## 八、扩展阅读

- 📄 **论文**：[ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) - Yao et al. 2022
- 📄 **论文**：[Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761) - Schick et al. 2023
- 📄 **论文**：[Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601) - Yao et al. 2023
- 📄 **论文**：[Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366) - Shinn et al. 2023
- 📄 **论文**：[ReWOO: Decoupling Reasoning from Planning for Retrieval-Augmented LLMs](https://arxiv.org/abs/2305.18323) - Xu et al. 2023
- 📄 **论文**：[Plan-and-Solve Prompting](https://arxiv.org/abs/2305.04091) - Wang et al. 2023
- 📄 **论文**：[LATS: Language Agent Tree Search](https://arxiv.org/abs/2310.04406) - Zhou et al. 2023
- 📄 **论文**：[Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442) - Park et al. 2023
- 📄 **论文**：[Voyager: An Open-Ended Embodied Agent with LLMs](https://arxiv.org/abs/2305.16291) - Wang et al. 2023
- 📄 **论文**：[Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651) - Madaan et al. 2023
- 📄 **论文**：[AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation](https://arxiv.org/abs/2308.08155) - Wu et al. 2023
- 📄 **论文**：[CAMEL: Communicative Agents for Mind Exploration](https://arxiv.org/abs/2303.17760) - Li et al. 2023
- 📄 **基准**：[AgentBench](https://arxiv.org/abs/2308.03688) / [WebArena](https://arxiv.org/abs/2307.13854) / [SWE-bench](https://arxiv.org/abs/2310.06770)
- 📄 **协议**：[Model Context Protocol (MCP)](https://modelcontextprotocol.io/) - Anthropic 2024
- 🔗 **博客**：[LLM Powered Autonomous Agents (Lilian Weng)](https://lilianweng.github.io/posts/2023-06-23-agent/) - 经典综述
- ➡️ **下一节**：[提示工程进阶](./13-提示工程进阶.md)
