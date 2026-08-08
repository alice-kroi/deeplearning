---
title: "Skill 开发"
module: "toolkit"
stage: "toolkit"
difficulty: "进阶"
duration: "2-3小时"
prerequisites: ["Python 基础", "Markdown 与 YAML 基础", "了解 LLM 与 Agent 概念"]
learning_objectives:
  - "理解 Skill 的概念、结构与触发机制，能区分 Skill 与 Plugin/MCP 的差异"
  - "掌握 SKILL.md 的 frontmatter 字段与正文组织规范，编写符合单一职责原则的 Skill"
  - "能用代码实现 Skill 的扫描加载、格式校验、脚手架生成与基于关键词/TF-IDF 的匹配"
status: "未开始"
created_at: "2026-08-08"
---

# Skill 开发

> 难度：进阶 | 时长：2-3小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 解释 Skill 的目录结构、frontmatter 字段与 description 匹配机制
2. 编写一个结构完整、触发条件清晰、示例丰富的 SKILL.md
3. 使用 Python 实现 Skill 的加载、校验、脚手架生成与匹配打分

## 前置知识

- Python 3.8+ 基础语法与文件/目录操作
- Markdown 与 YAML frontmatter 基本语法
- 了解 LLM Agent、Tool Calling、Prompt 工程概念
- 了解 TF-IDF 等基础文本匹配思想（本课会从零实现简化版）

---

## 一、概念讲解

**Skill（技能）** 是 Trae 等 AI IDE 中的「自定义能力扩展」单元：一段以 `SKILL.md` 为核心的结构化描述，告诉 AI 助手「我擅长做什么 + 什么时候该用我 + 怎么做」。当用户的请求与某个 Skill 的 `description` 匹配时，IDE 会把该 Skill 的正文注入到 AI 的上下文，使其按 Skill 定义的方式执行。

可以把 Skill 理解为「为 AI 写的 SOP（标准作业流程）」：它不是可执行代码，而是一份自然语言说明书，让 AI 在特定场景下有据可依、行为可控。

### 1.1 Skill 与 Plugin/MCP 的区别

三者都能扩展 AI 能力，但定位完全不同：

| 维度 | Skill | Plugin（插件） | MCP（Model Context Protocol） |
|------|-------|----------------|-------------------------------|
| 形态 | 一个 `SKILL.md` 文本文件 | 包含代码、UI、配置的安装包 | 标准化的工具/资源服务协议 |
| 载体 | 自然语言 + YAML frontmatter | 可执行代码 + UI 注册 | JSON-RPC 服务端点 |
| 触发 | description 语义匹配 | 用户显式调用或菜单点击 | LLM 决策 Tool Call 时调用 |
| 运行位置 | 注入到 AI 上下文（不执行） | IDE 进程内执行 | 独立 MCP Server 进程 |
| 作用 | 改变 AI 的「思考方式/流程」 | 改变 IDE 的「功能/界面」 | 给 AI 提供「工具/数据」 |
| 开发成本 | 极低（写文档即可） | 中（需写代码+打包） | 中高（需实现协议服务） |

一句话总结：
- **Skill** = 教 AI 「怎么做」（流程、规范、检查清单）
- **Plugin** = 给 IDE 「加功能」（按钮、面板、命令）
- **MCP** = 给 AI 「递工具」（可调用的函数与数据源）

一个完整工作流往往三者协同：Skill 指挥流程 → AI 在流程中调用 MCP 提供的工具 → IDE 的 Plugin 提供交互界面。

### 1.2 Skill 的触发机制

Skill 的触发核心是 **description 语义匹配**。当用户输入一条消息时，IDE 大致执行：

1. **索引**：启动时扫描 `.trae/skills/<name>/SKILL.md`，解析每个 Skill 的 `description`。
2. **候选筛选**：用嵌入模型或关键词把用户请求与所有 description 做相似度计算，取 top-k。
3. **决策注入**：分数超过阈值且排名靠前的 Skill，其正文被拼接到 AI 的系统提示中。
4. **执行**：AI 按 Skill 正文给出的步骤、检查清单、示例完成任务。

因此 **description 是 Skill 的「门面」**——写得差，再好的正文也永远不会被触发。

### 1.3 Skill 结构与 SKILL.md 格式详解

一个 Skill 是一个目录，结构如下：

```
.trae/skills/
└── my-skill/
    ├── SKILL.md          # 必需：核心描述文件
    └── (可选资源文件)     # 如模板、示例代码、参考文档
```

`SKILL.md` 由两部分组成：YAML frontmatter + Markdown 正文。

**Frontmatter 必需字段**：

| 字段 | 含义 | 要求 |
|------|------|------|
| `name` | Skill 唯一标识 | 全局唯一，建议 kebab-case，如 `code-reviewer` |
| `description` | 能力 + 触发条件 | 必须包含 **what（做什么）** 与 **when（何时用）**，建议 < 200 字符 |

**正文组织建议**：

```markdown
---
name: "code-reviewer"
description: "对合并请求和代码差异执行结构化代码审查，反馈质量、正确性与最佳实践。当用户要求审查代码、审查 MR/PR、检查 diff 时调用。"
---

# Code Reviewer

## When to Invoke
（明确触发场景，列举用户意图关键词）

## Procedure
1. 收集差异与上下文
2. 按维度逐项检查：正确性 / 安全性 / 可读性 / 性能
3. 输出结构化反馈

## Output Format
（给出期望输出模板）

## Examples
（提供 2-3 个输入→输出示例）
```

### 1.4 Skill 设计原则

1. **单一职责**：一个 Skill 只解决一类问题。把「代码审查」和「自动修复」拆成两个 Skill，比塞进一个里更易触发、更易维护。
2. **触发条件明确**：description 必须写清「什么场景下用我」，列举用户可能的意图词。
3. **description 精简**：控制在 200 字符内，避免与其它 Skill 语义重叠导致误匹配。
4. **正文示例丰富**：少说空话，多给「输入→期望输出」示例，AI 从示例学得最快。
5. **可测试**：每个 Skill 应能用几条典型查询验证它被正确触发。

### 1.5 Skill 开发流程

完整流程分四步：

1. **创建骨架**：用 `skill-creator` 元 Skill 或手动创建 `.trae/skills/<name>/SKILL.md`。
2. **编写内容**：写 frontmatter（name + description）和正文（When/Procedure/Output/Examples）。
3. **测试验证**：用典型用户查询验证 description 能命中；检查正文是否让 AI 输出符合预期。
4. **迭代改进**：根据实际触发情况微调 description 关键词、补充示例、修正流程。

### 1.6 实战案例：编写代码审查 Skill

需求：让 AI 在用户要求「审查 MR/PR、看代码 diff」时，按结构化维度输出审查意见。

完成的 `SKILL.md` 关键内容：

```yaml
---
name: "code-reviewer"
description: "执行代码审查任务，适用于审查合并请求和代码差异，提供关于代码质量、正确性和最佳实践的结构化反馈。当用户要求审查代码、检查 MR/PR diff、评审代码变更时调用。"
---
```

正文包含「When to Invoke」「审查维度清单」「输出格式模板」「2 个示例」。本课配套的 `04-Skill开发.py` 会用 `SkillScaffolder` 自动生成这份完整文件。

---

## 二、核心机制

### 2.1 Skill 的加载与索引生命周期

```
启动 IDE
   │
   ▼
扫描 .trae/skills/*/SKILL.md  ──┐
   │                              │ 解析 frontmatter
   ▼                              ▼
构建 SkillRegistry（name → SkillInfo）
   │
   ▼
用户输入请求
   │
   ▼
对每个 Skill 的 description 做相似度计算 ──► 取 top-k
   │
   ▼
分数 > 阈值 ? ──是──► 注入正文到 AI 上下文
   │
   否
   ▼
按普通对话处理
```

**关键点**：
- 索引在启动时一次性建立，运行时只做匹配查询，开销低。
- `name` 必须唯一，重复会导致后者覆盖前者。
- description 变更后需要重新索引（重启或刷新）。

### 2.2 description 匹配机制

实际 IDE 多用嵌入模型做语义匹配，本课用**关键词重叠 + TF-IDF** 做可复现的简化模拟：

**关键词重叠分数**：用户查询分词后与 description 分词后的交集占比。

$$
\text{overlap}(q, d) = \frac{|W_q \cap W_d|}{|W_q \cup W_d|}
$$

其中 $W_q$ 是查询词集，$W_d$ 是 description 词集。

**TF-IDF 分数**：衡量查询词在 description 中的重要性。对于查询词 $t$、description $d$、全部 Skill 集合 $D$：

$$
\text{tfidf}(t, d, D) = \text{tf}(t, d) \cdot \log\frac{|D|}{\text{df}(t)}
$$

其中 $\text{tf}(t,d)$ 是词 $t$ 在 $d$ 中出现次数，$\text{df}(t)$ 是包含 $t$ 的 description 数量。最终匹配分数为查询所有词的 TF-IDF 之和（归一化）。

两种分数加权融合得到最终排序。本课 `.py` 实现了这一打分逻辑。

### 2.3 Skill 与 Agent/Tool 的协同

Skill 本身不执行代码，它指导 AI「在何时调用什么 Tool、按什么顺序、输出什么格式」。典型协同链路：

```
用户:"帮我审查这个 MR 的代码"
   │
   ▼
匹配到 code-reviewer Skill ──► 注入 Skill 正文（审查流程+检查清单）
   │
   ▼
AI 按 Skill 指引 ──► 调用 MCP 工具获取 diff（Tool Call）
   │
   ▼
AI 按检查清单逐项分析 diff ──► 输出结构化审查报告
```

Skill 是「指挥官」，Tool/MCP 是「武器」，AI 是「士兵」。

---

## 三、代码实现

配套文件：`04-Skill开发.py`。该文件用纯 Python 标准库实现了一个最小化的 Skill 工程工具链，包含四个核心类：

- **`SkillManager`**：扫描 `.trae/skills/` 目录，加载所有 `SKILL.md`，解析 frontmatter，建立索引。
- **`SkillValidator`**：校验 `SKILL.md` 格式——name 唯一、description 含 what+when、长度合规。
- **`SkillScaffolder`**：给定 name/description/purpose，生成完整 `SKILL.md`（frontmatter + 模板正文）。
- **`SkillMatcher`**：给定用户查询，用关键词重叠 + 简化 TF-IDF 打分，返回 top-k 候选 Skill。

关键片段（脚手架生成）：

```python
def generate(self) -> str:
    # 生成完整 SKILL.md：frontmatter + When/Procedure/Output/Examples 四段正文
    frontmatter = self._build_frontmatter()       # name + description
    body = self._build_body()                      # 模板化正文
    return f"---\n{frontmatter}\n---\n\n{body}"
```

关键片段（TF-IDF 匹配打分）：

```python
def _tfidf_score(self, query_tokens, desc_tokens):
    # 对查询词逐个累加 tf * idf，再按 description 长度归一化
    score = 0.0
    for term in set(query_tokens):
        if term in self._df:                       # 词在多少个 description 出现过
            tf = desc_tokens.count(term)
            idf = math.log((1 + self._n_docs) / (1 + self._df[term])) + 1
            score += tf * idf
    return score / (math.sqrt(len(desc_tokens)) + 1e-6)
```

运行 `python 04-Skill开发.py` 可看到：脚手架生成的 `SKILL.md` 内容、校验报告、不同查询的匹配分数，以及「好 description vs 差 description」的对比实验。

---

## 四、可视化说明

**Skill 工程工具链数据流**：

```
┌──────────────┐    name+desc+purpose    ┌────────────────┐
│  用户需求    │ ──────────────────────► │ SkillScaffolder │
└──────────────┘                         └───────┬────────┘
                                                  │ 生成 SKILL.md
                                                  ▼
                                         ┌────────────────┐
                                         │  临时 skills 目录│
                                         └───────┬────────┘
                                                  │ 扫描
┌──────────────┐   校验报告            ┌──────────▼─────────┐
│SkillValidator│ ◄─────────────────── │   SkillManager     │
└──────────────┘                       └──────────┬─────────┘
                                                  │ 建立索引
                                                  ▼
┌──────────────┐   top-k 候选+分数    ┌────────────────────┐
│ SkillMatcher │ ◄─────────────────── │  SkillRegistry     │
└──────────────┘                       └────────────────────┘
        ▲
        │ 用户查询
┌──────────────┐
│   测试查询   │
└──────────────┘
```

**匹配打分示意（好 vs 差 description）**：

```
查询: "帮我审查这个合并请求的代码差异"

好 description（含 what+when+关键词）:
  "执行代码审查任务，适用于审查合并请求和代码差异，提供质量/正确性/最佳实践反馈。"
  → overlap=0.42  tfidf=0.61  total=0.50  ✅ 触发

差 description（只写 what，无 when/关键词）:
  "代码审查"
  → overlap=0.12  tfidf=0.20  total=0.16  ❌ 不触发
```

---

## 五、常见问题与陷阱

1. **description 过宽导致误触发**：写成「处理各种代码相关任务」会匹配过多查询。解决：收窄到具体场景，写明「审查 MR/PR diff 时」这类 when 条件。
2. **description 过窄不触发**：只写「审查 GitHub Pull Request #123」太具体，用户换个说法就漏。解决：覆盖同义意图词（审查/Review/MR/PR/diff）。
3. **内容冗余、缺示例**：正文堆满抽象原则却不给「输入→输出」示例，AI 无所适从。解决：每段至少配 1 个示例。
4. **name 不唯一**：两个 Skill 同名会互相覆盖。解决：命名用业务域前缀，如 `git-pruner`、`test-coverage`。
5. **description 超长**：超过 200 字符后语义被稀释，且与其它 Skill 重叠概率上升。解决：精简到核心 what+when。
6. **缺少触发测试**：写完不验证就上线，实际从不被调用。解决：维护一组典型查询作为回归用例。

---

## 六、实践练习

完成以下练习巩固所学内容（配套代码见 `04-Skill开发.py`）：

1. **编写第一个 Skill**（🟢入门）：手动编写一个 `commit-message` Skill 的 `SKILL.md`，要求 description 同时包含 what（生成提交信息）和 when（用户提交代码/写 commit message 时），正文含 Procedure + 1 个示例。
2. **脚手架生成 + 校验**（🟡进阶）：用 `SkillScaffolder` 生成一个 `doc-sync-updater`（文档与代码同步）的 `SKILL.md`，用 `SkillValidator` 校验，并故意写一个缺 `when` 的 description 观察校验失败信息。
3. **匹配调优实验**（🔴高级）：构造 3 个语义相近的 Skill（如 `code-reviewer`、`bug-fixer`、`test-generator`），设计 5 条查询，调整各 Skill 的 description 让每条查询都命中正确的 Skill，记录调整前后分数变化。
4. **扩展匹配算法**（⚫专家）：在 `SkillMatcher` 基础上加入「同义词扩展」（如 review≈审查≈评审）或「description 加权」（when 部分权重更高），对比效果。

---

## 七、小结

本节核心要点：
- Skill 是 AI IDE 的「自定义能力扩展」，以 `SKILL.md` 文本为核心，靠 description 语义匹配触发。
- Skill ≠ Plugin ≠ MCP：Skill 教 AI「怎么做」，Plugin 给 IDE「加功能」，MCP 给 AI「递工具」。
- description 必须含 what + when，< 200 字符；正文按 When/Procedure/Output/Examples 组织。
- 工程工具链 = SkillManager（加载索引）+ SkillValidator（校验）+ SkillScaffolder（生成）+ SkillMatcher（匹配）。
- 匹配机制可用关键词重叠 + TF-IDF 简化模拟，描述质量直接决定触发率。

---

## 八、扩展阅读

- 🔗 **资源**：[Trae 官方文档 - Skill 体系](https://docs.trae.ai/) - Trae IDE 的 Skill 定义与使用说明
- 🔗 **资源**：[Anthropic MCP 文档](https://modelcontextprotocol.io/) - Model Context Protocol 协议规范，对比理解 Skill 与 MCP 差异
- 📄 **论文**：[Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) - 解释为何 Skill 正文要精简、示例要靠前
- 📖 **书籍**：《Prompt Engineering for Generative AI》第 5 章 - 结构化 Prompt 与 SOP 设计思想
- ➡️ **下一节**：[多 Agent 协作系统](./05-多Agent协作系统.md) - 多个 Agent 如何协同完成复杂任务
