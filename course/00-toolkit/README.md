# 工程师工具箱专题（00-Toolkit）

本专题作为深度学习算法工程师的**补充工具箱**，覆盖日常工程实践中必备的 5 大技能：Web 服务化、Linux 运维、MCP 协议开发、Skill 开发、多 Agent 协作系统。

> 编号说明：使用 `00` 作为前缀，表示这是横跨所有学习阶段的通用工程能力工具箱，可在任意阶段按需学习。

## 课程结构

共 5 门课程：

| 编号 | 课程 | 难度 | 适用场景 |
|------|------|------|---------|
| 01 | FastAPI 使用 | 入门-进阶 | 模型服务化、API 开发 |
| 02 | Linux 基础知识 | 入门-进阶 | 算法工程师必备运维 |
| 03 | MCP 开发 | 进阶-高级 | Model Context Protocol 工具接入 |
| 04 | Skill 开发 | 进阶 | Trae/IDE 自定义 Skill 编写 |
| 05 | 多 Agent 协作系统 | 高级 | Agent 编排与协作 |

## 课程清单

- [ ] [01-FastAPI使用](./01-FastAPI使用.md)
- [ ] [02-Linux基础知识](./02-Linux基础知识.md)
- [ ] [03-MCP开发](./03-MCP开发.md)
- [ ] [04-Skill开发](./04-Skill开发.md)
- [ ] [05-多Agent协作系统](./05-多Agent协作系统.md)

## 内容说明

每门课程包含：
- **Markdown 课程文档**（.md）：理论讲解 + 代码片段 + 实践练习
- **可运行 Python 代码**（.py）：完整教学示例，与 MD 配套使用

## 技术栈

- **FastAPI**：现代异步 Web 框架，用于模型服务化
- **Linux**：Shell、进程管理、GPU 监控、环境管理
- **MCP**：Model Context Protocol，标准化 LLM 工具接入协议
- **Skill**：Trae IDE 的自定义 Skill 体系（SKILL.md 格式）
- **Multi-Agent**：基于规则的 Agent 协作框架演示

## 使用说明

- 难度以 **入门-高级** 为主，强调工程实践
- 部分第三方依赖（fastapi、uvicorn、mcp）用 `try/except` 守护，缺失时打印提示并降级到模拟模式
- 所有代码 CPU 友好、无网络下载
