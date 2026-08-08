# -*- coding: utf-8 -*-
"""
Agent与工具调用 - 可运行代码演示
包含：Function Calling Schema+JSON校验、ReAct Agent循环、
      Plan-and-Solve、Tree-of-Thoughts广度搜索、
      Reflexion反思、短期+长期记忆系统、多Agent协作(Coder+Reviewer)
所有"LLM调用"用规则函数模拟。
"""
import re
import json
import ast
import math
import random
from typing import List, Dict, Any, Callable, Tuple, Optional
from dataclasses import dataclass, field, asdict
from collections import defaultdict


# ============================================================
# (a) Function Calling Schema 定义 + JSON 校验
# ============================================================
class JSONSchemaValidator:
    """
    极简 JSON Schema 校验器（支持 type/properties/required/format）
    用于验证 Function Calling 参数是否符合 schema。
    """
    def validate(self, instance: Any, schema: Dict[str, Any], path: str = "$") -> List[str]:
        errors = []
        t = schema.get("type", None)
        # 类型检查
        type_ok = True
        if t == "object":
            type_ok = isinstance(instance, dict)
        elif t == "array":
            type_ok = isinstance(instance, list)
        elif t == "string":
            type_ok = isinstance(instance, str)
        elif t == "number" or t == "integer":
            type_ok = isinstance(instance, (int, float)) and not isinstance(instance, bool)
        elif t == "boolean":
            type_ok = isinstance(instance, bool)
        elif t == "null":
            type_ok = instance is None
        if not type_ok:
            errors.append(f"{path}: 期望 {t}, 实际 {type(instance).__name__}")
            return errors
        # object properties
        if t == "object":
            props = schema.get("properties", {})
            required = schema.get("required", [])
            for req in required:
                if req not in instance:
                    errors.append(f"{path}.{req}: 缺少必填字段 '{req}'")
            for key, value in instance.items():
                if key in props:
                    errors.extend(self.validate(value, props[key], f"{path}.{key}"))
        # array items
        if t == "array" and "items" in schema:
            for i, item in enumerate(instance):
                errors.extend(self.validate(item, schema["items"], f"{path}[{i}]"))
        return errors


@dataclass
class FunctionTool:
    name: str
    description: str
    parameters: Dict[str, Any]  # JSON Schema
    fn: Callable

    def to_openai_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, Any]


# ============================================================
# 真实工具：计算器、SQL查询模拟器、天气查询模拟器、代码运行器
# ============================================================
def calc(expr: str) -> str:
    """
    计算数学表达式。支持 +-*/() 和 math 模块函数。
    参数 expr: 表达式字符串，如 "(3+5)*2" 或 "sin(pi/4)"
    """
    try:
        safe_dict = {name: getattr(math, name) for name in dir(math) if not name.startswith("_")}
        safe_dict.update({"abs": abs, "round": round, "min": min, "max": max})
        result = eval(expr, {"__builtins__": {}}, safe_dict)
        return f"计算结果: {expr} = {result}"
    except Exception as e:
        return f"计算错误: {type(e).__name__}: {e}"


def sql_query(sql: str) -> List[Dict]:
    """
    简易SQL查询模拟器，查询一张员工表 employee(id,name,dept,salary,city)。
    支持 SELECT * FROM employee WHERE ... 的简化形式。
    """
    DB = [
        {"id": 1, "name": "张三", "dept": "研发部", "salary": 25000, "city": "北京"},
        {"id": 2, "name": "李四", "dept": "研发部", "salary": 30000, "city": "上海"},
        {"id": 3, "name": "王五", "dept": "市场部", "salary": 18000, "city": "北京"},
        {"id": 4, "name": "赵六", "dept": "研发部", "salary": 28000, "city": "深圳"},
        {"id": 5, "name": "钱七", "dept": "HR",    "salary": 15000, "city": "上海"},
        {"id": 6, "name": "孙八", "dept": "市场部", "salary": 22000, "city": "广州"},
    ]
    try:
        sql = sql.strip().rstrip(";")
        if not sql.lower().startswith("select"):
            return [{"error": "仅支持 SELECT 查询"}]
        where_clause = ""
        if "where" in sql.lower():
            where_clause = sql.lower().split("where", 1)[1].strip()
        rows = DB
        if where_clause:
            # 解析简单条件：col = value / col > value / col like 'xxx'
            ands = re.split(r"\band\b", where_clause, flags=re.IGNORECASE)
            for cond in ands:
                cond = cond.strip()
                m_eq = re.match(r"(\w+)\s*=\s*'?([^']+)'?", cond)
                m_gt = re.match(r"(\w+)\s*>\s*(-?\d+)", cond)
                m_lt = re.match(r"(\w+)\s*<\s*(-?\d+)", cond)
                m_like = re.match(r"(\w+)\s+like\s+'%?([^'%]+)%?'", cond, re.IGNORECASE)
                if m_eq:
                    col, val = m_eq.group(1), m_eq.group(2)
                    rows = [r for r in rows if str(r.get(col, "")) == val or str(r.get(col)) == val]
                elif m_gt:
                    col, val = m_gt.group(1), int(m_gt.group(2))
                    rows = [r for r in rows if r.get(col, -1) > val]
                elif m_lt:
                    col, val = m_lt.group(1), int(m_lt.group(2))
                    rows = [r for r in rows if r.get(col, 1 << 30) < val]
                elif m_like:
                    col, kw = m_like.group(1), m_like.group(2)
                    rows = [r for r in rows if kw in str(r.get(col, ""))]
        # SELECT 列处理
        select_cols = "*"
        m_cols = re.match(r"select\s+(.+?)\s+from", sql, re.IGNORECASE)
        if m_cols:
            select_cols = m_cols.group(1).strip()
        if select_cols == "*":
            return rows
        cols = [c.strip() for c in select_cols.split(",")]
        return [{c: r.get(c) for c in cols} for r in rows]
    except Exception as e:
        return [{"error": f"SQL错误: {e}"}]


def get_weather(city: str, date: Optional[str] = None) -> Dict[str, Any]:
    """
    查询指定城市的天气。
    参数 city: 城市名（北京/上海/广州/深圳/杭州）
    参数 date: 可选日期 YYYY-MM-DD，默认今天
    """
    WEATHER_DB = {
        "北京": {"temp": 26, "condition": "晴",   "humidity": 45},
        "上海": {"temp": 29, "condition": "多云", "humidity": 70},
        "广州": {"temp": 33, "condition": "阵雨", "humidity": 85},
        "深圳": {"temp": 31, "condition": "雷阵雨", "humidity": 82},
        "杭州": {"temp": 28, "condition": "阴",   "humidity": 75},
    }
    info = WEATHER_DB.get(city)
    if info is None:
        return {"error": f"未收录城市: {city} (支持: {list(WEATHER_DB)})"}
    return {
        "city": city,
        "date": date or "2026-08-08",
        **info,
        "tip": "天气数据为模拟结果",
    }


def search_web(keyword: str) -> List[str]:
    """
    模拟网页搜索：返回若干关于 keyword 的摘要片段。
    """
    KB = {
        "GPT-4": ["GPT-4是OpenAI于2023年发布的多模态大模型，支持图文输入。",
                  "GPT-4在多项基准上超过GPT-3.5，包括MMLU、HumanEval等。"],
        "中国人口": ["2023年末全国人口约14.09亿人，较2022年略有下降。"],
        "北京人口": ["北京市2023年末常住人口约2189万人。"],
        "上海人口": ["上海市2023年末常住人口约2487万人。"],
        "Transformer": ["Transformer由Vaswani等人2017年提出，核心是自注意力机制。",
                         "它摒弃RNN的循环结构，支持并行计算，是GPT/BERT的基础架构。"],
    }
    hits = []
    for kw, snippets in KB.items():
        if kw.lower() in keyword.lower() or keyword.lower() in kw.lower():
            hits.extend(snippets)
    if not hits:
        hits.append(f"搜索「{keyword}」未找到精确匹配，建议尝试更具体的关键词。")
    return hits


# ============================================================
# (b) ReAct Agent 循环：规则LLM模拟 + Thought/Action/Observation
# ============================================================
REACT_FORMAT = """请按以下格式迭代推理并使用工具，最终用 Finish[答案] 结束。
可用工具：
{tools_desc}

格式严格要求：
Question: <问题>
Thought 1: <你的推理>
Action 1: <工具名>[<参数，多个参数用逗号分隔>]
Observation 1: <工具返回结果>
...
Thought N: <最终推理>
Action N: Finish[<最终答案>]
"""


def rule_llm_react(prompt: str, tools: Dict[str, FunctionTool]) -> Tuple[str, Optional[ToolCall]]:
    """
    规则LLM模拟：解析 prompt 最后一个 Question，
    根据关键词规则决定 Thought + Action/Finish。
    返回 (text_output, tool_call_or_None_for_Finish)。
    """
    # 提取问题
    m = re.search(r"Question:\s*(.+?)\n", prompt)
    if not m:
        m = re.search(r"问题[:：]\s*(.+?)$", prompt, re.MULTILINE)
    question = m.group(1).strip() if m else prompt.strip().split("\n")[-1]

    # 提取已有 Observation 次数（即当前步数）
    step = len(re.findall(r"Observation \d+:", prompt)) + 1

    # 提取已执行过的工具
    executed = re.findall(r"Action \d+:\s*(\w+)\[(.*?)\]", prompt)
    executed_tools = [e[0] for e in executed]

    # 规则策略：根据问题关键词触发工具
    thought = ""
    action_name = None
    action_args = {}
    q_lower = question.lower()

    # 问题分类
    needs_calc = any(tok in q_lower for tok in ["计算", "算", "等于", "差", "和", "积", "平均", "多少"]) and \
                 re.search(r"\d", question) is not None
    needs_sql = any(tok in question for tok in ["员工", "部门", "工资", "薪水", "salary", "dept", "多少人"])
    needs_weather = any(tok in question for tok in ["天气", "气温", "温度", "下雨", "晴"])
    needs_search = any(tok in question for tok in ["人口", "谁", "GPT", "发布", "什么是", "介绍"])

    # 若已经做了一些动作，则开始汇总
    if step == 1:
        if needs_weather:
            city_match = re.search(r"(北京|上海|广州|深圳|杭州)", question)
            city = city_match.group(1) if city_match else "北京"
            thought = f"用户询问天气，先调用 get_weather 查询{city}的天气。"
            action_name, action_args = "get_weather", {"city": city}
        elif needs_sql:
            thought = "问题涉及员工表数据，需要调用 sql_query 查询。"
            # 生成简单 SQL
            sql = "SELECT * FROM employee"
            dept = re.search(r"(研发部|市场部|HR|人事部)", question)
            salary_gt = re.search(r"(?:工资|薪水|salary)\s*(?:大于|高于|>)\s*(\d+)", question)
            city = re.search(r"city\s*=\s*(\w+)|在(北京|上海|广州|深圳)", question)
            conds = []
            if dept:
                conds.append(f"dept = '{dept.group(1)}'")
            if salary_gt:
                conds.append(f"salary > {salary_gt.group(1)}")
            if city:
                c = city.group(2) or city.group(1)
                conds.append(f"city = '{c}'")
            if conds:
                sql += " WHERE " + " AND ".join(conds)
            action_name, action_args = "sql_query", {"sql": sql}
        elif needs_calc:
            expr_match = re.findall(r"[\d+\-*/().]+\d+", question)
            expr = expr_match[0] if expr_match else question
            # 如果是人口差问题，等搜索到再算
            if "人口" in question and "差" in question:
                needs_search, needs_calc = True, False
                thought = "要算人口差，首先需要查北京和上海的人口，先用搜索工具。"
                action_name, action_args = "search_web", {"keyword": "北京人口"}
            else:
                thought = "这是一个纯计算问题，调用 calc 计算表达式。"
                action_name, action_args = "calc", {"expr": expr}
        elif needs_search:
            # 确定关键词
            kw = "GPT-4" if "gpt" in q_lower else \
                 "北京人口" if "北京" in question and "人口" in question else \
                 "上海人口" if "上海" in question and "人口" in question else \
                 "中国人口" if "中国" in question else \
                 "Transformer"
            thought = f"问题需要事实信息，先调用 search_web 搜索「{kw}」。"
            action_name, action_args = "search_web", {"keyword": kw}
        else:
            thought = "问题简单，无需工具，直接回答。"
            action_name = "Finish"
            action_args = {"answer": f"关于「{question}」，这是一个通用话题，可以结合常识回答。"}
    else:
        # 已有 observation 汇总阶段
        last_obs_pos = prompt.rfind("Observation")
        obs_fragment = prompt[last_obs_pos:] if last_obs_pos > 0 else ""
        # 若是人口差问题：查完北京人口后，下一步查上海人口
        if "北京人口" in question and "上海人口" in question and "北京" in str(executed_tools):
            thought = "已拿到北京人口，再查上海人口后计算差值。"
            action_name, action_args = "search_web", {"keyword": "上海人口"}
            if "search_web" in executed_tools and executed_tools.count("search_web") >= 2:
                # 计算差值
                nums = re.findall(r"(\d+)\s*万", obs_fragment + prompt)
                if len(nums) >= 2:
                    bj, sh = int(nums[0]), int(nums[1])
                    thought = f"已有两地人口数据（北京{bj}万、上海{sh}万），计算差值后 Finish。"
                    action_name = "Finish"
                    action_args = {"answer": f"北京人口约{bj}万，上海约{sh}万，相差约{abs(sh-bj)}万人。"}
                else:
                    action_name = "Finish"
                    action_args = {"answer": "数据不足，无法计算人口差。"}
        elif needs_weather or needs_sql or needs_calc:
            thought = "工具已返回结果，总结 Observation 并 Finish。"
            # 提取观测结果
            num = re.search(r"Observation \d+:\s*(.+)", obs_fragment, re.DOTALL)
            obs = num.group(1).strip()[:300] if num else ""
            action_name = "Finish"
            action_args = {"answer": f"根据工具查询结果：{obs}"}
        elif needs_search:
            # 搜索完若还需要计算则计算，否则 Finish
            if "差" in question and re.search(r"\d+\s*万", obs_fragment):
                nums = re.findall(r"(\d+)\s*万", obs_fragment + prompt)
                if len(nums) >= 2:
                    a, b = int(nums[0]), int(nums[1])
                    thought = "从搜索结果中提取了两个数字，计算差值。"
                    action_name, action_args = "calc", {"expr": f"abs({a}-{b})"}
                    executed_tools.append("calc")  # 标记下一步 finish
                else:
                    action_name = "Finish"
                    action_args = {"answer": f"搜索汇总：{obs_fragment[:200]}"}
            else:
                snips = re.findall(r"Observation \d+:\s*\[.+\n", obs_fragment)
                summary = obs_fragment[obs_fragment.find("["):][:300] if "[" in obs_fragment else obs_fragment[:300]
                thought = "搜索结果收集完毕，总结并 Finish。"
                action_name = "Finish"
                action_args = {"answer": f"搜索总结：{summary.strip()}"}
        else:
            action_name = "Finish"
            action_args = {"answer": f"根据已有信息：{obs_fragment[:200]}"}

    # 特殊修正：差问题 calc 之后 finish
    if "calc" in executed_tools and step > executed_tools.count("calc") + (step - len(executed_tools)):
        pass
    if executed_tools and executed_tools[-1] == "calc" and action_name is None:
        action_name = "Finish"
        action_args = {"answer": f"计算完成：{obs_fragment.strip()[:200]}"}

    # 生成输出文本
    if action_name == "Finish":
        text = f"Thought {step}: {thought}\nAction {step}: Finish[{action_args.get('answer', '')}]"
        return text, None
    else:
        args_str = ", ".join(f"{k}={v!r}" if not isinstance(v, (int, float)) else f"{k}={v}"
                              for k, v in action_args.items())
        # 简化为单参数便于解析
        if len(action_args) == 1:
            val = list(action_args.values())[0]
            if isinstance(val, str):
                args_str = repr(val)
            else:
                args_str = str(val)
        text = f"Thought {step}: {thought}\nAction {step}: {action_name}[{args_str}]"
        tool_call = ToolCall(id=f"call_{step}", name=action_name, arguments=action_args)
        return text, tool_call


class ReActAgent:
    ACTION_RE = re.compile(r"Action \d+:\s*(\w+)\[(.*?)\]", re.DOTALL)

    def __init__(self, tools: List[FunctionTool], max_steps: int = 6):
        self.tools_map: Dict[str, FunctionTool] = {t.name: t for t in tools}
        self.max_steps = max_steps
        self.validator = JSONSchemaValidator()

    def run(self, question: str, verbose: bool = True) -> str:
        tools_desc_lines = []
        for t in self.tools_map.values():
            params = list(t.parameters.get("properties", {}).keys())
            tools_desc_lines.append(f"- {t.name}({', '.join(params)}): {t.description}")
        tools_desc = "\n".join(tools_desc_lines)
        system = REACT_FORMAT.format(tools_desc=tools_desc)
        prompt = system + f"\n开始！\nQuestion: {question}\n"
        history = ""
        trajectory = []

        for _ in range(self.max_steps):
            output, tool_call = rule_llm_react(prompt + history, self.tools_map)
            history += output + "\n"
            if verbose:
                # 只打 Thought/Action 行
                for line in output.split("\n"):
                    if line.startswith("Thought") or line.startswith("Action"):
                        print(f"  {line}")
            # 解析 Action
            m = self.ACTION_RE.search(output)
            if not m:
                continue
            tool_name = m.group(1)
            args_str = m.group(2).strip()
            if tool_name == "Finish":
                # 收尾
                ans = args_str.strip("[]").strip() if not args_str.startswith("{") else args_str
                trajectory.append(("Finish", ans))
                if verbose:
                    print(f"  >>> 最终答案: {ans[:120]}...")
                return ans
            # 校验 schema 并调用
            tool = self.tools_map.get(tool_name)
            if tool is None:
                obs = f"错误：未知工具 {tool_name}"
            else:
                # 参数解析：尝试 JSON，否则单字符串
                try:
                    args = json.loads(args_str) if args_str.startswith("{") else {}
                except (json.JSONDecodeError, TypeError):
                    args = {}
                if not args:
                    # 单参数：按 properties 第一个字段
                    props = tool.parameters.get("properties", {})
                    first_key = next(iter(props.keys()), None)
                    if first_key:
                        args = {first_key: args_str.strip("'\"[]")}
                # JSON Schema 校验
                errs = self.validator.validate(args, tool.parameters)
                if errs:
                    obs = "参数校验失败: " + "; ".join(errs)
                else:
                    try:
                        result = tool.fn(**args)
                        obs = json.dumps(result, ensure_ascii=False) if isinstance(result, (dict, list)) else str(result)
                    except Exception as e:
                        obs = f"工具调用异常：{type(e).__name__}: {e}"
            if verbose:
                print(f"  Observation: {obs[:120]}..." if len(obs) > 120 else f"  Observation: {obs}")
            step_num_match = re.search(r"Thought (\d+):", output)
            n = step_num_match.group(1) if step_num_match else "?"
            history += f"Observation {n}: {obs}\n"
            trajectory.append((tool_name, args, obs))

        return "达到最大步数仍未完成。"


# ============================================================
# (c) Plan-and-Solve：先规划子任务，再依次执行
# ============================================================
def rule_planner(question: str) -> List[str]:
    """规则模拟 LLM 生成任务计划（子步骤列表）"""
    q = question
    steps = []
    if "人口" in q and "差" in q:
        steps = [
            "Search[北京人口]",
            "Search[上海人口]",
            "Calc[上海人口数值 - 北京人口数值]",
            "Finish[输出差值]",
        ]
    elif "天气" in q:
        city = re.search(r"(北京|上海|广州|深圳|杭州)", q)
        c = city.group(1) if city else "北京"
        steps = [
            f"Weather[{c}]",
            "Finish[整理天气信息并输出]",
        ]
    elif "工资" in q or "salary" in q or "员工" in q:
        steps = [
            "SQL[SELECT * FROM employee WHERE 条件]",
            "Finish[输出查询结果汇总]",
        ]
    elif "GPT" in q or "Transformer" in q:
        kw = "GPT-4" if "GPT" in q else "Transformer"
        steps = [
            f"Search[{kw}]",
            "Finish[总结搜索结果]",
        ]
    else:
        steps = [
            "Think[分析问题]",
            "Finish[直接回答]",
        ]
    return steps


class PlanAndSolveAgent:
    def __init__(self, tools: List[FunctionTool]):
        self.tools_map: Dict[str, Callable] = {
            "Search": search_web,
            "Weather": get_weather,
            "SQL": sql_query,
            "Calc": calc,
        }
        for t in tools:
            if t.name not in self.tools_map:
                self.tools_map[t.name] = t.fn

    def run(self, question: str, verbose: bool = True) -> str:
        plan = rule_planner(question)
        if verbose:
            print(f"  [Plan] 规划 {len(plan)} 步:")
            for i, s in enumerate(plan, 1):
                print(f"    {i}. {s}")
        context = {}  # 存储中间结果
        answer = ""
        for i, step in enumerate(plan, 1):
            m = re.match(r"(\w+)\[(.*)\]", step)
            if not m:
                continue
            op, arg = m.group(1), m.group(2)
            if op == "Finish":
                answer = arg + " → " + str(list(context.items()))[:200]
                break
            # 参数替换
            for k, v in context.items():
                if isinstance(v, (int, float)):
                    arg = arg.replace(k, str(v))
            try:
                if op == "Search":
                    result = self.tools_map["Search"](arg)
                    context[f"search{i}"] = result
                    # 提取人口等数字
                    nums = re.findall(r"(\d+)\s*万", str(result))
                    if nums:
                        if "北京" in arg:
                            context["北京人口"] = int(nums[0])
                        elif "上海" in arg:
                            context["上海人口"] = int(nums[0])
                elif op == "Weather":
                    result = self.tools_map["Weather"](arg)
                    context[f"weather{i}"] = result
                elif op == "SQL":
                    result = self.tools_map["SQL"](arg)
                    context[f"sql{i}"] = result
                elif op == "Calc":
                    result = self.tools_map["Calc"](arg)
                    context[f"calc{i}"] = result
                elif op == "Think":
                    result = f"思考：{arg}"
                    context[f"think{i}"] = result
                else:
                    result = f"未知操作 {op}"
                if verbose:
                    print(f"  [Step {i}] {op}[{arg[:30]}] → {str(result)[:100]}")
            except Exception as e:
                if verbose:
                    print(f"  [Step {i}] 失败: {e}")
        if not answer:
            answer = f"所有步骤执行完毕，中间结果: {list(context.items())[:5]}"
        if verbose:
            print(f"  >>> Plan-and-Solve 最终答案: {answer[:150]}")
        return answer


# ============================================================
# (d) Tree-of-Thoughts：广度优先搜索
# ============================================================
@dataclass
class ToTState:
    content: str
    score: float = 0.0
    parent: Optional["ToTState"] = None


class ToTAgent:
    """
    Tree-of-Thoughts：每层生成B个候选想法，评分保留Top-B，
    共D层。最后取最高分路径作为答案。
    """
    def __init__(self, breadth: int = 3, depth: int = 3):
        self.B = breadth
        self.D = depth

    def _generate_next(self, state_content: str, question: str) -> List[str]:
        """规则生成下一层候选想法"""
        candidates = []
        q = question
        if "数" in q and any(t in q for t in ["和", "等于", "计算"]):
            # 数学题候选：直接计算、拆解、另一种拆解
            nums = re.findall(r"\d+", q)
            if len(nums) >= 2:
                a, b = int(nums[0]), int(nums[1])
                candidates.append(f"直接计算：{a}+{b}={a+b}")
                candidates.append(f"拆解：({a}+{b})=先{a}+{b//2}再+{b-b//2}={(a+b//2)+(b-b//2)}")
                candidates.append(f"反向验算：结果X - {a} 应等于 {b}，即 X={a+b}")
        elif "天气" in q:
            candidates.append(f"调用天气工具查询")
            candidates.append(f"先查城市名再调天气工具")
            candidates.append(f"提示用户手动输入城市")
        elif "员工" in q or "工资" in q:
            candidates.append(f"执行SQL查询 SELECT * FROM employee")
            candidates.append(f"加 WHERE 条件缩小范围后查询")
            candidates.append(f"先查部门再对每个部门聚合")
        else:
            candidates.append(f"思路A：直接搜索相关资料")
            candidates.append(f"思路B：拆解为多个子问题")
            candidates.append(f"思路C：先查定义再组合结论")
        return candidates[:self.B]

    def _evaluate(self, thought: str, question: str) -> float:
        """规则评分：长度 + 关键词命中 + 数字一致性"""
        score = 0.0
        score += min(len(thought) / 30.0, 2.0)
        q_tokens = set(re.findall(r"[\u4e00-\u9fff\w]+", question))
        overlap = sum(1 for t in q_tokens if t in thought)
        score += overlap * 0.5
        nums_q = set(re.findall(r"\d+", question))
        nums_t = set(re.findall(r"\d+", thought))
        if nums_q and nums_q <= nums_t:
            score += 3.0
        return score

    def solve(self, question: str, verbose: bool = True) -> str:
        if verbose:
            print(f"  [ToT] 广度B={self.B}, 深度D={self.D}, 问题: {question}")
        root = ToTState(content=f"开始：{question}", score=0.0)
        frontier: List[ToTState] = [root]

        for d in range(self.D):
            next_layer: List[ToTState] = []
            for state in frontier:
                children = self._generate_next(state.content, question)
                for c in children:
                    score = self._evaluate(c, question) + state.score
                    next_layer.append(ToTState(content=c, score=score, parent=state))
            # 保留 Top-B
            next_layer.sort(key=lambda s: -s.score)
            frontier = next_layer[:self.B]
            if verbose:
                print(f"  [深度{d+1}] 保留 Top-{self.B} 状态 (最高分 {frontier[0].score:.2f}):")
                for k, s in enumerate(frontier):
                    print(f"    #{k+1} (score={s.score:.2f}): {s.content[:60]}...")

        best = frontier[0]
        # 回溯路径
        path = []
        cur: Optional[ToTState] = best
        while cur is not None:
            path.append(cur.content)
            cur = cur.parent
        path.reverse()
        answer = f"最优路径：{' → '.join(p[:40] for p in path)} ; 最终结论: {best.content[:80]}"
        if verbose:
            print(f"  >>> ToT 最终答案: {answer[:150]}")
        return answer


# ============================================================
# (e) Reflexion：失败后自我反思改进
# ============================================================
class ReflexionAgent:
    """
    Reflexion Agent：跨 episode 累积反思。
    执行一次，若 evaluator 判断失败则生成反思并在下一轮带入，
    最多 max_episodes 轮。
    """
    def __init__(self, base_agent: ReActAgent, max_episodes: int = 3):
        self.base = base_agent
        self.max_episodes = max_episodes
        self.reflections: List[str] = []

    def _rule_evaluator(self, answer: str, question: str) -> bool:
        """规则 evaluator：判断答案是否「成功」（数字命中、长度足够）"""
        if "差" in question and "万" not in answer and "=" not in answer:
            return False
        if len(answer) < 10:
            return False
        q_tokens = set(re.findall(r"[\u4e00-\u9fff\w]{2,}", question))
        hit = sum(1 for t in q_tokens if t in answer)
        if q_tokens and hit / max(len(q_tokens), 1) < 0.2:
            return False
        return True

    def _rule_reflect(self, question: str, trajectory: str, last_answer: str) -> str:
        """规则生成反思"""
        reasons = []
        if len(last_answer) < 20:
            reasons.append("回答过短，没有展开关键信息。")
        if "calc" not in trajectory.lower() and re.search(r"\d.*\d", question):
            reasons.append("未调用计算器，应显式计算数值。")
        if "search" not in trajectory.lower() and any(k in question for k in ["人口", "GPT", "介绍"]):
            reasons.append("未调用搜索，事实类问题应先检索权威资料。")
        if "sql" not in trajectory.lower() and any(k in question for k in ["员工", "工资"]):
            reasons.append("未调用SQL查询，结构化数据应直接查员工表。")
        if not reasons:
            reasons.append("表达不够清晰，下次应分点陈述、明确给出结论。")
        return "；".join(reasons)

    def run(self, question: str, verbose: bool = True) -> str:
        last_ans = ""
        for ep in range(1, self.max_episodes + 1):
            if verbose:
                print(f"  [Episode {ep}/{self.max_episodes}] 开始")
                if self.reflections:
                    print(f"    累积反思: {'; '.join(self.reflections)}")
            # 把反思作为"经验"拼在 question 前
            augmented = question
            if self.reflections:
                augmented = "[前次反思] " + "；".join(self.reflections) + f"\n[问题] {question}"
            ans = self.base.run(augmented, verbose=False)
            last_ans = ans
            if verbose:
                print(f"    本轮答案: {ans[:100]}...")
            ok = self._rule_evaluator(ans, question)
            if ok:
                if verbose:
                    print(f"    ✓ 评估通过")
                return ans
            else:
                ref = self._rule_reflect(question, ans, ans)
                self.reflections.append(f"第{ep}轮: {ref}")
                if verbose:
                    print(f"    ✗ 评估失败，生成反思: {ref}")
        if verbose:
            print(f"  达到最大 episode，返回最后答案")
        return last_ans


# ============================================================
# (f) 记忆系统：短期 history + 长期向量记忆（简化余弦检索）
# ============================================================
class SimpleMemory:
    """
    简易 Agent 记忆：
    - 短期：最近K条对话 (sliding window)
    - 长期：用字符重叠相似度检索过去的episode摘要（代替向量库）
    """
    def __init__(self, short_window: int = 5, embed_fn: Optional[Callable] = None):
        self.short_window = short_window
        self.short_term: List[Tuple[str, str]] = []  # (user, assistant)
        self.long_term: List[Dict] = []  # [{text, metadata}]
        self.embed_fn = embed_fn

    def push(self, user: str, assistant: str):
        self.short_term.append((user, assistant))
        if len(self.short_term) > self.short_window:
            self.short_term.pop(0)
        # 重要/长的对话写入长期
        if len(user) + len(assistant) > 30:
            self.long_term.append({
                "text": f"用户问：{user}\n助手答：{assistant}",
                "meta": {"len": len(user) + len(assistant)},
            })

    def recall_short(self) -> str:
        if not self.short_term:
            return "（无短期记忆）"
        lines = []
        for u, a in self.short_term:
            lines.append(f"用户: {u}\n助手: {a[:80]}")
        return "\n".join(lines)

    def recall_long(self, query: str, topk: int = 2) -> List[str]:
        if not self.long_term:
            return []
        # 相似度：字符 token 重叠
        q_tokens = set(re.findall(r"[\u4e00-\u9fff\w]+", query.lower()))
        scored = []
        for item in self.long_term:
            t_tokens = set(re.findall(r"[\u4e00-\u9fff\w]+", item["text"].lower()))
            sim = len(q_tokens & t_tokens) / max(len(q_tokens), 1) if q_tokens else 0.0
            scored.append((sim, item["text"]))
        scored.sort(key=lambda x: -x[0])
        return [text for _, text in scored[:topk]]


# ============================================================
# (g) 多 Agent 协作：Coder + Reviewer 对话
# ============================================================
class ConversableAgent:
    def __init__(self, name: str, role: str, persona_fn: Callable):
        self.name = name
        self.role = role
        self.persona_fn = persona_fn  # 输入history→输出回复

    def reply(self, history: str) -> str:
        return self.persona_fn(self.name, self.role, history)


def coder_persona(name: str, role: str, history: str) -> str:
    """规则模拟 Coder：根据需求生成 Python 函数"""
    # 提取"任务"行
    task_match = re.search(r"任务[:：]\s*(.+)", history)
    if task_match:
        task = task_match.group(1).strip()
    else:
        # 取最后一个非自己的话
        lines = [l for l in history.split("\n") if l.strip() and not l.startswith(name + ":")]
        task = lines[-1] if lines else ""

    if "斐波那契" in task or "fibonacci" in task.lower():
        return ("好的，实现斐波那契函数：\n"
                "```python\n"
                "def fib(n):\n"
                "    a, b = 0, 1\n"
                "    for _ in range(n):\n"
                "        a, b = b, a + b\n"
                "    return a\n"
                "print(fib(10))  # 输出 55\n"
                "```\n"
                "该函数时间复杂度O(n)、空间O(1)，用迭代实现避免递归栈溢出。")
    elif "排序" in task:
        return ("好的，实现快速排序：\n"
                "```python\n"
                "def quicksort(arr):\n"
                "    if len(arr) <= 1:\n"
                "        return arr\n"
                "    pivot = arr[len(arr)//2]\n"
                "    left = [x for x in arr if x < pivot]\n"
                "    mid = [x for x in arr if x == pivot]\n"
                "    right = [x for x in arr if x > pivot]\n"
                "    return quicksort(left) + mid + quicksort(right)\n"
                "```\n"
                "平均O(n log n)，最坏O(n²)。")
    elif "计算器" in task:
        return ("好的，实现简易计算器：\n"
                "```python\n"
                "def calc(expr):\n"
                "    return eval(expr)\n"
                "print(calc('(3+5)*2'))  # 16\n"
                "```")
    else:
        return (f"收到任务「{task[:40]}」，我的建议实现如下：\n"
                "```python\n"
                f"# TODO: 实现 {task[:30]}\n"
                "def solve():\n"
                "    pass\n"
                "```\n"
                "请 Reviewer 检查我的代码。")


def reviewer_persona(name: str, role: str, history: str) -> str:
    """规则模拟 Reviewer：指出 bug、提改进建议"""
    coder_lines = [l for l in history.split("\n") if l.startswith("Coder:")]
    if not coder_lines:
        return "等待 Coder 提交代码..."
    last_code_block = coder_lines[-1]
    issues = []
    if "eval(" in last_code_block:
        issues.append("❌ 使用 eval 存在安全风险（可执行任意代码），建议用 ast.literal_eval 或手动解析。")
    if "递归" in last_code_block and "栈溢出" not in last_code_block:
        issues.append("⚠️ 递归方案未处理大数栈溢出，建议改为迭代。")
    if "def fib" in last_code_block and "输入校验" not in last_code_block:
        issues.append("⚠️ 缺少 n<0 的输入校验，建议开头加 if n<0: raise ValueError。")
    if "快速排序" in last_code_block:
        issues.append("ℹ️ 未做随机化 pivot，最坏O(n²)，建议选 pivot 时 random.shuffle。")
    if not issues:
        issues.append("✅ 代码风格良好，功能正确，通过审查。")
        issues.append("（如无更多修改，可输出 FINAL:）")
    if len(issues) >= 1 and issues[0].startswith("✅") and random.random() < 0.5:
        return "\n".join(issues) + f"\nFINAL: 代码已通过审查。"
    return "\n".join(issues)


class MultiAgentGroupChat:
    def __init__(self, agents: List[ConversableAgent], max_rounds: int = 6):
        self.agents = agents
        self.max_rounds = max_rounds

    def run(self, task: str, verbose: bool = True) -> str:
        history = f"任务: {task}\n"
        if verbose:
            print(f"  [多Agent协作] 任务: {task}")
            print(f"  参与角色: {', '.join(f'{a.name}({a.role})' for a in self.agents)}")
        for r in range(1, self.max_rounds + 1):
            speaker = self.agents[(r - 1) % len(self.agents)]
            msg = speaker.reply(history)
            history += f"{speaker.name}: {msg}\n"
            if verbose:
                print(f"  [Round {r}] {speaker.name}({speaker.role}):")
                for line in msg.split("\n")[:6]:
                    print(f"      {line}")
            if "FINAL:" in msg:
                final = msg.split("FINAL:", 1)[1].strip()
                if verbose:
                    print(f"  >>> 达成共识，最终结论: {final[:120]}")
                return final
        if verbose:
            print(f"  达到最大轮数，停止协作。")
        return history


# ============================================================
# 主函数
# ============================================================
if __name__ == "__main__":
    print("#" * 60)
    print("#  Agent 与工具调用 —— 完整代码演示")
    print("#  所有「LLM调用」均为规则函数模拟，零外部依赖")
    print("#" * 60)

    # ===== 注册工具（含 Schema）=====
    TOOLS = [
        FunctionTool(
            name="calc",
            description="计算数学表达式。支持 +-*/() 和 math 模块函数(sin/cos/pi...)",
            parameters={
                "type": "object",
                "properties": {"expr": {"type": "string", "description": "数学表达式"}},
                "required": ["expr"],
            },
            fn=calc,
        ),
        FunctionTool(
            name="sql_query",
            description="查询员工表 employee(id,name,dept,salary,city)，支持简化 SELECT WHERE。",
            parameters={
                "type": "object",
                "properties": {"sql": {"type": "string", "description": "SQL SELECT 语句"}},
                "required": ["sql"],
            },
            fn=sql_query,
        ),
        FunctionTool(
            name="get_weather",
            description="查询城市天气。支持：北京/上海/广州/深圳/杭州。",
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名"},
                    "date": {"type": "string", "description": "日期YYYY-MM-DD（可选）"},
                },
                "required": ["city"],
            },
            fn=get_weather,
        ),
        FunctionTool(
            name="search_web",
            description="模拟网页搜索，返回与关键词相关的摘要片段。",
            parameters={
                "type": "object",
                "properties": {"keyword": {"type": "string", "description": "搜索关键词"}},
                "required": ["keyword"],
            },
            fn=search_web,
        ),
    ]

    # ============================================================
    # (a) Function Calling Schema + JSON 校验
    # ============================================================
    print("\n" + "=" * 60)
    print("【(a) Function Calling Schema 定义 + JSON 参数校验】")
    print("=" * 60)
    validator = JSONSchemaValidator()
    for t in TOOLS:
        print(f"\n工具：{t.name}")
        print(f"  描述：{t.description[:40]}...")
        print(f"  Schema(Properties)：{list(t.parameters.get('properties', {}).keys())}")
    # 校验正确与错误参数
    valid_args = {"city": "北京"}
    invalid_args = {"date": "2026-08-08"}  # 缺 city 必填
    for args, label in [(valid_args, "✓合法参数"), (invalid_args, "✗缺必填city")]:
        errs = validator.validate(args, TOOLS[2].parameters)
        status = "通过" if not errs else "错误: " + "; ".join(errs)
        print(f"\n  [{label}] city工具 args={args} → 校验 {status}")
    # 实际调用一次工具
    print("\n工具调用示例：get_weather(city='上海')")
    print(f"  返回：{get_weather('上海')}")
    print("工具调用示例：calc('(3+5)*sin(pi/4)')")
    print(f"  返回：{calc('(3+5)*sin(pi/4)')}")

    # ============================================================
    # (b) ReAct Agent 循环
    # ============================================================
    print("\n" + "=" * 60)
    print("【(b) ReAct Agent：Thought/Action/Observation 多步循环】")
    print("=" * 60)
    react_agent = ReActAgent(TOOLS, max_steps=5)
    test_questions_react = [
        "北京和上海的人口差是多少？",
        "查询上海的天气。",
        "研发部工资大于20000的员工有哪些？",
    ]
    for q in test_questions_react:
        print(f"\n■ 问题：{q}")
        ans = react_agent.run(q, verbose=True)

    # ============================================================
    # (c) Plan-and-Solve：先规划再执行
    # ============================================================
    print("\n" + "=" * 60)
    print("【(c) Plan-and-Solve：先分解子任务再依次执行】")
    print("=" * 60)
    ps = PlanAndSolveAgent(TOOLS)
    ps_q = "北京和上海的人口差是多少？"
    print(f"\n■ 问题：{ps_q}")
    ps.run(ps_q, verbose=True)
    ps_q2 = "查询北京今天的天气情况。"
    print(f"\n■ 问题：{ps_q2}")
    ps.run(ps_q2, verbose=True)

    # ============================================================
    # (d) Tree-of-Thoughts：广度搜索
    # ============================================================
    print("\n" + "=" * 60)
    print("【(d) Tree-of-Thoughts：广度优先搜索 (B=3, D=3)】")
    print("=" * 60)
    tot = ToTAgent(breadth=3, depth=3)
    tot_q = "计算 123 + 456 等于多少？"
    print(f"\n■ 问题：{tot_q}")
    tot.solve(tot_q, verbose=True)

    # ============================================================
    # (e) Reflexion：失败反思改进
    # ============================================================
    print("\n" + "=" * 60)
    print("【(e) Reflexion：跨Episode失败后自我反思（最多3轮）】")
    print("=" * 60)
    base_react = ReActAgent(TOOLS, max_steps=3)
    reflex = ReflexionAgent(base_react, max_episodes=3)
    ref_q = "北京和上海的人口差是多少？（要求给出明确的数字差值）"
    print(f"\n■ 问题：{ref_q}")
    final_ans = reflex.run(ref_q, verbose=True)

    # ============================================================
    # (f) 记忆系统：短期 + 长期
    # ============================================================
    print("\n" + "=" * 60)
    print("【(f) 记忆系统：短期对话窗口 + 长期相似度检索】")
    print("=" * 60)
    mem = SimpleMemory(short_window=3)
    dialogs = [
        ("我是小明，在北京工作。", "你好小明！很高兴认识你。"),
        ("帮我查一下上海的天气。", "上海今天多云，29°C。"),
        ("北京和上海哪个更热？", "上海29°C > 北京26°C，上海更热。"),
        ("推荐一下周末去哪里玩。", "推荐去杭州西湖，风景优美。"),
    ]
    for u, a in dialogs:
        mem.push(u, a)
    print("已进行4轮对话，短期窗口=3：")
    print(f"短期记忆:\n{mem.recall_short()}")
    print("\n用户现在问：「我是谁？我之前问过什么关于天气的问题？」")
    recalled = mem.recall_long("我是谁 北京 上海 天气", topk=2)
    print(f"长期记忆检索 Top-2:")
    for i, t in enumerate(recalled, 1):
        print(f"  #{i}: {t[:80]}...")

    # ============================================================
    # (g) 多 Agent 协作：Coder + Reviewer
    # ============================================================
    print("\n" + "=" * 60)
    print("【(g) 多Agent协作：Coder(写代码) + Reviewer(审查) 对话】")
    print("=" * 60)
    coder = ConversableAgent("Coder", "写代码+解释", coder_persona)
    reviewer = ConversableAgent("Reviewer", "代码审查+找bug", reviewer_persona)
    group = MultiAgentGroupChat([coder, reviewer], max_rounds=5)
    for task in ["请实现一个斐波那契函数。",
                 "请实现一个简易计算器函数。"]:
        print(f"\n■ 协作任务：{task}")
        group.run(task, verbose=True)

    print("\n" + "#" * 60)
    print("#  全部演示完成 ✅")
    print("#" * 60)
