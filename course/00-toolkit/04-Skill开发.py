# -*- coding: utf-8 -*-
"""
Skill 开发 - 可运行代码演示
包含：
  - SkillManager      : 扫描 .trae/skills/ 目录、加载 SKILL.md、解析 frontmatter、建立索引
  - SkillValidator    : 校验 SKILL.md 格式（name 唯一、description 含 what+when、长度合规）
  - SkillScaffolder   : 给定 name+description+purpose，生成完整 SKILL.md（frontmatter + 模板正文）
  - SkillMatcher       : 给定用户查询，用关键词重叠 + 简化 TF-IDF 打分，返回 top-k 候选
所有"LLM 调用"为规则模拟，纯标准库实现，CPU 友好，无网络下载。
运行：python 04-Skill开发.py
"""
import os
import re
import math
import shutil
import tempfile
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field


# ============================================================
# 数据结构
# ============================================================
@dataclass
class SkillInfo:
    """一个 Skill 的解析结果"""
    name: str                       # Skill 唯一标识
    description: str                # frontmatter 中的 description
    body: str                       # 正文（去 frontmatter 后的 Markdown）
    raw_path: str                   # SKILL.md 绝对路径
    raw_content: str                # 原始文件全文

    def to_summary(self) -> str:
        desc_preview = self.description if len(self.description) <= 60 else self.description[:57] + "..."
        return f"[{self.name}] {desc_preview}"


# ============================================================
# (a) SkillManager：扫描 + 加载 + 索引
# ============================================================
class SkillManager:
    """
    扫描指定根目录下所有 SKILL.md，解析 frontmatter，构建 name -> SkillInfo 索引。
    目录约定：<root>/<skill_name>/SKILL.md
    """

    def __init__(self, skills_root: str):
        self.skills_root = skills_root
        self._registry: Dict[str, SkillInfo] = {}

    # -------- 扫描加载 --------
    def scan(self) -> List[SkillInfo]:
        """扫描 skills_root 下所有子目录的 SKILL.md，返回加载成功的 SkillInfo 列表"""
        loaded: List[SkillInfo] = []
        if not os.path.isdir(self.skills_root):
            self._registry.clear()
            return loaded
        for entry in sorted(os.listdir(self.skills_root)):
            sub_dir = os.path.join(self.skills_root, entry)
            skill_file = os.path.join(sub_dir, "SKILL.md")
            if not os.path.isfile(skill_file):
                continue
            try:
                info = self._parse_skill_file(skill_file)
                if info is not None:
                    self._registry[info.name] = info
                    loaded.append(info)
            except Exception as e:
                print(f"  [警告] 解析失败 {skill_file}: {e}")
        return loaded

    def _parse_skill_file(self, path: str) -> Optional[SkillInfo]:
        """解析单个 SKILL.md：拆分 frontmatter 与正文"""
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        fm, body = self._split_frontmatter(content)
        if fm is None:
            return None
        name = fm.get("name", "").strip().strip('"').strip("'")
        description = fm.get("description", "").strip().strip('"').strip("'")
        if not name:
            return None
        return SkillInfo(name=name, description=description, body=body,
                         raw_path=path, raw_content=content)

    @staticmethod
    def _split_frontmatter(content: str) -> Tuple[Optional[Dict[str, str]], str]:
        """用简易 YAML 解析拆分 frontmatter（仅支持 key: value 单行）"""
        if not content.startswith("---"):
            return None, content
        # 找第二个 --- 作为 frontmatter 结束
        end = content.find("\n---", 3)
        if end == -1:
            return None, content
        fm_text = content[3:end].strip()
        body = content[end + 4:].lstrip("\n")
        fm: Dict[str, str] = {}
        for line in fm_text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" in line:
                k, _, v = line.partition(":")
                fm[k.strip()] = v.strip()
        return fm, body

    # -------- 索引查询 --------
    def get(self, name: str) -> Optional[SkillInfo]:
        return self._registry.get(name)

    def all_skills(self) -> List[SkillInfo]:
        return list(self._registry.values())

    def names(self) -> List[str]:
        return sorted(self._registry.keys())

    def __len__(self) -> int:
        return len(self._registry)


# ============================================================
# (b) SkillValidator：校验 SKILL.md 格式
# ============================================================
class SkillValidator:
    """
    校验 SKILL.md：
      1) name 非空且全局唯一
      2) description 同时包含 what（做什么）与 when（何时用）信号
      3) description 长度 <= 200 字符
      4) 正文非空且包含至少一个二级标题
    """

    # when 信号词：出现这些词之一视为"描述了触发条件"
    WHEN_KEYWORDS = (
        "when", "当", "时调用", "适用于", "用于", "时使用",
        "invoke when", "trigger", "触发", "场景",
    )

    MAX_DESC_LEN = 200

    def __init__(self):
        self._seen_names: Dict[str, str] = {}   # name -> 出现路径

    def validate(self, info: SkillInfo) -> Dict[str, Any]:
        """返回校验报告：{valid, errors:[...], warnings:[...]}"""
        errors: List[str] = []
        warnings: List[str] = []

        # 1) name 非空
        if not info.name:
            errors.append("name 为空")
        else:
            # 2) name 唯一
            if info.name in self._seen_names:
                errors.append(f"name 重复：'{info.name}' 已出现在 {self._seen_names[info.name]}")
            else:
                self._seen_names[info.name] = info.raw_path

        # 3) description 非空
        if not info.description:
            errors.append("description 为空")
        else:
            # 4) description 含 when 信号
            has_when = any(kw in info.description.lower() for kw in self.WHEN_KEYWORDS)
            if not has_when:
                errors.append("description 缺少 when 触发条件（未出现 when/当/适用于 等信号词）")
            # 5) description 含 what（长度至少 > 4 字符，避免只有"代码审查"这种过短描述）
            if len(info.description) < 8:
                warnings.append("description 过短，建议补充 what 与 when 细节")
            # 6) 长度合规
            if len(info.description) > self.MAX_DESC_LEN:
                warnings.append(
                    f"description 长度 {len(info.description)} > {self.MAX_DESC_LEN}，建议精简"
                )

        # 7) 正文非空且有标题
        if not info.body.strip():
            errors.append("正文为空")
        elif "#" not in info.body:
            warnings.append("正文缺少 Markdown 标题，建议组织为 When/Procedure/Output/Examples")

        return {"valid": len(errors) == 0, "errors": errors, "warnings": warnings}

    def validate_batch(self, skills: List[SkillInfo]) -> List[Dict[str, Any]]:
        return [self.validate(s) for s in skills]


# ============================================================
# (c) SkillScaffolder：生成 SKILL.md
# ============================================================
class SkillScaffolder:
    """
    给定 name + description + purpose，生成完整的 SKILL.md 文件。
    description 若不含 when 信号，会自动补一个通用触发条件。
    """

    TEMPLATE = """\
---
name: "{name}"
description: "{description}"
---

# {title}

## When to Invoke
{when_text}

## Procedure
{procedure_text}

## Output Format
{output_text}

## Examples
{examples_text}
"""

    DEFAULT_WHEN = (
        "当用户的请求语义与本 Skill 的 description 匹配时调用。\n"
        "典型触发意图包括：代码审查、审查 MR/PR、检查 diff。"
    )
    DEFAULT_PROCEDURE = (
        "1. 收集任务所需的上下文（diff、相关文件、需求说明）\n"
        "2. 按维度逐项检查（正确性 / 安全性 / 可读性 / 性能）\n"
        "3. 汇总为结构化反馈，按严重程度分级"
    )
    DEFAULT_OUTPUT = (
        "```\n[严重程度] 维度: 问题描述 -> 建议修改\n"
        "[INFO] 可读性: 函数过长 -> 拆分为子函数\n```"
    )
    DEFAULT_EXAMPLES = (
        "### 示例 1\n输入: 用户请求审查一段 diff\n输出: 结构化审查报告\n"
        "### 示例 2\n输入: 用户要求检查 MR\n输出: 按 4 维度列出的反馈清单"
    )

    def __init__(self, name: str, description: str, purpose: str = ""):
        self.name = name
        self.description = self._ensure_when(description)
        self.purpose = purpose or "为 AI 提供结构化执行流程"

    def _ensure_when(self, desc: str) -> str:
        """若 description 缺 when 信号，自动补一句触发条件"""
        when_signals = ("when", "当", "时调用", "适用于", "时使用", "触发", "场景")
        if any(s in desc.lower() for s in when_signals):
            return desc
        return desc.rstrip("。.") + "。当用户的相关请求匹配此能力时调用。"

    @property
    def title(self) -> str:
        """name 转标题：kebab-case -> Title Case"""
        return " ".join(p.capitalize() for p in self.name.split("-"))

    def generate(self) -> str:
        """生成完整 SKILL.md 内容"""
        return self.TEMPLATE.format(
            name=self.name,
            description=self.description,
            title=self.title,
            when_text=self.DEFAULT_WHEN,
            procedure_text=self.DEFAULT_PROCEDURE,
            output_text=self.DEFAULT_OUTPUT,
            examples_text=self.DEFAULT_EXAMPLES,
        )

    def write_to(self, skills_root: str) -> str:
        """生成并写入 <skills_root>/<name>/SKILL.md，返回文件路径"""
        skill_dir = os.path.join(skills_root, self.name)
        os.makedirs(skill_dir, exist_ok=True)
        path = os.path.join(skill_dir, "SKILL.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.generate())
        return path


# ============================================================
# (d) SkillMatcher：description 匹配打分
# ============================================================
class SkillMatcher:
    """
    用关键词重叠 + 简化 TF-IDF 对用户查询与各 Skill 的 description 打分。
    最终分数 = α * overlap + (1-α) * tfidf，α 默认 0.5。
    """

    # 停用词（中英混合，简化处理）
    STOPWORDS = set("的 了 是 在 和 与 及 或 我 你 他 她 我们 你们 他们 a an the is are was were "
                    "to of in on for with and or not this that help me please".split())

    def __init__(self, skills: List[SkillInfo], alpha: float = 0.5):
        self.skills = skills
        self.alpha = alpha
        self._tokenized = [self._tokenize(s.description) for s in skills]
        self._n_docs = len(skills)
        self._df = self._build_df()
        # 文档频率平滑：避免除零

    # -------- 分词 --------
    @classmethod
    def _tokenize(cls, text: str) -> List[str]:
        """极简分词：英文按非字母数字切分，中文按字切分（去掉停用词）"""
        tokens: List[str] = []
        # 英文：连续字母数字
        for m in re.findall(r"[A-Za-z0-9_]+", text.lower()):
            if m not in cls.STOPWORDS and len(m) > 1:
                tokens.append(m)
        # 中文：连续汉字按字（也可按 2-gram，这里简化为单字）
        for ch in text:
            if "\u4e00" <= ch <= "\u9fff":
                tokens.append(ch)
        return tokens

    # -------- 文档频率 --------
    def _build_df(self) -> Dict[str, int]:
        df: Dict[str, int] = {}
        for toks in self._tokenized:
            for term in set(toks):
                df[term] = df.get(term, 0) + 1
        return df

    # -------- 打分 --------
    def _overlap_score(self, query_tokens: List[str], desc_tokens: List[str]) -> float:
        """Jaccard 重叠分数"""
        q = set(query_tokens)
        d = set(desc_tokens)
        if not q or not d:
            return 0.0
        inter = len(q & d)
        union = len(q | d)
        return inter / union if union else 0.0

    def _tfidf_score(self, query_tokens: List[str], desc_tokens: List[str]) -> float:
        """查询词在 description 上的 TF-IDF 之和（按长度归一化）"""
        if not query_tokens or not desc_tokens:
            return 0.0
        score = 0.0
        for term in set(query_tokens):
            tf = desc_tokens.count(term)
            if tf == 0:
                continue
            df = self._df.get(term, 0)
            # 平滑 idf
            idf = math.log((1 + self._n_docs) / (1 + df)) + 1.0
            score += tf * idf
        # 按描述长度归一化，避免长描述天然占优
        return score / (math.sqrt(len(desc_tokens)) + 1e-6)

    def match(self, query: str, top_k: int = 3) -> List[Tuple[SkillInfo, float, Dict[str, float]]]:
        """
        对查询打分，返回 top-k [(skill, total_score, detail)]。
        detail 含 overlap 与 tfidf 分项。
        """
        q_tokens = self._tokenize(query)
        results: List[Tuple[SkillInfo, float, Dict[str, float]]] = []
        for skill, desc_tokens in zip(self.skills, self._tokenized):
            overlap = self._overlap_score(q_tokens, desc_tokens)
            tfidf = self._tfidf_score(q_tokens, desc_tokens)
            total = self.alpha * overlap + (1.0 - self.alpha) * tfidf
            results.append((skill, total, {"overlap": overlap, "tfidf": tfidf}))
        # 按总分降序
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]


# ============================================================
# 演示主流程
# ============================================================
def print_section(title: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def demo_scaffold_validate_load_match():
    """演示：生成 -> 校验 -> 加载索引 -> 匹配 的完整链路"""
    tmp_root = tempfile.mkdtemp(prefix="skills_demo_")
    try:
        # ---------- 1) 用 Scaffolder 生成 code-reviewer skill ----------
        print_section("1. 用 SkillScaffolder 生成 code-reviewer")
        scaffolder = SkillScaffolder(
            name="code-reviewer",
            description=(
                "执行代码审查任务，适用于审查合并请求和代码差异，"
                "提供关于代码质量、正确性和最佳实践的结构化反馈。"
                "当用户要求审查代码、审查 MR/PR、检查 diff 时调用。"
            ),
            purpose="让 AI 按结构化维度输出代码审查报告",
        )
        skill_path = scaffolder.write_to(tmp_root)
        print(f"生成路径: {skill_path}")
        print("生成的 SKILL.md 内容预览（前 20 行）:")
        print("-" * 60)
        with open(skill_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f.readlines()[:20], 1):
                print(f"  {i:>2} | {line}", end="" if line.endswith("\n") else "\n")
        print("-" * 60)

        # ---------- 2) 用 Validator 校验 ----------
        print_section("2. 用 SkillValidator 校验")
        manager = SkillManager(tmp_root)
        loaded = manager.scan()
        print(f"加载到 {len(loaded)} 个 Skill: {manager.names()}")
        validator = SkillValidator()
        for info in loaded:
            report = validator.validate(info)
            status = "通过 ✅" if report["valid"] else "失败 ❌"
            print(f"\n  Skill: {info.name}")
            print(f"  校验: {status}")
            if report["errors"]:
                for e in report["errors"]:
                    print(f"    - 错误: {e}")
            if report["warnings"]:
                for w in report["warnings"]:
                    print(f"    - 警告: {w}")
            if report["valid"] and not report["warnings"]:
                print("    - 无错误无警告")

        # ---------- 3) 匹配测试 ----------
        print_section("3. 用 SkillMatcher 匹配测试查询")
        matcher = SkillMatcher(loaded, alpha=0.5)
        test_queries = [
            "帮我审查这个合并请求的代码差异",
            "review my pull request for code quality",
            "请检查这段 diff 是否有安全问题",
            "今天天气怎么样",  # 无关查询
        ]
        for q in test_queries:
            print(f"\n  查询: {q!r}")
            top = matcher.match(q, top_k=3)
            for skill, score, detail in top:
                if score < 0.01:
                    continue
                print(f"    -> {skill.name:<16} 总分={score:.4f}  "
                      f"(overlap={detail['overlap']:.3f}, tfidf={detail['tfidf']:.3f})")
            if all(s < 0.01 for _, s, _ in top):
                print("    -> 无匹配（分数均低于阈值）")

        return tmp_root
    except Exception:
        # 出错也清理
        shutil.rmtree(tmp_root, ignore_errors=True)
        raise


def demo_good_vs_bad_description():
    """对比好 description 与差 description 的匹配分数差异"""
    print_section("4. description 质量对匹配的影响（好 vs 差）")
    # 构造两个 Skill：一好一差
    good = SkillInfo(
        name="code-reviewer-good",
        description=(
            "执行代码审查任务，适用于审查合并请求和代码差异，"
            "提供质量/正确性/最佳实践反馈。当用户要求审查代码、检查 MR/PR diff 时调用。"
        ),
        body="# code-reviewer-good\n## When to Invoke\n审查代码时",
        raw_path="<good>", raw_content="",
    )
    bad = SkillInfo(
        name="code-reviewer-bad",
        description="代码审查",  # 只有 what，无 when，过短
        body="# code-reviewer-bad\n## When\n",
        raw_path="<bad>", raw_content="",
    )
    matcher = SkillMatcher([good, bad], alpha=0.5)
    queries = [
        "帮我审查这个合并请求的代码差异",
        "请检查 MR 的 diff 是否有问题",
        "review my pull request",
    ]
    for q in queries:
        print(f"\n  查询: {q!r}")
        for skill, score, detail in matcher.match(q, top_k=2):
            tag = "好" if skill.name.endswith("good") else "差"
            print(f"    [{tag}描述] {skill.name:<22} 总分={score:.4f}  "
                  f"(overlap={detail['overlap']:.3f}, tfidf={detail['tfidf']:.3f})")
    print("\n  结论：好 description（含 what+when+关键词）分数远高于差 description，")
    print("        说明 description 质量直接决定 Skill 是否能被正确触发。")


def demo_multi_skill_registry():
    """演示多个 Skill 共存时的索引与匹配"""
    print_section("5. 多 Skill 索引与匹配（3 个语义相近的 Skill）")
    tmp_root = tempfile.mkdtemp(prefix="skills_multi_")
    try:
        specs = [
            ("code-reviewer", "执行代码审查，适用于审查合并请求和代码差异，反馈质量与最佳实践。当用户要求审查代码、Review MR/PR、检查 diff 时调用。"),
            ("bug-fixer", "诊断并修复代码缺陷。当用户报告 bug、要求修复错误、排查异常堆栈、定位 crash 时调用。"),
            ("test-generator", "为代码生成单元测试与测试用例。当用户要求写测试、生成 test case、补充覆盖率、写 pytest 时调用。"),
        ]
        for name, desc in specs:
            SkillScaffolder(name=name, description=desc).write_to(tmp_root)
        manager = SkillManager(tmp_root)
        loaded = manager.scan()
        print(f"索引 Skill 数量: {len(loaded)}")
        for s in loaded:
            print(f"  - {s.to_summary()}")
        # 用一组查询验证每个 Skill 被正确命中
        matcher = SkillMatcher(loaded, alpha=0.5)
        probes = [
            ("审查这段 diff 有没有问题", "code-reviewer"),
            ("这个 bug 怎么修，帮我看看异常堆栈", "bug-fixer"),
            ("帮我给这个函数写几个测试用例", "test-generator"),
        ]
        print("\n  匹配验证：")
        for q, expect in probes:
            top = matcher.match(q, top_k=1)
            hit = top[0][0].name if top else "(无)"
            ok = "✅" if hit == expect else "❌"
            score = top[0][1] if top else 0.0
            print(f"    {ok} 查询={q!r:40} 期望={expect:<16} 实际={hit:<16} 分数={score:.4f}")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main():
    print("=" * 60)
    print("  Skill 开发 - 可运行代码演示")
    print("  本程序用纯 Python 标准库模拟 Skill 工程工具链")
    print("=" * 60)

    # 演示 1-3：生成 -> 校验 -> 匹配
    demo_scaffold_validate_load_match()

    # 演示 4：description 质量对比
    demo_good_vs_bad_description()

    # 演示 5：多 Skill 索引与匹配
    demo_multi_skill_registry()

    print("\n" + "=" * 60)
    print("  全部演示完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
