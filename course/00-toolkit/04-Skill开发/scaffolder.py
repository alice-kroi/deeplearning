import os
from typing import Optional


SKILL_TEMPLATE = """---
name: "{name}"
description: "{description}"
---

# {title}

## When to Invoke

<!-- 在此描述触发场景：用户可能使用的意图关键词 -->

- 场景1描述
- 场景2描述

## Procedure

1. 第一步：收集相关上下文信息
2. 第二步：分析需求并制定执行计划
3. 第三步：按计划执行操作
4. 第四步：验证结果并输出

## Output Format

<!-- 描述期望的输出格式 -->

```
输出模板...
```

## Examples

### 示例 1

**输入**: 用户的典型请求

**输出**: 期望的输出结果

### 示例 2

**输入**: 另一种请求场景

**输出**: 对应的输出结果
"""


class SkillScaffolder:
    """Skill 脚手架：根据模板生成 SKILL.md 文件。"""

    def __init__(self, template: str = SKILL_TEMPLATE):
        self.template = template

    def generate(
        self,
        name: str,
        description: str,
        title: Optional[str] = None,
    ) -> str:
        """生成完整的 SKILL.md 内容。"""
        if title is None:
            title = name.replace("-", " ").title()

        return self.template.format(
            name=name,
            description=description,
            title=title,
        )

    def create_file(
        self,
        skills_dir: str,
        name: str,
        description: str,
        title: Optional[str] = None,
    ) -> str:
        """创建 SKILL.md 文件。"""
        skill_dir = os.path.join(skills_dir, name)
        os.makedirs(skill_dir, exist_ok=True)
        file_path = os.path.join(skill_dir, "SKILL.md")

        content = self.generate(name, description, title)

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)

        return file_path

    def generate_custom(
        self,
        name: str,
        description: str,
        sections: Optional[list[str]] = None,
    ) -> str:
        """生成自定义章节结构的 SKILL.md。"""
        if sections is None:
            sections = ["When to Invoke", "Procedure", "Output Format", "Examples"]

        title = name.replace("-", " ").title()

        body_parts = [f"# {title}\n"]

        for section in sections:
            body_parts.append(f"## {section}\n")
            body_parts.append(f"<!-- {section} 内容 -->\n")

        frontmatter = f"""---
name: "{name}"
description: "{description}"
---"""

        return frontmatter + "\n\n" + "\n".join(body_parts)