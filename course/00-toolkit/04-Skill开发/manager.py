import os
import re
from typing import Optional
from dataclasses import dataclass, field


@dataclass
class SkillInfo:
    name: str
    description: str
    file_path: str
    body: str = ""
    metadata: dict = field(default_factory=dict)


def parse_skill_md(file_path: str) -> Optional[SkillInfo]:
    """解析 SKILL.md 文件，提取 frontmatter 和正文。"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
    except (IOError, OSError):
        return None

    if not content.startswith("---"):
        return None

    parts = content.split("---", 2)
    if len(parts) < 3:
        return None

    frontmatter = parts[1].strip()
    body = parts[2].strip()

    meta = {}
    current_key = None
    for line in frontmatter.split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line and not line.startswith(" ") and not line.startswith("-"):
            key, _, value = line.partition(":")
            current_key = key.strip()
            meta[current_key] = value.strip().strip('"').strip("'")
        elif current_key and line.startswith("-"):
            if isinstance(meta[current_key], list):
                meta[current_key].append(line[1:].strip().strip('"').strip("'"))
            else:
                meta[current_key] = [line[1:].strip().strip('"').strip("'")]

    name = meta.get("name", "")
    description = meta.get("description", "")

    if not name:
        return None

    return SkillInfo(
        name=name,
        description=description,
        file_path=file_path,
        body=body,
        metadata=meta,
    )


class SkillManager:
    """Skill 管理器：扫描、加载、索引 Skills。"""

    def __init__(self, skills_dir: str = ".trae/skills"):
        self.skills_dir = skills_dir
        self._skills: dict[str, SkillInfo] = {}

    def scan(self) -> list[str]:
        """扫描 skills 目录，返回发现的 skill 名称列表。"""
        discovered = []
        if not os.path.isdir(self.skills_dir):
            return discovered

        for entry in os.listdir(self.skills_dir):
            skill_dir = os.path.join(self.skills_dir, entry)
            if not os.path.isdir(skill_dir):
                continue
            skill_md = os.path.join(skill_dir, "SKILL.md")
            if os.path.isfile(skill_md):
                discovered.append(entry)
        return discovered

    def load(self) -> dict[str, SkillInfo]:
        """加载所有 Skill 并建立索引。"""
        self._skills.clear()
        discovered = self.scan()

        for skill_name in discovered:
            skill_dir = os.path.join(self.skills_dir, skill_name)
            skill_md = os.path.join(skill_dir, "SKILL.md")
            info = parse_skill_md(skill_md)
            if info:
                self._skills[info.name] = info

        return self._skills

    def get_skill(self, name: str) -> Optional[SkillInfo]:
        """按名称获取 Skill。"""
        return self._skills.get(name)

    def get_all_skills(self) -> dict[str, SkillInfo]:
        """获取所有已加载的 Skill。"""
        return self._skills.copy()

    def skill_count(self) -> int:
        """返回已加载的 Skill 数量。"""
        return len(self._skills)

    def reload(self) -> dict[str, SkillInfo]:
        """重新加载所有 Skill。"""
        return self.load()

    def create_skill_dir(self, name: str) -> str:
        """创建新的 Skill 目录结构。"""
        skill_dir = os.path.join(self.skills_dir, name)
        os.makedirs(skill_dir, exist_ok=True)
        return skill_dir