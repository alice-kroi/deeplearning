import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from manager import SkillManager, SkillInfo, parse_skill_md
from validator import SkillValidator, ValidationError, ValidationResult
from scaffolder import SkillScaffolder, SKILL_TEMPLATE
from matcher import SkillMatcher


def demo_scaffold():
    print("=" * 60)
    print("第一部分：Skill 脚手架生成")
    print("=" * 60)

    scaffolder = SkillScaffolder()

    skills_dir = os.path.join(os.path.dirname(__file__), "demo_skills")

    skill_configs = [
        {
            "name": "code-reviewer",
            "description": "对合并请求和代码差异执行结构化代码审查，反馈质量、正确性和最佳实践。当用户要求审查代码、检查MR/PR diff、评审代码变更时调用。",
        },
        {
            "name": "doc-sync-updater",
            "description": "当代码接口修改或新增功能导致说明文档与代码不一致时，自动检测差异并更新原始文档。当用户修改代码接口、新增功能、需要同步更新文档时调用。",
        },
        {
            "name": "test-generator",
            "description": "根据代码生成单元测试和集成测试用例，覆盖关键路径和边界条件。当用户要求生成测试、创建测试用例、提高覆盖率时调用。",
        },
    ]

    for config in skill_configs:
        print(f"\n[生成] {config['name']}")
        content = scaffolder.generate(config["name"], config["description"])
        lines = content.split("\n")
        print(f"  总行数: {len(lines)}")
        print(f"  前5行预览:")
        for line in lines[:5]:
            print(f"    {line}")

        file_path = scaffolder.create_file(skills_dir, config["name"], config["description"])
        print(f"  已保存到: {file_path}")

    return skills_dir, skill_configs


def demo_validate(skills_dir: str, skill_configs: list):
    print("\n" + "=" * 60)
    print("第二部分：Skill 校验")
    print("=" * 60)

    validator = SkillValidator()

    print("\n[1] 校验已生成的 Skills")
    for config in skill_configs:
        result = validator.validate(config["name"], config["description"])
        status = "✓ 有效" if result.valid else "✗ 无效"
        print(f"\n  {config['name']}: {status}")
        for error in result.errors:
            icon = "⚠️" if error.level == "warning" else "❌"
            print(f"    {icon} [{error.level}] {error.message}")

    print("\n[2] 校验无效的 Skill（故意触发错误）")
    invalid_cases = [
        ("", "空名称"),
        ("Bad Name", "含大写和空格"),
        ("ab", "名称过短"),
        ("good-name", ""),
        ("good-name", "过短"),
        ("good-name", "这个描述非常详细地说明了该技能的能力范围和适用场景，同时包含了what和when两个关键要素来确保良好的匹配效果" * 5),
    ]

    for name, desc in invalid_cases:
        result = validator.validate(name, desc)
        status = "✓ 通过" if result.valid else "✗ 未通过"
        print(f"\n  name='{name[:30]}...', desc='{desc[:30]}...': {status}")
        for error in result.errors:
            icon = "⚠️" if error.level == "warning" else "❌"
            print(f"    {icon} [{error.level}] {error.message}")


def demo_manager(skills_dir: str):
    print("\n" + "=" * 60)
    print("第三部分：Skill 管理器")
    print("=" * 60)

    manager = SkillManager(skills_dir)

    print("\n[1] 扫描 Skills 目录")
    discovered = manager.scan()
    print(f"  发现 {len(discovered)} 个 Skill:")
    for name in discovered:
        print(f"    - {name}")

    print("\n[2] 加载所有 Skills")
    skills = manager.load()
    print(f"  已加载 {manager.skill_count()} 个 Skill")
    for name, info in skills.items():
        print(f"    [{name}]")
        print(f"      描述: {info.description[:60]}...")
        print(f"      文件: {info.file_path}")

    print("\n[3] 重新加载（验证 reload 功能）")
    skills = manager.reload()
    print(f"  重新加载完成: {manager.skill_count()} 个 Skill")

    return manager


def demo_matcher(skills_dir: str):
    print("\n" + "=" * 60)
    print("第四部分：Skill 匹配（TF-IDF）")
    print("=" * 60)

    manager = SkillManager(skills_dir)
    skills = manager.load()

    matcher = SkillMatcher()
    skill_dicts = {name: {
        "name": info.name,
        "description": info.description,
        "body": info.body,
    } for name, info in skills.items()}
    matcher.index_skills(skill_dicts)

    queries = [
        "帮我审查这个合并请求的代码差异",
        "帮我更新一下API文档",
        "生成单元测试用例",
        "检查代码质量",
        "数据同步",
    ]

    for query in queries:
        print(f"\n查询: '{query}'")
        results = matcher.match(query, top_k=3)
        for skill_name, score in results:
            explanation = matcher.explain_match(query, skill_name)
            matched = explanation.get("matched_tokens", [])
            print(f"  {skill_name}: 分数={score:.4f}, 匹配词={matched[:5]}")

    print("\n[匹配对比] 好 description vs 差 description")
    good_skill = skill_dicts.get("code-reviewer", {})
    bad_description = "代码"

    test_query = "帮我审查这个合并请求"

    good_result = matcher._tfidf_score(
        matcher._tokenize(test_query),
        matcher._tokenize(good_skill.get("description", "")),
    )
    bad_result = matcher._tfidf_score(
        matcher._tokenize(test_query),
        matcher._tokenize(bad_description),
    )

    print(f"  好 description TF-IDF 分数: {good_result:.4f}")
    print(f"  差 description TF-IDF 分数: {bad_result:.4f}")
    print(f"  差异倍数: {good_result / max(bad_result, 0.001):.1f}x")


def main():
    print("=" * 60)
    print("课程04：Skill 开发 - 演示程序")
    print("=" * 60)

    skills_dir, skill_configs = demo_scaffold()
    demo_validate(skills_dir, skill_configs)
    demo_manager(skills_dir)
    demo_matcher(skills_dir)

    print("\n清理临时文件...")
    import shutil
    if os.path.exists(skills_dir):
        shutil.rmtree(skills_dir)

    print("\n" + "=" * 60)
    print("所有演示完成！")
    print("=" * 60)
    print("\n核心要点回顾:")
    print("  1. Skill = SKILL.md 文件 + YAML frontmatter 元数据")
    print("  2. 核心字段: name (唯一), description (what + when)")
    print("  3. description 质量直接决定触发率")
    print("  4. 工程工具链: Manager + Validator + Scaffolder + Matcher")
    print("  5. 匹配算法: 关键词重叠 + TF-IDF 加权")


if __name__ == "__main__":
    main()