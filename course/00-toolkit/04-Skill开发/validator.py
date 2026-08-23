import re
from typing import Optional
from dataclasses import dataclass


@dataclass
class ValidationError:
    level: str
    message: str
    field: str = ""


@dataclass
class ValidationResult:
    valid: bool
    errors: list[ValidationError]


class SkillValidator:
    """Skill 校验器：验证 SKILL.md 格式合规性。"""

    MAX_DESCRIPTION_LENGTH = 300
    MIN_DESCRIPTION_LENGTH = 10

    def __init__(self):
        self._reserved_names = set()

    def validate(self, name: str, description: str, body: str = "") -> ValidationResult:
        """校验 Skill 的 name 和 description。"""
        errors = []

        name_errors = self._validate_name(name)
        errors.extend(name_errors)

        desc_errors = self._validate_description(description)
        errors.extend(desc_errors)

        if body:
            body_errors = self._validate_body(body)
            errors.extend(body_errors)

        has_critical = any(e.level == "error" for e in errors)
        return ValidationResult(valid=not has_critical, errors=errors)

    def _validate_name(self, name: str) -> list[ValidationError]:
        errors = []

        if not name or not name.strip():
            errors.append(ValidationError("error", "name 不能为空", "name"))
        elif len(name) > 100:
            errors.append(ValidationError("error", f"name 过长 ({len(name)} > 100)", "name"))
        elif not re.match(r'^[a-z][a-z0-9\-]*$', name):
            errors.append(ValidationError(
                "error",
                f"name 必须以字母开头，只包含小写字母、数字和连字符: '{name}'",
                "name",
            ))
        elif name in self._reserved_names:
            errors.append(ValidationError("error", f"name '{name}' 已被预留", "name"))

        return errors

    def _validate_description(self, description: str) -> list[ValidationError]:
        errors = []

        if not description or not description.strip():
            errors.append(ValidationError("error", "description 不能为空", "description"))
        else:
            desc_len = len(description)
            if desc_len < self.MIN_DESCRIPTION_LENGTH:
                errors.append(ValidationError(
                    "warning",
                    f"description 过短 ({desc_len} < {self.MIN_DESCRIPTION_LENGTH})，建议包含更多描述",
                    "description",
                ))
            elif desc_len > self.MAX_DESCRIPTION_LENGTH:
                errors.append(ValidationError(
                    "warning",
                    f"description 过长 ({desc_len} > {self.MAX_DESCRIPTION_LENGTH})，建议精简",
                    "description",
                ))

            has_what = self._check_has_what(description)
            has_when = self._check_has_when(description)

            if not has_what:
                errors.append(ValidationError(
                    "warning",
                    "description 建议包含 what（做什么），说明 Skill 的能力",
                    "description",
                ))
            if not has_when:
                errors.append(ValidationError(
                    "warning",
                    "description 建议包含 when（何时用），说明触发条件",
                    "description",
                ))

        return errors

    def _check_has_what(self, description: str) -> bool:
        what_keywords = ["执行", "处理", "生成", "审查", "分析", "检查", "创建",
                        "review", "generate", "analyze", "check", "create",
                        "code", "代码", "文档", "数据", "测试", "debug"]
        return any(kw in description.lower() for kw in what_keywords)

    def _check_has_when(self, description: str) -> bool:
        when_keywords = ["当", "在", "适用于", "用于", "when", "适用", "触发",
                         "用户", "请求", "需要", "调用"]
        return any(kw in description.lower() for kw in when_keywords)

    def _validate_body(self, body: str) -> list[ValidationError]:
        errors = []

        if len(body) < 50:
            errors.append(ValidationError(
                "warning",
                "正文内容过短，建议至少 50 字符",
                "body",
            ))

        has_procedure = bool(re.search(r'(?i)(procedure|步骤|step|流程)', body))
        has_example = bool(re.search(r'(?i)(example|示例|样例|```)', body))

        if not has_procedure:
            errors.append(ValidationError(
                "warning",
                "正文建议包含 Procedure/步骤 部分",
                "body",
            ))
        if not has_example:
            errors.append(ValidationError(
                "warning",
                "正文建议包含 Example/示例 部分",
                "body",
            ))

        return errors

    def check_name_uniqueness(self, name: str, existing_names: set[str]) -> ValidationResult:
        """检查 name 是否唯一。"""
        if name in existing_names:
            return ValidationResult(
                valid=False,
                errors=[ValidationError("error", f"name '{name}' 与已有 Skill 冲突", "name")],
            )
        return ValidationResult(valid=True, errors=[])

    def set_reserved_names(self, names: list[str]) -> None:
        """设置预留的 name 列表。"""
        self._reserved_names = set(names)