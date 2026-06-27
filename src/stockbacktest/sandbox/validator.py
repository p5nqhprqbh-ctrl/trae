"""AST 静态校验:检查策略代码导入白名单与危险调用。"""
import ast

from pydantic import BaseModel

# 允许导入的模块白名单
_ALLOWED_MODULES = {
    "numpy", "np",
    "pandas", "pd",
    "stockbacktest",
    "math",
    "statistics",
    "datetime",
    "typing",
    "dataclasses",
}

# 禁止的内置函数
_FORBIDDEN_BUILTINS = {"exec", "eval", "compile", "open", "__import__", "globals", "locals"}


class ValidationResult(BaseModel):
    """校验结果。"""
    passed: bool
    errors: list[str] = []


class ASTValidator:
    """静态分析策略代码,拒绝危险导入与调用。

    规则:
        1. 语法必须正确
        2. import 的模块必须在白名单
        3. 禁止调用 exec/eval/open 等危险内置
        4. 必须有至少一个类继承 Strategy
    """

    def validate(self, code: str) -> ValidationResult:
        errors: list[str] = []

        # 1. 语法检查
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return ValidationResult(passed=False, errors=[f"Syntax error: {e}"])

        # 2. 遍历 AST
        has_strategy_subclass = False
        for node in ast.walk(tree):
            # import 检查
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] not in _ALLOWED_MODULES:
                        errors.append(f"禁止导入模块: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.split(".")[0] not in _ALLOWED_MODULES:
                    errors.append(f"禁止导入模块: {node.module}")
            # 危险内置调用
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in _FORBIDDEN_BUILTINS:
                    errors.append(f"禁止调用内置函数: {func.id}")
            # 类继承检查
            elif isinstance(node, ast.ClassDef):
                for base in node.bases:
                    if isinstance(base, ast.Name) and base.id == "Strategy":
                        has_strategy_subclass = True
                    elif isinstance(base, ast.Attribute) and base.attr == "Strategy":
                        has_strategy_subclass = True

        if not has_strategy_subclass:
            errors.append("策略代码必须包含一个继承 Strategy 的类")

        return ValidationResult(passed=len(errors) == 0, errors=errors)
