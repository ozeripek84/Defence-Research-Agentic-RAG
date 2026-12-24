"""The calculator tool: arithmetic on earlier results, written as "#2 - #1". Nothing is evaluated
except numbers, references, + - * / and brackets."""

import ast
import operator
import re

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
}


class CalculationError(Exception):
    pass


def calculate(expression: str, values: dict[int, float | None]) -> float:
    def number(match) -> str:
        value = values.get(int(match[1]))
        if value is None:
            raise CalculationError(f"step {match[1]} has no single number")
        return f"({value!r})"

    def evaluate(node) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](evaluate(node.operand))
        raise CalculationError("only + - * / and brackets are allowed")

    try:
        result = evaluate(ast.parse(re.sub(r"#(\d+)", number, expression), mode="eval").body)
    except (SyntaxError, ZeroDivisionError, TypeError, RecursionError) as e:
        raise CalculationError(str(e)) from e
    return round(result, 4)
