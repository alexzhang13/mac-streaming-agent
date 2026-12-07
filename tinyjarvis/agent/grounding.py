"""Bounded arithmetic for local grounding notes. No eval, file access, or model calls."""
from __future__ import annotations
import ast
import math
import operator

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def calculate(expression: str) -> float:
    if not isinstance(expression, str) or len(expression) > 100:
        raise ValueError("calculation must be a short arithmetic expression")
    tree = ast.parse(expression, mode="eval")
    if len(list(ast.walk(tree))) > 30:
        raise ValueError("calculation is too complex")
    def number(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            result = float(node.value)
        elif isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            result = _OPS[type(node.op)](number(node.left), number(node.right))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            result = number(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        else:
            raise ValueError("only numbers, parentheses, + - * / are allowed")
        if not math.isfinite(result) or abs(result) > 1e12:
            raise ValueError("calculation result is out of bounds")
        return result
    return number(tree.body)
