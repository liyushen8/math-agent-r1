"""Prompt and JSON action protocol."""

import json
import math

from .orders import order_prompt


def build_prompt(problem, messages):
    feedback = json.dumps(messages, ensure_ascii=False)
    if problem.get("family") == "orders":
        return order_prompt(problem, feedback)
    question = problem.get("question")
    if question is None:
        question = f"({problem['a']} + {problem['b']}) × {problem['multiplier']}"
    return (
        f"求这个式子的整数值：{question}。自行选择计算顺序，需要时使用计算器。\n"
        "每轮只输出一个 JSON 对象。调用示例："
        '{"tool":"calculator","args":{"op":"add","a":2,"b":3}}。\n'
        "支持 add 加、sub 减、mul 乘、div 整除、gcd 最大公因数。"
        '算完提交，例如 {"answer":5}。\n'
        f"工具反馈：{feedback}"
    )


def finite_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON 数字必须有限")
    return number


def parse_action(text):
    lines = text.strip().splitlines()
    if len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```":
        text = "\n".join(lines[1:-1])
    try:
        return json.loads(text, parse_constant=finite_number, parse_float=finite_number)
    except (ValueError, RecursionError):
        return None
