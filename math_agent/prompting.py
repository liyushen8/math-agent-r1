"""Build prompts and decode the model action protocol."""

import json


def build_prompt(problem, messages):
    question = f"({problem['a']} + {problem['b']}) × {problem['multiplier']}"
    completed = sum("result" in reply for reply in messages)
    instruction = (
        '先算括号内的加法。格式为 {"tool":"calculator","args":{"op":"add","a":整数,"b":整数}}。',
        '把加法结果乘以括号外的乘数。格式为 {"tool":"calculator","args":{"op":"mul","a":整数,"b":整数}}。',
        '提交乘法结果。格式为 {"answer":整数}。',
    )[completed]
    feedback = json.dumps(messages, ensure_ascii=False)
    return f"题目：{question}\n{instruction}\n工具反馈：{feedback}\n只输出一个合法 JSON 对象。"


def parse_action(text):
    lines = text.strip().splitlines()
    if len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```":
        text = "\n".join(lines[1:-1])
    try:
        action = json.loads(text)
    except (ValueError, RecursionError):
        return {}
    return action if isinstance(action, dict) else {}
