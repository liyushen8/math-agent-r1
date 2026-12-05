"""Safe integer calculator and one free-form math episode."""

import math
import operator

from .orders import order_oracle

OPERATIONS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.floordiv,
    "gcd": math.gcd,
}
LIMIT = 10**12


def calculate(args):
    if not isinstance(args, dict) or set(args) != {"a", "b", "op"}:
        raise ValueError("args 须包含 a、b、op")
    a, b, op = args["a"], args["b"], args["op"]
    if type(a) is not int or type(b) is not int or max(abs(a), abs(b)) > LIMIT:
        raise ValueError("a 和 b 须为范围内的整数")
    if not isinstance(op, str) or op not in OPERATIONS:
        raise ValueError("不支持的运算")
    if op == "div" and (b == 0 or a % b):
        raise ValueError("div 只支持可以整除的运算")
    result = OPERATIONS[op](a, b)
    if abs(result) > LIMIT:
        raise ValueError("结果超出范围")
    return result


def run_tool(request):
    if set(request) != {"tool", "args"} or request["tool"] != "calculator":
        raise ValueError("请提供 calculator 和 args")
    args = request["args"]
    return {"tool": "calculator", "result": calculate(args), "op": args["op"]}


def mock_model(problem, messages):
    """Execute the generated oracle plan for tests and demo mode."""
    if problem.get("family") == "orders":
        return order_oracle(problem, messages)
    plan = problem.get("plan")
    if plan is None:
        a, b, multiplier = (problem[k] for k in ("a", "b", "multiplier"))
        plan = (("add", a, b), ("mul", a + b, multiplier))
    results = [reply["result"] for reply in messages if "result" in reply]
    if len(results) == len(plan):
        return {"answer": results[-1]}
    op, a, b = plan[len(results)]
    return {"tool": "calculator", "args": {"op": op, "a": a, "b": b}}


class MathEnv:
    def __init__(self, expected):
        self.expected = expected
        self.messages = []

    def step(self, action):
        if isinstance(action, dict) and set(action) == {"answer"}:
            answer = action["answer"]
            if type(answer) is int and abs(answer) <= LIMIT:
                correct = int(answer == self.expected)
                return self.messages.copy(), correct, True, {"answer": answer, "event": "answer"}

        try:
            if not isinstance(action, dict):
                raise ValueError("输出须为一个 JSON 对象")
            reply = run_tool(action)
        except ValueError as error:
            reply = {"error": str(error)}

        self.messages.append(reply)
        event = "tool" if "result" in reply else "invalid"
        return self.messages.copy(), 0, False, {"reply": reply, "event": event}
