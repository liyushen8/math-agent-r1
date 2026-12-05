"""Calculator tools and the state of one math episode."""


def calculate(args):
    a, b, op = args["a"], args["b"], args["op"]
    if type(a) is not int or type(b) is not int:
        raise ValueError("计算器只接受整数参数")
    if op == "add":
        return a + b
    if op == "mul":
        return a * b
    raise ValueError(f"不支持的运算：{op}")


def run_tool(request):
    if request.get("tool") != "calculator":
        raise ValueError("未知工具或无效 JSON")
    args = request["args"]
    return {"tool": "calculator", "result": calculate(args), "op": args["op"]}


def mock_model(problem, messages):
    results = [reply for reply in messages if "result" in reply]
    if not results:
        return {
            "tool": "calculator",
            "args": {"op": "add", "a": problem["a"], "b": problem["b"]},
        }
    if len(results) == 1:
        return {
            "tool": "calculator",
            "args": {"op": "mul", "a": results[-1]["result"], "b": problem["multiplier"]},
        }
    return {"answer": results[-1]["result"]}


class MathEnv:
    def __init__(self, expected):
        self.expected = expected
        self.messages = []
        self.tool_steps = 0

    def step(self, action):
        if not isinstance(action, dict):
            action = {}
        if set(action) == {"answer"} and self.tool_steps == 2:
            answer = action["answer"]
            reward = int(type(answer) is int and answer == self.expected)
            return self.messages.copy(), reward, True, {"answer": answer}

        try:
            if self.tool_steps == 2:
                raise ValueError('请提交 {"answer": 整数}')
            expected_op = ("add", "mul")[self.tool_steps]
            if set(action) != {"tool", "args"}:
                raise ValueError(f"请先用 calculator 执行 {expected_op}")
            reply = run_tool(action)
            if reply["op"] != expected_op:
                raise ValueError(f"当前应执行 {expected_op}")
            self.tool_steps += 1
        except (ValueError, KeyError, TypeError) as error:
            reply = {"error": str(error)}

        self.messages.append(reply)
        return self.messages.copy(), 0, False, {"reply": reply}
