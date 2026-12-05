"""Read-only simulated order fulfillment with verifiable tool evidence."""

import random
from itertools import product

WAREHOUSES = ("east", "west")


def allocation(quantity, east, west):
    shippable = min(quantity, east + west)
    return {"shippable": shippable, "shortage": quantity - shippable}


def make_order_cases(size, seed, split):
    pool = [
        (quantity, east, west)
        for quantity, east, west in product(range(2, 19), range(13), range(13))
        if ((quantity + 3 * east + 7 * west) % 5 == 0) == (split == "eval")
    ]
    if not 1 <= size <= len(pool):
        raise ValueError(f"{split} 订单题数应在 1 到 {len(pool)} 之间")
    cases = random.Random(seed).sample(pool, size)
    labels = random.Random(seed + 1).sample(range(10000 + (split == "eval"), 99999, 2), size)
    return [
        (
            {"family": "orders", "question": f"订单 O{label} 从 east 和 west 两仓合计能发几件，还缺几件？",
             "order_id": f"O{label}", "sku": f"S{label % 317}", "quantity": quantity,
             "stock": dict(zip(WAREHOUSES, (east, west)))},
            allocation(quantity, east, west),
        )
        for label, (quantity, east, west) in zip(labels, cases)
    ]


def order_prompt(problem, messages_json):
    return (
        f"问题：{problem['question']}\n每轮只输出一个合法 JSON 对象，把模板中的占位词换成实际值。先查订单，再用返回的 sku 查询两仓。\n"
        '查订单：{"tool":"lookup_order","args":{"order_id":"题目中的订单号"}}\n'
        '查一仓：{"tool":"lookup_stock","args":{"sku":"订单返回的 SKU","warehouse":"仓库名"}}\n'
        '用查询结果试算：{"tool":"allocate","args":{"quantity":订单数量,"east":东仓库存,"west":西仓库存}}\n'
        '提交结果：{"answer":{"shippable":可发整数,"shortage":缺货整数}}\n'
        f"工具反馈：{messages_json}"
    )


class OrderEnv:
    def __init__(self, problem, expected, *, auto_allocate=False):
        self.problem = problem
        self.expected = expected
        self.messages = []
        self.evidence = {}
        self.auto_allocate = auto_allocate

    def tool(self, action):
        if not isinstance(action, dict) or set(action) != {"tool", "args"}:
            raise ValueError("需要 tool 和 args")
        name, args = action["tool"], action["args"]
        if not isinstance(args, dict):
            raise ValueError("args 需要是对象")
        sku, quantity = self.problem["sku"], self.problem["quantity"]
        stock = self.problem["stock"]
        if name == "lookup_order" and args == {"order_id": self.problem["order_id"]}:
            return "order", {"sku": sku, "quantity": quantity}
        if name == "lookup_stock" and isinstance(args.get("warehouse"), str):
            warehouse = args["warehouse"]
            if warehouse in stock and args == {"sku": sku, "warehouse": warehouse}:
                return warehouse, {"warehouse": warehouse, "available": stock[warehouse]}
        if name == "allocate" and set(args) == {"quantity", *WAREHOUSES}:
            if all(type(value) is int and 0 <= value <= 10**6 for value in args.values()):
                return "allocation", allocation(args["quantity"], args["east"], args["west"])
        raise ValueError("工具参数无效或记录不存在")

    def step(self, action):
        if isinstance(action, dict) and set(action) == {"answer"}:
            answer = action["answer"]
            if (isinstance(answer, dict) and set(answer) == set(self.expected)
                    and all(type(value) is int and value >= 0 for value in answer.values())):
                grounded = {"order", *WAREHOUSES} <= self.evidence.keys()
                correct = int(grounded and answer == self.expected)
                return self.messages.copy(), correct, True, {
                    "answer": answer, "event": "answer", "grounded": grounded,
                    "answer_correct": answer == self.expected,
                }
        try:
            evidence, result = self.tool(action)
            new_evidence = evidence != "allocation" and evidence not in self.evidence
            self.evidence[evidence] = result
            reply = {"tool": action["tool"], "result": result}
            info = {"event": "tool", "reply": reply, "new_evidence": new_evidence}
        except ValueError as error:
            reply = {"error": str(error)}
            info = {"event": "invalid", "reply": reply}
        info["grounded"] = {"order", *WAREHOUSES} <= self.evidence.keys()
        self.messages.append(reply)
        if self.auto_allocate and info["grounded"]:
            answer = allocation(
                self.evidence["order"]["quantity"],
                self.evidence["east"]["available"],
                self.evidence["west"]["available"],
            )
            info.update(answer=answer, answer_correct=answer == self.expected,
                        answer_source="allocation_rule")
            return self.messages.copy(), int(answer == self.expected), True, info
        return self.messages.copy(), 0, False, info


def order_oracle(problem, messages):
    results = [message["result"] for message in messages if "result" in message]
    if not results:
        return {"tool": "lookup_order", "args": {"order_id": problem["order_id"]}}
    if len(results) <= len(WAREHOUSES):
        return {"tool": "lookup_stock", "args": {
            "sku": results[0]["sku"], "warehouse": WAREHOUSES[len(results) - 1],
        }}
    if len(results) == 3:
        return {"tool": "allocate", "args": {
            "quantity": results[0]["quantity"], "east": results[1]["available"],
            "west": results[2]["available"],
        }}
    return {"answer": results[-1]}
