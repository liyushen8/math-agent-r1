"""Seeded arithmetic tasks with disjoint operand pools."""

import math
import random
from itertools import combinations

from .orders import make_order_cases

FAMILIES = ("classic", "precedence", "nested", "division", "gcd")


def make_problem(family, a, b, c, d):
    if family == "classic":
        question = f"({a} + {b}) × {c}"
        plan = (("add", a, b), ("mul", a + b, c))
        answer = (a + b) * c
    elif family == "precedence":
        question = f"{a} + {b} × {c}"
        plan = (("mul", b, c), ("add", a, b * c))
        answer = a + b * c
    elif family == "nested":
        question = f"({a} + {b}) × ({c} - {d})"
        plan = (("add", a, b), ("sub", c, d), ("mul", a + b, c - d))
        answer = (a + b) * (c - d)
    elif family == "division":
        question = f"(({a} + {b}) × {c * d}) ÷ {c}"
        plan = (("add", a, b), ("mul", a + b, c * d), ("div", (a + b) * c * d, c))
        answer = (a + b) * d
    elif family == "gcd":
        question = f"gcd({a}, {b}) + {d}"
        common = math.gcd(a, b)
        plan = (("gcd", a, b), ("add", common, d))
        answer = common + d
    else:
        raise ValueError(f"未知题型：{family}")
    return {"question": question, "family": family, "plan": plan}, answer


def make_cases(size, seed, *, split="train", task="mixed"):
    if split not in {"train", "eval"} or task not in (*FAMILIES, "mixed", "orders"):
        raise ValueError("未知题集或题型")
    if task == "orders":
        return make_order_cases(size, seed, split)
    # 切分用原始加数对，交换加数后仍属于同一侧。
    pairs = [
        (a, b) for a, b in combinations(range(1, 100), 2)
        if ((17 * a + 31 * b) % 5 == 0) == (split == "eval")
    ]
    if not 1 <= size <= len(pairs):
        raise ValueError(f"{split} 题数应在 1 到 {len(pairs)} 之间")
    rng = random.Random(seed)
    families = FAMILIES if task == "mixed" else (task,)
    cases = []
    for index, (a, b) in enumerate(rng.sample(pairs, size)):
        if rng.randrange(2):
            a, b = b, a
        c, d = rng.randint(2, 9), rng.randint(1, 9)
        family = families[index % len(families)]
        cases.append(make_problem(family, a, b, c, d))
    return cases
