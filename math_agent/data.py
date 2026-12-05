"""Generate deterministic, disjoint splits of arithmetic problems."""

import random
from itertools import combinations


def make_cases(size, seed, *, split="train"):
    if split not in {"train", "eval"}:
        raise ValueError("split 必须是 train 或 eval")
    # 固定切分题库。seed 只影响从对应集合里抽出的题目，不改变集合。
    pool = [
        (a, b, multiplier)
        for a, b in combinations(range(1, 100), 2)
        for multiplier in range(2, 10)
        if ((17 * a + 31 * b + multiplier) % 5 == 0) == (split == "eval")
    ]
    if not 1 <= size <= len(pool):
        raise ValueError(f"{split} 题数应在 1 到 {len(pool)} 之间")
    rng = random.Random(seed)
    cases = []
    for a, b, multiplier in rng.sample(pool, size):
        if rng.randrange(2):
            a, b = b, a
        cases.append(({"a": a, "b": b, "multiplier": multiplier}, (a + b) * multiplier))
    return cases
