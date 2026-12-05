"""Evaluate deterministic policies on held-out problems."""

from .rollout import solve


def evaluate(policy, cases):
    correct = 0
    for problem, expected in cases:
        answer, trace = solve(policy, problem, expected)
        correct += trace[-1]["reward"]
        print(f"{problem} -> {answer}，预期 {expected}，轮数 {len(trace)}")
    print(f"正确率 {correct}/{len(cases)} = {correct / len(cases):.1%}")
    return correct / len(cases)
