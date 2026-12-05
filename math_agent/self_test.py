"""Run environment and split checks without model dependencies."""

from .data import make_cases
from .environment import mock_model
from .evaluation import evaluate
from .prompting import parse_action
from .rewards import group_advantages, trajectory_reward
from .rollout import solve


def self_test():
    problem = {"a": 10, "b": 20, "multiplier": 3}
    answer, trace = solve(mock_model, problem, 90)
    assert answer == 90 and [s["reward"] for s in trace] == [0, 0, 1]
    actions = iter([{}, {"answer": 90}, *[s["action"] for s in trace]])
    assert solve(lambda *_: next(actions), problem, 90)[1][-1]["reward"] == 1
    assert solve(lambda *_: {"answer": 90}, problem, 90)[1][-1]["info"]["truncated"]
    assert parse_action('```json\n{"answer":90}\n```') == {"answer": 90}
    assert parse_action("[]") == {} and parse_action("oops") == {}
    score, correct = trajectory_reward(trace, problem, 90)
    assert abs(score - 1.2) < 1e-8 and correct == 1
    assert group_advantages([0, 0]) is None
    assert group_advantages([0, 1]) == [-1, 1]

    train_cases = make_cases(100, seed=42)
    eval_cases = make_cases(100, seed=42, split="eval")
    train_keys = {(tuple(sorted((p["a"], p["b"]))), p["multiplier"]) for p, _ in train_cases}
    eval_keys = {(tuple(sorted((p["a"], p["b"]))), p["multiplier"]) for p, _ in eval_cases}
    assert len(train_keys) == len(eval_keys) == 100 and train_keys.isdisjoint(eval_keys)
    assert eval_cases == make_cases(100, seed=42, split="eval")
    evaluate(mock_model, eval_cases[:3])
