"""Dependency-free regression checks for math tasks and evaluation."""

from .data import FAMILIES, make_cases, make_problem
from .environment import mock_model
from .evaluation import compare_order_paths, evaluate
from .prompting import build_prompt, parse_action
from .rewards import group_advantages, trajectory_reward
from .rollout import solve


def call(op, a, b):
    return {"tool": "calculator", "args": {"op": op, "a": a, "b": b}}


def self_test():
    cases = make_cases(10, seed=42, split="eval")
    assert {p["family"] for p, _ in cases} == set(FAMILIES)
    report = evaluate(mock_model, cases, include_traces=True)
    assert report["summary"]["accuracy"] == 1
    assert report["summary"]["tool_use_rate"] == report["summary"]["tool_success_rate"] == 1
    assert len(report["by_family"]) == len(FAMILIES)

    problem, expected = make_problem("nested", 7, 3, 8, 4)
    assert expected == 40
    actions = iter([None, call("div", 6, 4), call("sub", 8, 4),
                    call("add", 7, 3), call("mul", 4, 10), {"answer": 40}])
    action_policy = lambda *_: next(actions)
    _, trace = solve(action_policy, problem, expected, max_turns=6)
    assert [step["info"]["event"] for step in trace] == [
        "invalid", "invalid", "tool", "tool", "tool", "answer"
    ]
    assert trace[-1]["reward"] == 1
    assert 0.8 < trajectory_reward(trace, problem, expected)[0] < 1

    _, direct = solve(lambda *_: {"answer": 40}, problem, expected)
    assert len(direct) == 1 and direct[-1]["reward"] == 1
    _, truncated = solve(lambda *_: call("div", 9, 0), problem, expected, max_turns=2)
    assert truncated[-1]["info"]["truncated"] and not truncated[-1]["reward"]
    assert "plan" not in build_prompt(problem, [])
    assert parse_action('```json\n{"answer":40}\n```') == {"answer": 40}
    assert parse_action("oops") is None
    assert group_advantages([0, 0]) is None
    assert group_advantages([0, 1]) == [-1, 1]
    for family in FAMILIES:
        train = {p["question"] for p, _ in make_cases(500, 42, task=family)}
        heldout = {p["question"] for p, _ in make_cases(500, 123, task=family, split="eval")}
        assert len(train) == len(heldout) == 500 and train.isdisjoint(heldout)
    assert cases == make_cases(10, seed=42, split="eval")
    orders = make_cases(8, seed=42, split="eval", task="orders")
    order_report = evaluate(mock_model, orders)
    assert order_report["summary"]["accuracy"] == 1
    assert order_report["summary"]["order_evidence_rate"] == 1
    order, expected = orders[0]
    _, guessed = solve(lambda *_: {"answer": expected}, order, expected)
    assert guessed[-1]["info"]["answer_correct"] and not guessed[-1]["reward"]
    _, truncated = solve(mock_model, order, expected, max_turns=3)
    assert truncated[-1]["info"]["truncated"] and truncated[-1]["info"]["grounded"]
    train_orders = make_cases(40, seed=42, task="orders")
    assert {p["order_id"] for p, _ in train_orders}.isdisjoint(
        {p["order_id"] for p, _ in orders}
    )
    comparison = compare_order_paths(mock_model, orders)
    assert comparison["model_calls_saved"] == len(orders) * 2
    assert comparison["accuracy_delta_pp"] == 0
    assert comparison["automatic"]["summary"]["auto_completed"] == len(orders)
    _, incomplete = solve(mock_model, order, expected, max_turns=2, auto_allocate=True)
    assert incomplete[-1]["info"]["truncated"] and not incomplete[-1]["reward"]
    _, ungrounded = solve(lambda *_: {"answer": expected}, order, expected, auto_allocate=True)
    assert not ungrounded[-1]["reward"]
    answer, independent = solve(mock_model, order, {"shippable": 999, "shortage": 999},
                                auto_allocate=True)
    assert answer == expected and not independent[-1]["reward"]
    print("自测通过")
