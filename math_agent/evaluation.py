"""Evaluate policies and compare order completion paths on matched cases."""

from collections import defaultdict
from time import perf_counter

from .rollout import solve


def summarize(rows):
    turns = sum(row["turns"] for row in rows)
    calls = sum(row["tool_attempts"] for row in rows)
    orders = [row for row in rows if row["family"] == "orders"]
    return {
        "count": len(rows),
        "order_evidence_rate": sum(row["grounded"] for row in orders) / len(orders) if orders else None,
        "auto_completed": sum(row["answer_source"] == "allocation_rule" for row in rows),
        "accuracy": sum(row["correct"] for row in rows) / len(rows),
        "json_object_rate": sum(row["json_objects"] for row in rows) / turns,
        "tool_success_rate": sum(row["tools"] for row in rows) / calls if calls else None,
        "tool_use_rate": sum(row["tools"] > 0 for row in rows) / len(rows),
        "model_calls": turns,
        "mean_turns": turns / len(rows),
        "truncation_rate": sum(row["truncated"] for row in rows) / len(rows),
        "episode_seconds": sum(row["episode_seconds"] for row in rows),
    }


def evaluate_case(policy, case, max_turns, include_traces, auto_allocate):
    problem, expected = case
    started = perf_counter()
    answer, trace = solve(policy, problem, expected, max_turns=max_turns, auto_allocate=auto_allocate)
    seconds = perf_counter() - started
    actions = [step["action"] for step in trace]
    terminal = trace[-1]
    row = {
        "question": problem.get("question", str(problem)),
        "family": problem.get("family", "classic"),
        "expected": expected,
        "answer": answer,
        "correct": terminal["reward"],
        "turns": len(trace),
        "episode_seconds": seconds,
        "json_objects": sum(isinstance(action, dict) for action in actions),
        "tools": sum(step["info"]["event"] == "tool" for step in trace),
        "tool_attempts": sum(isinstance(action, dict) and "tool" in action for action in actions),
        "truncated": bool(terminal["info"].get("truncated")),
        "grounded": bool(terminal["info"].get("grounded")),
        "answer_source": terminal["info"].get("answer_source", "model") if answer is not None else None,
    }
    if include_traces:
        row["trace"] = trace
    return row


def report_rows(rows, include_traces):
    families = defaultdict(list)
    for row in rows:
        families[row["family"]].append(row)
        if include_traces:
            print(f"{row['question']} → {row['answer']}（预期 {row['expected']}，{row['turns']} 轮）")

    summary = summarize(rows)
    tools = summary["tool_success_rate"]
    tools_display = f"{tools:.1%}" if tools is not None else "无调用"
    print(
        f"正确率 {summary['accuracy']:.1%} | JSON 对象率 {summary['json_object_rate']:.1%} | "
        f"工具成功率 {tools_display} | 工具使用率 {summary['tool_use_rate']:.1%} | "
        f"平均 {summary['mean_turns']:.2f} 轮 | 截断率 {summary['truncation_rate']:.1%}",
        flush=True,
    )
    if summary["order_evidence_rate"] is not None:
        print(f"订单查询完整率 {summary['order_evidence_rate']:.1%} | 自动结算 {summary['auto_completed']} 单")
    by_family = {family: summarize(items) for family, items in families.items()}
    print("分题型正确率 " + " | ".join(
        f"{name} {stats['accuracy']:.1%} (n={stats['count']})"
        for name, stats in by_family.items()
    ), flush=True)
    return {"summary": summary, "by_family": by_family, "cases": rows}


def evaluate(policy, cases, *, max_turns=5, include_traces=False, auto_allocate=False):
    rows = [evaluate_case(policy, case, max_turns, include_traces, auto_allocate) for case in cases]
    return report_rows(rows, include_traces)


def compare_order_paths(policy, cases, *, max_turns=5, include_traces=False):
    rows = {False: [], True: []}
    for index, case in enumerate(cases):
        # Alternate which path runs first to balance warm-up effects.
        for auto in (False, True) if index % 2 == 0 else (True, False):
            rows[auto].append(evaluate_case(policy, case, max_turns, include_traces, auto))

    print("模型逐轮结算")
    standard = report_rows(rows[False], include_traces)
    print("查询齐全后自动结算")
    automatic = report_rows(rows[True], include_traces)
    before, after = standard["summary"], automatic["summary"]
    savings = before["model_calls"] - after["model_calls"]
    delta = 100 * (after["accuracy"] - before["accuracy"])
    print(f"模型调用 {before['model_calls']} → {after['model_calls']} | "
          f"耗时 {before['episode_seconds']:.2f} → {after['episode_seconds']:.2f} s | "
          f"完成率差值 {delta:+.1f} 个百分点", flush=True)
    return {
        "standard": standard, "automatic": automatic,
        "model_calls_saved": savings, "accuracy_delta_pp": delta,
    }
