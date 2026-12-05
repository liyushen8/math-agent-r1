"""Evaluate one policy and collect its per-case interaction metrics."""

from collections import defaultdict

from .rollout import solve


def summarize(rows):
    turns = sum(row["turns"] for row in rows)
    calls = sum(row["tool_attempts"] for row in rows)
    return {
        "count": len(rows),
        "accuracy": sum(row["correct"] for row in rows) / len(rows),
        "json_object_rate": sum(row["json_objects"] for row in rows) / turns,
        "tool_success_rate": sum(row["tools"] for row in rows) / calls if calls else None,
        "tool_use_rate": sum(row["tools"] > 0 for row in rows) / len(rows),
        "mean_turns": turns / len(rows),
        "truncation_rate": sum(row["truncated"] for row in rows) / len(rows),
    }


def evaluate(policy, cases, *, max_turns=5, include_traces=False):
    rows = []
    families = defaultdict(list)
    for problem, expected in cases:
        answer, trace = solve(policy, problem, expected, max_turns=max_turns)
        actions = [step["action"] for step in trace]
        row = {
            "question": problem.get("question", str(problem)),
            "family": problem.get("family", "classic"),
            "expected": expected,
            "answer": answer,
            "correct": trace[-1]["reward"],
            "turns": len(trace),
            "json_objects": sum(isinstance(action, dict) for action in actions),
            "tools": sum(step["info"]["event"] == "tool" for step in trace),
            "tool_attempts": sum(isinstance(action, dict) and "tool" in action for action in actions),
            "truncated": bool(trace[-1]["info"].get("truncated")),
        }
        if include_traces:
            row["trace"] = trace
        rows.append(row)
        families[row["family"]].append(row)
        if include_traces:
            print(f"{row['question']} → {answer}（预期 {expected}，{len(trace)} 轮）")

    summary = summarize(rows)
    tools = summary["tool_success_rate"]
    tools_display = f"{tools:.1%}" if tools is not None else "无调用"
    print(
        f"正确率 {summary['accuracy']:.1%} | JSON 对象率 {summary['json_object_rate']:.1%} | "
        f"工具成功率 {tools_display} | 工具使用率 {summary['tool_use_rate']:.1%} | "
        f"平均 {summary['mean_turns']:.2f} 轮 | 截断率 {summary['truncation_rate']:.1%}",
        flush=True,
    )
    by_family = {family: summarize(items) for family, items in families.items()}
    print("分题型正确率 " + " | ".join(
        f"{name} {stats['accuracy']:.1%} (n={stats['count']})"
        for name, stats in by_family.items()
    ), flush=True)
    return {"summary": summary, "by_family": by_family, "cases": rows}
