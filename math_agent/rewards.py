"""Answer reward and bounded costs for invalid or unnecessary actions."""

import math


def trajectory_reward(trace, problem, expected):
    correct = trace[-1]["reward"]
    events = [step["info"]["event"] for step in trace]
    found_result = any(step["info"].get("reply", {}).get("result") == expected for step in trace)
    # Wrong answers cannot receive the 1.0 outcome reward. Any valid plan can score.
    score = 1.0 if correct else -0.2 + 0.1 * found_result
    if problem.get("family") == "orders":
        evidence = sum(step["info"].get("new_evidence", False) for step in trace)
        score = 1.0 if correct else -0.2 + 0.1 * evidence
    score -= min(0.5, 0.05 * events.count("invalid") + 0.01 * events.count("tool"))
    return score, correct


def group_advantages(rewards):
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((reward - mean) ** 2 for reward in rewards) / len(rewards))
    if std < 1e-8:
        return None
    return [(reward - mean) / std for reward in rewards]
