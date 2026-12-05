"""Trajectory scoring and within-group advantage normalization."""

import math


def trajectory_reward(trace, problem, expected):
    terminal = trace[-1]
    subtotal = problem["a"] + problem["b"]
    results = [m["result"] for m in terminal["next_obs"] if "result" in m]
    correct = terminal["reward"]
    score = correct + 0.1 * (results[:1] == [subtotal])
    score += 0.1 * (results == [subtotal, expected])
    return score, correct


def group_advantages(rewards):
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((reward - mean) ** 2 for reward in rewards) / len(rewards))
    if std < 1e-8:
        return None
    return [(reward - mean) / std for reward in rewards]
