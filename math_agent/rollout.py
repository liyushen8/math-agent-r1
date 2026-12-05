"""Collect step-level interaction traces."""

from .environment import MathEnv


def solve(model, problem, expected, max_turns=5):
    env = MathEnv(expected)
    obs = []
    trace = []
    for turn in range(max_turns):
        action = model(problem, obs)
        next_obs, reward, done, info = env.step(action)
        if not done and turn + 1 == max_turns:
            done = True
            info["truncated"] = True
        trace.append({
            "obs": obs,
            "action": action,
            "next_obs": next_obs,
            "reward": reward,
            "done": done,
            "info": info,
        })
        if done:
            return info.get("answer"), trace
        obs = next_obs
    raise ValueError("max_turns 必须为正整数")
