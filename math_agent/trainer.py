"""Single-process policy-gradient trainer."""

from .policy import make_qwen_model
from .rewards import group_advantages, trajectory_reward
from .rollout import solve


def collect_group(model, tokenizer, problem, expected, args):
    rollouts = []
    for _ in range(args.group_size):
        samples = []
        policy = make_qwen_model(model, tokenizer, samples, max_new_tokens=args.max_new_tokens)
        _, trace = solve(policy, problem, expected)
        reward, correct = trajectory_reward(trace, problem, expected)
        rollouts.append((samples, reward, correct))
    return rollouts


def update_policy(model, weight, optimizer, rollouts):
    import torch

    advantages = group_advantages([reward for _, reward, _ in rollouts])
    if advantages is None:
        return None

    optimizer.zero_grad(set_to_none=True)
    loss_value = 0.0
    for (samples, _, _), advantage in zip(rollouts, advantages):
        action_tokens = sum(sequence.shape[1] - start for sequence, start in samples)
        for sequence, start in samples:
            reply_ids = sequence[0, start:]
            logits = model(input_ids=sequence, use_cache=False).logits
            reply_logits = logits[0, start - 1 : -1].float()
            log_probs = reply_logits.log_softmax(dim=-1).gather(-1, reply_ids[:, None])
            # 只对模型动作求梯度，工具反馈和提示词只作为上下文。
            loss = -advantage * log_probs.sum() / (len(rollouts) * action_tokens)
            loss.backward()
            loss_value += loss.detach().item()
    torch.nn.utils.clip_grad_norm_([weight], 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss_value


def train(model, tokenizer, cases, args):
    import torch

    model.requires_grad_(False)
    weight = model.model.layers[-1].self_attn.q_proj.weight
    weight.requires_grad_(True)
    optimizer = torch.optim.AdamW([weight], lr=args.lr, weight_decay=0)
    updates = 0
    for step, (problem, expected) in enumerate(cases, 1):
        rollouts = collect_group(model, tokenizer, problem, expected, args)
        loss = update_policy(model, weight, optimizer, rollouts)
        updates += loss is not None
        correct = sum(correct for _, _, correct in rollouts)
        status = "奖励相同，跳过更新" if loss is None else f"loss={loss:.4f}"
        print(f"[{step}/{len(cases)}] 正确 {correct}/{args.group_size}，{status}", flush=True)

    if updates:
        args.output.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(args.output)
        tokenizer.save_pretrained(args.output)
        print(f"已更新 {updates} 次，模型保存在 {args.output}")
    else:
        print("本次没有发生参数更新")
