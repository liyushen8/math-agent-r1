"""Single-process REINFORCE and clipped GRPO for multi-turn Qwen."""

from time import perf_counter

from .policy import make_qwen_model
from .rewards import group_advantages, trajectory_reward
from .rollout import solve


def collect_group(model, tokenizer, problem, expected, args):
    rollouts = []
    for _ in range(args.group_size):
        samples = []
        policy = make_qwen_model(model, tokenizer, samples, max_new_tokens=args.max_new_tokens)
        _, trace = solve(policy, problem, expected, max_turns=args.max_turns)
        reward, correct = trajectory_reward(trace, problem, expected)
        rollouts.append((samples, reward, correct))
    return rollouts


def action_log_probs(model, sample):
    sequence, start = sample
    # The causal prediction at start - 1 is the first generated token.
    logits = model(input_ids=sequence, use_cache=False).logits[0, start - 1 : -1].float()
    return logits.log_softmax(dim=-1).gather(-1, sequence[0, start:, None]).squeeze(-1)


def snapshot_log_probs(model, rollouts):
    import torch

    with torch.no_grad():
        return [[action_log_probs(model, sample) for sample in samples] for samples, _, _ in rollouts]


def clipped_grpo_loss(log_probs, old, reference, advantage, clip, beta):
    ratio = (log_probs - old).clamp(-20, 20).exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    policy_loss = -(ratio * advantage).minimum(clipped * advantage)
    if reference is None:
        return policy_loss
    delta = (reference - log_probs).clamp(-20, 20)
    return policy_loss + beta * (delta.expm1() - delta)


def update_policy(model, weight, optimizer, rollouts, args, reference_weight=None, timings=None):
    import torch

    advantages = group_advantages([reward for _, reward, _ in rollouts])
    if advantages is None:
        return None

    old = reference = None
    epochs = 1
    if args.algorithm == "grpo":
        epochs = args.epochs
        old = [[] for _ in rollouts]
        if reference_weight is not None:
            started = timestamp(model.device)
            # Only q_proj is trainable, so swapping it restores the initial policy.
            current = weight.detach().clone()
            try:
                with torch.no_grad():
                    weight.copy_(reference_weight)
                reference = snapshot_log_probs(model, rollouts)
            finally:
                with torch.no_grad():
                    weight.copy_(current)
            if timings is not None:
                timings["reference_seconds"] += timestamp(model.device) - started

    started = timestamp(model.device)
    loss_value = 0.0
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        for index, ((samples, _, _), advantage) in enumerate(zip(rollouts, advantages)):
            action_tokens = sum(sequence.shape[1] - start for sequence, start in samples)
            for turn, sample in enumerate(samples):
                log_probs = action_log_probs(model, sample)
                if old is None:
                    token_loss = -advantage * log_probs
                else:
                    # Before the first optimizer step, these scores are the old policy.
                    if epoch == 0:
                        old[index].append(log_probs.detach())
                    ref = reference[index][turn] if reference is not None else None
                    token_loss = clipped_grpo_loss(
                        log_probs, old[index][turn], ref, advantage, args.clip_eps, args.kl_beta
                    )
                loss = token_loss.sum() / (len(rollouts) * action_tokens)
                loss.backward()
                loss_value += loss.detach().item()
        torch.nn.utils.clip_grad_norm_([weight], 1.0, error_if_nonfinite=True)
        optimizer.step()
    if timings is not None:
        timings["update_seconds"] += timestamp(model.device) - started
    return loss_value / epochs


def timestamp(device):
    if device.type == "cuda":
        import torch
        torch.cuda.synchronize(device)
    return perf_counter()


def trainable_weight(model):

    model.requires_grad_(False)
    weight = model.model.layers[-1].self_attn.q_proj.weight
    weight.requires_grad_(True)
    return weight


def train(model, tokenizer, cases, args):
    import torch

    weight = trainable_weight(model)
    optimizer = torch.optim.AdamW([weight], lr=args.lr, weight_decay=0)
    timings = {"rollout_seconds": 0.0, "reference_seconds": 0.0, "update_seconds": 0.0}
    generated_tokens = 0
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)
    reference_weight = None
    if args.algorithm == "grpo" and args.kl_beta:
        reference_weight = weight.detach().clone()

    updates = 0
    history = []
    for step, (problem, expected) in enumerate(cases, 1):
        started = timestamp(model.device)
        rollouts = collect_group(model, tokenizer, problem, expected, args)
        timings["rollout_seconds"] += timestamp(model.device) - started
        generated_tokens += sum(
            sequence.shape[1] - start for samples, _, _ in rollouts for sequence, start in samples
        )
        loss = update_policy(model, weight, optimizer, rollouts, args, reference_weight, timings)
        updates += loss is not None
        correct = sum(correct for _, _, correct in rollouts)
        rewards = [reward for _, reward, _ in rollouts]
        history.append({
            "step": step, "question": problem["question"], "family": problem["family"],
            "correct": correct, "rewards": rewards, "loss": loss,
        })
        status = "奖励相同，跳过更新" if loss is None else f"loss={loss:.4f}"
        print(f"[{step}/{len(cases)}] {problem['family']} 正确 {correct}/{args.group_size}，{status}", flush=True)

    timings["generated_tokens"] = generated_tokens
    timings["rollout_tokens_per_second"] = generated_tokens / timings["rollout_seconds"]
    timings["peak_cuda_allocated_mib"] = (
        torch.cuda.max_memory_allocated(model.device) / (1024**2)
        if model.device.type == "cuda" else None
    )
    print(
        f"采样 {timings['rollout_seconds']:.2f} s | 参考策略 {timings['reference_seconds']:.2f} s | "
        f"更新 {timings['update_seconds']:.2f} s | {timings['rollout_tokens_per_second']:.1f} token/s",
        flush=True,
    )
    if updates:
        args.output.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(args.output)
        tokenizer.save_pretrained(args.output)
        print(f"已更新 {updates} 组，模型保存在 {args.output}")
    else:
        print("本次没有发生参数更新")
    return {
        "algorithm": args.algorithm,
        "group_size": args.group_size,
        "learning_rate": args.lr,
        "epochs": args.epochs if args.algorithm == "grpo" else 1,
        "clip_epsilon": args.clip_eps if args.algorithm == "grpo" else None,
        "kl_beta": args.kl_beta if args.algorithm == "grpo" else None,
        "groups": len(cases),
        "updated_groups": updates,
        "optimizer_steps": updates * (args.epochs if args.algorithm == "grpo" else 1),
        "skipped_group_rate": (len(cases) - updates) / len(cases),
        "checkpoint": str(args.output) if updates else None,
        "timings": timings,
        "history": history,
    }
