"""Supervised cold start on verified demonstrations, masking prompt tokens."""

import json

from .environment import mock_model
from .policy import action_prompt
from .rollout import solve
from .trainer import action_log_probs, timestamp, trainable_weight


def demonstration_samples(tokenizer, device, problem, trace):
    import torch

    for step in trace:
        prompt = action_prompt(tokenizer, problem, step["obs"])
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        text = json.dumps(step["action"], ensure_ascii=False, separators=(",", ":"))
        target = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
        yield torch.tensor([prefix + target], device=device), len(prefix)


def train_sft(model, tokenizer, cases, args):
    import torch

    demos = []
    for problem, expected in cases:
        _, trace = solve(mock_model, problem, expected, max_turns=args.max_turns)
        if not trace[-1]["reward"]:
            raise ValueError("--max-turns 太小，规则轨迹无法完成")
        demos.append((problem, trace))

    weight = trainable_weight(model)
    optimizer = torch.optim.AdamW([weight], lr=args.lr, weight_decay=0)
    losses = []
    started = timestamp(model.device)
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        for problem, trace in demos:
            samples = list(demonstration_samples(tokenizer, model.device, problem, trace))
            tokens = sum(sequence.shape[1] - start for sequence, start in samples)
            optimizer.zero_grad(set_to_none=True)
            for sample in samples:
                loss = -action_log_probs(model, sample).sum() / tokens
                loss.backward()
                epoch_loss += loss.detach().item()
            torch.nn.utils.clip_grad_norm_([weight], 1.0, error_if_nonfinite=True)
            optimizer.step()
        losses.append(epoch_loss / len(demos))
        print(f"SFT [{epoch + 1}/{args.epochs}] loss={losses[-1]:.4f}", flush=True)

    seconds = timestamp(model.device) - started
    args.output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"SFT 检查点保存在 {args.output}", flush=True)
    return {
        "demonstrations": len(demos), "epochs": args.epochs, "learning_rate": args.lr,
        "losses": losses, "optimizer_steps": len(demos) * args.epochs,
        "train_seconds": seconds, "checkpoint": str(args.output),
    }
