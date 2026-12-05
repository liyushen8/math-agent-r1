"""Command line entry point for smoke tests, training, and evaluation."""

import argparse
import math
from pathlib import Path

from .data import make_cases
from .evaluation import evaluate
from .policy import make_qwen_model
from .self_test import self_test
from .trainer import train


def load_model(path, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True)
    return model.to(device).eval(), tokenizer


def evaluate_model(path, device, cases, max_new_tokens):
    model, tokenizer = load_model(path, device)
    policy = make_qwen_model(model, tokenizer, max_new_tokens=max_new_tokens)
    print(f"模型 {path}", flush=True)
    return evaluate(policy, cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("test", "train", "eval"), nargs="?", default="test")
    parser.add_argument("--model", type=Path, help="本地 Hugging Face 模型目录")
    parser.add_argument("--baseline", type=Path, help="eval 时使用同一批题评估基线模型")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/math-agent"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, default=10, help="训练题目数")
    parser.add_argument("--group-size", type=int, default=4, help="每题的完整轨迹数")
    parser.add_argument("--eval-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.mode == "test":
        self_test()
        return
    if args.max_new_tokens < 1 or args.seed < 0:
        parser.error("生成长度必须为正，seed 必须为非负整数")
    if args.model is None or not args.model.is_dir():
        parser.error("--model 必须指向本地模型目录")
    if args.baseline is not None and (args.mode != "eval" or not args.baseline.is_dir()):
        parser.error("--baseline 仅用于 eval，且必须指向本地模型目录")
    if args.mode == "train":
        if args.group_size < 2 or not math.isfinite(args.lr) or args.lr <= 0:
            parser.error("group-size 至少为 2，lr 必须是有限正数")
        if args.output.exists():
            parser.error(f"输出路径已存在：{args.output}")

    split = args.mode
    try:
        cases = make_cases(args.steps if split == "train" else args.eval_size, args.seed, split=split)
        import torch
    except (ValueError, ImportError) as error:
        parser.error(str(error))
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("当前 PyTorch 环境无法使用 CUDA")
    torch.manual_seed(args.seed)

    try:
        if args.mode == "train":
            model, tokenizer = load_model(args.model, device)
            train(model, tokenizer, cases, args)
        else:
            baseline = None
            if args.baseline is not None:
                baseline = evaluate_model(args.baseline, device, cases, args.max_new_tokens)
            result = evaluate_model(args.model, device, cases, args.max_new_tokens)
            if baseline is not None:
                print(f"准确率差值 {(result - baseline) * 100:+.2f} 个百分点")
    except ImportError as error:
        parser.error(f"模型模式需要 torch 和 transformers：{error}")
