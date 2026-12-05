"""Train or evaluate a multi-turn math agent."""

import argparse
import json
import math
from pathlib import Path

from .data import FAMILIES, make_cases
from .environment import mock_model
from .evaluation import compare_order_paths, evaluate
from .policy import make_qwen_model
from .self_test import self_test
from .sft import train_sft
from .trainer import train


def load_model(path, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True)
    return model.to(device).eval(), tokenizer


def evaluate_model(path, device, cases, args):
    model, tokenizer = load_model(path, device)
    policy = make_qwen_model(model, tokenizer, max_new_tokens=args.max_new_tokens)
    print(f"模型 {path}", flush=True)
    return run_evaluation(policy, cases, args)


def run_evaluation(policy, cases, args):
    options = {"max_turns": args.max_turns, "include_traces": args.trace}
    if args.compare_auto_allocate:
        return compare_order_paths(policy, cases, **options)
    return evaluate(policy, cases, auto_allocate=args.auto_allocate, **options)


def save_report(path, report):
    if path is not None:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"报告保存在 {path}")


def run_model_mode(args, parser, cases):
    if args.model is None or not args.model.is_dir():
        parser.error("--model 必须指向本地模型目录")
    if args.baseline is not None and (args.mode != "eval" or not args.baseline.is_dir()):
        parser.error("--baseline 仅用于 eval，且必须指向本地模型目录")
    if args.mode in {"train", "sft"}:
        if (args.mode == "train" and args.group_size < 2) or not math.isfinite(args.lr) or args.lr <= 0:
            parser.error("group-size 至少为 2，lr 必须是有限正数")
        if args.epochs < 1 or not 0 < args.clip_eps < 1 or not 0 <= args.kl_beta < math.inf:
            parser.error("epochs 至少为 1，clip-eps 介于 0 和 1，kl-beta 须为有限非负数")
        if args.output.exists():
            parser.error(f"输出路径已存在：{args.output}")

    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("当前 PyTorch 环境无法使用 CUDA")
    torch.manual_seed(args.seed)

    if args.mode in {"train", "sft"}:
        model, tokenizer = load_model(args.model, device)
        fit = train_sft if args.mode == "sft" else train
        return fit(model, tokenizer, cases, args)

    baseline = None
    if args.baseline is not None:
        baseline = evaluate_model(args.baseline, device, cases, args)
    result = evaluate_model(args.model, device, cases, args)
    if args.compare_auto_allocate:
        return result
    report = {"model": result}
    if baseline is not None:
        delta = 100 * (result["summary"]["accuracy"] - baseline["summary"]["accuracy"])
        print(f"准确率差值 {delta:+.2f} 个百分点")
        report.update(baseline=baseline, accuracy_delta_pp=delta)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("test", "demo", "sft", "train", "eval"), nargs="?", default="test")
    parser.add_argument("--model", type=Path, help="本地 Hugging Face 模型目录")
    parser.add_argument("--baseline", type=Path, help="eval 时使用同一批题评估基线模型")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/math-agent"))
    parser.add_argument("--report", type=Path, help="保存训练或评估 JSON 报告，须使用新文件名")
    allocation = parser.add_mutually_exclusive_group()
    allocation.add_argument("--auto-allocate", action="store_true", help="订单查询齐备后由规则结算")
    allocation.add_argument("--compare-auto-allocate", action="store_true", help="用同一策略对比两种结算方式")
    parser.add_argument("--trace", action="store_true", help="评估或演示时记录完整轨迹")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--task", choices=("mixed", "orders", *FAMILIES), default="mixed")
    parser.add_argument("--steps", type=int, default=10, help="训练题目数")
    parser.add_argument("--group-size", type=int, default=4, help="每题的完整轨迹数")
    parser.add_argument("--eval-size", type=int, default=10)
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--algorithm", choices=("reinforce", "grpo"), default="reinforce")
    parser.add_argument("--epochs", type=int, default=2, help="GRPO 每组优化轮数，或 SFT 完整遍历轮数")
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    args = parser.parse_args()
    if args.mode == "test":
        self_test()
        return
    if min(args.max_turns, args.max_new_tokens) < 1 or args.seed < 0:
        parser.error("轮数和生成长度必须为正，seed 必须为非负整数")
    if args.auto_allocate or args.compare_auto_allocate:
        if args.task != "orders" or args.mode not in {"demo", "eval"}:
            parser.error("自动结算仅用于 demo/eval --task orders")
        if args.compare_auto_allocate and args.baseline is not None:
            parser.error("自动结算对照使用同一个模型，请去掉 --baseline")
    if args.report is not None and (args.report.exists() or not args.report.parent.is_dir()):
        parser.error("--report 须指向现有目录下的新文件")

    training = args.mode in {"train", "sft"}
    try:
        cases = make_cases(
            args.steps if training else args.eval_size, args.seed,
            split="train" if training else "eval", task=args.task,
        )
        if args.mode == "demo":
            report = run_evaluation(mock_model, cases, args)
        else:
            report = run_model_mode(args, parser, cases)
        save_report(args.report, {
            "mode": args.mode, "task": args.task, "seed": args.seed,
            "auto_allocate": args.auto_allocate, "max_turns": args.max_turns, "max_new_tokens": args.max_new_tokens, **report,
        })
    except (ValueError, ImportError, OSError) as error:
        parser.error(str(error))
