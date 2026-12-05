"""Local Qwen policy and optional Ollama adapter."""

import subprocess

from .prompting import build_prompt, parse_action


def ollama_model(problem, messages):
    response = subprocess.run(
        ["ollama.exe", "run", "qwen2.5:0.5b", "--format", "json"],
        input=build_prompt(problem, messages),
        capture_output=True,
        encoding="utf-8",
        check=True,
        timeout=120,
    )
    return parse_action(response.stdout)


def make_qwen_model(model, tokenizer, samples=None, *, max_new_tokens=64):
    import torch
    from transformers import GenerationConfig

    config = GenerationConfig(
        do_sample=samples is not None,
        max_new_tokens=max_new_tokens,
        temperature=1.0,
        top_k=0 if samples is not None else None,
        top_p=1.0,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    def qwen_model(problem, messages):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": build_prompt(problem, messages)}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = inputs.to(model.device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            sequence = model.generate(
                **inputs, generation_config=config, use_model_defaults=False
            )
        if samples is not None:
            samples.append((sequence, prompt_len))
        text = tokenizer.decode(sequence[0, prompt_len:], skip_special_tokens=True)
        return parse_action(text)

    return qwen_model
