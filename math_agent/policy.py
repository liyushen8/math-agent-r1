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


def action_prompt(tokenizer, problem, messages):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": build_prompt(problem, messages)}],
        tokenize=False,
        add_generation_prompt=True,
    )


def make_qwen_model(model, tokenizer, samples=None, *, max_new_tokens=64):
    import torch

    sampling = samples is not None

    def qwen_model(problem, messages):
        prompt = action_prompt(tokenizer, problem, messages)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = inputs.to(model.device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            sequence = model.generate(
                **inputs,
                do_sample=sampling,
                max_new_tokens=max_new_tokens,
                temperature=1.0,
                top_k=0 if sampling else None,
                top_p=1.0,
                repetition_penalty=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )
        if samples is not None:
            samples.append((sequence, prompt_len))
        text = tokenizer.decode(sequence[0, prompt_len:], skip_special_tokens=True)
        return parse_action(text)

    return qwen_model
