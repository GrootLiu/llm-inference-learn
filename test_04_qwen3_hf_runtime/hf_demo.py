"""Transformers generate() baseline for a standard Qwen3 checkpoint."""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_PROMPT,
    render_chat_prompt,
    resolve_eos_token_ids,
)


def hf_generate(model_path: str, prompt: str, max_new_tokens: int) -> list[int]:
    if max_new_tokens < 1:
        return []
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
    ).eval().cuda()
    input_text = render_chat_prompt(tokenizer, prompt)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    eos_token_ids = sorted(resolve_eos_token_ids(tokenizer, model.generation_config))
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_token_ids,
        )
    return output[0, inputs["input_ids"].shape[1] :].tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    generated_ids = hf_generate(args.model_path, args.prompt, args.max_new_tokens)
    print(tokenizer.decode(generated_ids, skip_special_tokens=True))
    print("token_ids:", generated_ids)


if __name__ == "__main__":
    main()

