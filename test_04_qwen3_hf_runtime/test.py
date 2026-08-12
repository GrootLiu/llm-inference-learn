"""Complete the TODOs using the standard Hugging Face Qwen3 interface."""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_PROMPT,
    render_chat_prompt,
    resolve_eos_token_ids,
)


def todo(name: str):
    raise NotImplementedError(f"TODO: {name}")


def hf_inference(
    model_path: str,
    prompt: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> list[int]:
    if max_new_tokens < 1:
        return []
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
    ).eval().cuda()
    eos_token_ids = resolve_eos_token_ids(tokenizer, model.generation_config)

    input_text = render_chat_prompt(tokenizer, prompt)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    prompt_length = input_ids.shape[1]

    with torch.inference_mode():
        # Prefill: let Transformers create its native DynamicCache (or the
        # version-compatible equivalent).
        position_ids = todo("prefill position_ids with shape [B, prompt_length]")
        cache_position = todo("prefill cache_position with shape [prompt_length]")
        outputs = todo("prefill model forward with use_cache=True")
        past_key_values = todo("read outputs.past_key_values")
        next_token_id = outputs.logits[:, -1, :].argmax(dim=-1)
        generated_ids = [next_token_id.item()]

        for step in range(max_new_tokens - 1):
            if next_token_id.item() in eos_token_ids:
                break
            attention_mask = todo("append one visible position to attention_mask")
            position_ids = todo("decode position_ids with shape [B, 1]")
            cache_position = todo("decode cache_position with shape [1]")
            outputs = todo("single-token model forward with past_key_values")
            past_key_values = todo("read updated outputs.past_key_values")
            next_token_id = outputs.logits[:, -1, :].argmax(dim=-1)
            generated_ids.append(next_token_id.item())

    print(tokenizer.decode(generated_ids, skip_special_tokens=True))
    print("token_ids:", generated_ids)
    return generated_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    args = parser.parse_args()
    hf_inference(args.model_path, args.prompt, args.max_new_tokens)


if __name__ == "__main__":
    main()

