"""Independent verifier for the standard Hugging Face Qwen3 runtime."""

import argparse
import gc

import torch
from transformers import AutoTokenizer

import test as student_module
from common import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_PROMPT,
    cache_tensors,
    render_chat_prompt,
)
from hf_demo import hf_generate


def install_hooks(model, observer: dict) -> None:
    observer["num_hidden_layers"] = model.config.num_hidden_layers
    original_forward = model.forward

    def hooked_forward(*args, **kwargs):
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        observer["input_lengths"].append(input_ids.shape[1])
        observer["has_past"].append(kwargs.get("past_key_values") is not None)
        observer["use_cache"].append(kwargs.get("use_cache"))

        for name in ("attention_mask", "position_ids", "cache_position"):
            value = kwargs.get(name)
            observer[name].append(None if value is None else value.detach().cpu().clone())

        output = original_forward(*args, **kwargs)
        tensors = cache_tensors(output.past_key_values)
        observer["cache_tensor_counts"].append(len(tensors))
        observer["cache_lengths"].append(sorted({tensor.shape[-2] for tensor in tensors}))
        if torch.isnan(output.logits).any() or any(torch.isnan(tensor).any() for tensor in tensors):
            observer["found_nan"] = True
        return output

    model.forward = hooked_forward


class HookedLoader:
    def __init__(self, model_cls, observer: dict):
        self.model_cls = model_cls
        self.observer = observer

    def from_pretrained(self, *args, **kwargs):
        model = self.model_cls.from_pretrained(*args, **kwargs)
        install_hooks(model, self.observer)
        return model


def tensor_values(tensor: torch.Tensor | None):
    return None if tensor is None else tensor.flatten().tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    args = parser.parse_args()

    expected_ids = hf_generate(args.model_path, args.prompt, args.max_new_tokens)
    gc.collect()
    torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    prompt_text = render_chat_prompt(tokenizer, args.prompt)
    prompt_inputs = tokenizer(prompt_text, return_tensors="pt")
    prompt_length = prompt_inputs["input_ids"].shape[1]

    observer = {
        "input_lengths": [],
        "has_past": [],
        "use_cache": [],
        "attention_mask": [],
        "position_ids": [],
        "cache_position": [],
        "cache_tensor_counts": [],
        "cache_lengths": [],
        "found_nan": False,
    }
    original_loader = student_module.AutoModelForCausalLM
    student_module.AutoModelForCausalLM = HookedLoader(original_loader, observer)
    try:
        actual_ids = student_module.hf_inference(
            args.model_path, args.prompt, args.max_new_tokens
        )
    finally:
        student_module.AutoModelForCausalLM = original_loader

    errors = []
    if actual_ids != expected_ids:
        errors.append(f"token mismatch: expected {expected_ids}, got {actual_ids}")

    call_count = len(actual_ids)
    expected_input_lengths = (
        [prompt_length] + [1] * (call_count - 1) if call_count else []
    )
    if observer["input_lengths"] != expected_input_lengths:
        errors.append(
            f"input lengths: expected {expected_input_lengths}, got {observer['input_lengths']}"
        )

    expected_has_past = [False] + [True] * (call_count - 1) if call_count else []
    if observer["has_past"] != expected_has_past:
        errors.append(
            f"past_key_values usage: expected {expected_has_past}, got {observer['has_past']}"
        )
    if observer["use_cache"] != [True] * call_count:
        errors.append(f"every forward must set use_cache=True, got {observer['use_cache']}")

    expected_positions = (
        [list(range(prompt_length))]
        + [[prompt_length + step] for step in range(call_count - 1)]
        if call_count
        else []
    )
    actual_positions = [tensor_values(value) for value in observer["position_ids"]]
    actual_cache_positions = [tensor_values(value) for value in observer["cache_position"]]
    if actual_positions != expected_positions:
        errors.append(f"position_ids: expected {expected_positions}, got {actual_positions}")
    if actual_cache_positions != expected_positions:
        errors.append(
            f"cache_position: expected {expected_positions}, got {actual_cache_positions}"
        )

    expected_mask_lengths = [prompt_length + step for step in range(call_count)]
    if len(observer["attention_mask"]) != call_count:
        errors.append("attention_mask was not supplied on every forward call")
    else:
        for step, (mask, expected_length) in enumerate(
            zip(observer["attention_mask"], expected_mask_lengths, strict=True)
        ):
            if mask is None or tuple(mask.shape) != (1, expected_length):
                shape = None if mask is None else tuple(mask.shape)
                errors.append(
                    f"attention_mask call {step}: expected shape (1, {expected_length}), got {shape}"
                )
            elif not torch.all(mask == 1):
                errors.append(f"attention_mask call {step} must expose the complete prefix")

    expected_cache_count = 2 * observer.get("num_hidden_layers", 0)
    expected_cache_counts = [expected_cache_count] * call_count
    if observer["cache_tensor_counts"] != expected_cache_counts:
        errors.append(
            f"cache tensor counts: expected {expected_cache_counts}, "
            f"got {observer['cache_tensor_counts']}"
        )

    expected_cache_lengths = [[prompt_length + step] for step in range(call_count)]
    if observer["cache_lengths"] != expected_cache_lengths:
        errors.append(
            f"cache lengths: expected {expected_cache_lengths}, got {observer['cache_lengths']}"
        )
    if observer["found_nan"]:
        errors.append("NaN detected in logits or KV cache")

    if errors:
        print("FAILED:")
        for error in errors:
            print(" -", error)
        raise SystemExit(1)
    print(
        f"PASS: {len(actual_ids)} tokens match the Transformers baseline and all runtime checks hold."
    )


if __name__ == "__main__":
    main()
