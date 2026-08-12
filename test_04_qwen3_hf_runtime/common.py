from collections.abc import Iterable

import torch


DEFAULT_PROMPT = "Who is Donald Trump?"
DEFAULT_MAX_NEW_TOKENS = 32


def render_chat_prompt(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def resolve_eos_token_ids(tokenizer, generation_config=None) -> set[int]:
    values = []
    if generation_config is not None:
        values.append(getattr(generation_config, "eos_token_id", None))
    values.append(getattr(tokenizer, "eos_token_id", None))
    result: set[int] = set()
    for value in values:
        if value is None:
            continue
        if isinstance(value, int):
            result.add(value)
        elif isinstance(value, Iterable):
            result.update(int(item) for item in value)
    return result


def cache_tensors(past_key_values) -> list[torch.Tensor]:
    """Normalize current and legacy Transformers cache representations."""
    if past_key_values is None:
        return []

    layers = getattr(past_key_values, "layers", None)
    if layers is not None:
        tensors = []
        for layer in layers:
            key = getattr(layer, "keys", None)
            value = getattr(layer, "values", None)
            if key is not None:
                tensors.append(key)
            if value is not None:
                tensors.append(value)
        if tensors:
            return tensors

    key_cache = getattr(past_key_values, "key_cache", None)
    value_cache = getattr(past_key_values, "value_cache", None)
    if key_cache is not None and value_cache is not None:
        return [tensor for pair in zip(key_cache, value_cache) for tensor in pair]

    if isinstance(past_key_values, (tuple, list)):
        tensors = []
        for layer in past_key_values:
            if isinstance(layer, (tuple, list)):
                tensors.extend(tensor for tensor in layer if torch.is_tensor(tensor))
            elif torch.is_tensor(layer):
                tensors.append(layer)
        return tensors

    to_legacy_cache = getattr(past_key_values, "to_legacy_cache", None)
    if callable(to_legacy_cache):
        return cache_tensors(to_legacy_cache())
    return []

