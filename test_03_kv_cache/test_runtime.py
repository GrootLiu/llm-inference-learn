import torch

from .full_decode_demo import generate_full_sequence
from .starter import append_kv_cache, greedy_generate_with_cache
from .toy_model import ToyCausalLM


def test_append_kv_cache_uses_sequence_dimension() -> None:
    past_key = torch.arange(2 * 2 * 3 * 4).reshape(2, 2, 3, 4)
    past_value = past_key + 1000
    new_key = torch.arange(2 * 2 * 1 * 4).reshape(2, 2, 1, 4) + 2000
    new_value = new_key + 1000
    actual_key, actual_value = append_kv_cache(
        past_key, past_value, new_key, new_value
    )
    assert actual_key.shape == (2, 2, 4, 4)
    assert actual_value.shape == (2, 2, 4, 4)
    torch.testing.assert_close(actual_key, torch.cat((past_key, new_key), dim=-2))
    torch.testing.assert_close(actual_value, torch.cat((past_value, new_value), dim=-2))


def test_append_kv_cache_supports_empty_cache() -> None:
    past_key = torch.empty(2, 2, 0, 4)
    past_value = torch.empty(2, 2, 0, 4)
    new_key = torch.randn(2, 2, 3, 4)
    new_value = torch.randn(2, 2, 3, 4)
    actual_key, actual_value = append_kv_cache(
        past_key, past_value, new_key, new_value
    )
    assert actual_key.shape == (2, 2, 3, 4)
    torch.testing.assert_close(actual_key, new_key)
    torch.testing.assert_close(actual_value, new_value)


def test_toy_model_is_context_sensitive() -> None:
    model = ToyCausalLM().eval()
    left = model(torch.tensor([[1, 2, 3]])).logits[:, -1, :]
    right = model(torch.tensor([[8, 9, 3]])).logits[:, -1, :]
    assert not torch.allclose(left, right)


def test_cached_generation_matches_full_sequence_logits() -> None:
    model = ToyCausalLM(kv_cache_appender=append_kv_cache).eval()
    prompt = torch.tensor([[1, 4, 7, 3]])
    expected_tokens, expected_logits = generate_full_sequence(
        model, prompt, model.eos_token_id, max_new_tokens=6
    )

    model.reset_trace()
    actual_tokens = greedy_generate_with_cache(
        model, prompt, model.eos_token_id, max_new_tokens=6
    )
    actual_logits = model.call_logits

    torch.testing.assert_close(actual_tokens, expected_tokens)
    assert model.call_input_lengths[0] == prompt.shape[1]
    assert all(length == 1 for length in model.call_input_lengths[1:])
    assert model.call_cache_lengths == [
        prompt.shape[1] + step for step in range(len(model.call_cache_lengths))
    ]
    assert len(actual_logits) == len(expected_logits)
    for actual, expected in zip(actual_logits, expected_logits, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_generation_stops_on_eos_at_prefill() -> None:
    model = ToyCausalLM(
        forced_eos_after=3, kv_cache_appender=append_kv_cache
    ).eval()
    prompt = torch.tensor([[1, 4, 7]])
    generated = greedy_generate_with_cache(
        model, prompt, model.eos_token_id, max_new_tokens=10
    )
    assert generated.shape[1] == prompt.shape[1] + 1
    assert generated[0, -1].item() == model.eos_token_id
    assert model.call_input_lengths == [prompt.shape[1]]


def test_generation_stops_on_eos_during_decode() -> None:
    model = ToyCausalLM(
        forced_eos_after=5, kv_cache_appender=append_kv_cache
    ).eval()
    prompt = torch.tensor([[1, 4, 7]])
    generated = greedy_generate_with_cache(
        model, prompt, model.eos_token_id, max_new_tokens=10
    )
    # Two ordinary decode tokens, then EOS forced at absolute position 4.
    assert generated.shape[1] == prompt.shape[1] + 3
    assert generated[0, -1].item() == model.eos_token_id
    assert (generated[0, :-1] != model.eos_token_id).all()
    assert model.call_input_lengths == [3, 1, 1]
    assert model.call_cache_lengths == [3, 4, 5]
