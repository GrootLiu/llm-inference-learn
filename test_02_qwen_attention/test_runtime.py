import pytest
import torch
from torch.nn import functional as F
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3RMSNorm,
    apply_rotary_pos_emb as hf_apply_rotary_pos_emb,
    repeat_kv as hf_repeat_kv,
)

from .make_test_inputs import build_payload
from .starter import (
    apply_rotary_pos_emb,
    gqa_attention,
    repeat_kv,
    rms_norm,
    rotate_half,
)


def test_rope_fixture_uses_valid_angles() -> None:
    payload = build_payload()
    cos = payload["cos"]
    sin = payload["sin"]
    assert cos.shape == (2, 5, 16)
    assert sin.shape == (2, 5, 16)
    assert torch.all(cos.abs() <= 1)
    assert torch.all(sin.abs() <= 1)
    torch.testing.assert_close(cos[..., :8], cos[..., 8:])
    torch.testing.assert_close(sin[..., :8], sin[..., 8:])
    torch.testing.assert_close(cos.square() + sin.square(), torch.ones_like(cos))


def test_rotate_half_has_qwen_layout() -> None:
    x = torch.arange(8).reshape(1, 1, 1, 8)
    expected = torch.tensor([-4, -5, -6, -7, 0, 1, 2, 3]).reshape(1, 1, 1, 8)
    torch.testing.assert_close(rotate_half(x), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rope_matches_hugging_face_prefill(dtype: torch.dtype) -> None:
    payload = build_payload()
    q = payload["query"].to(dtype)
    k = payload["key"].to(dtype)
    cos = payload["cos"].to(dtype)
    sin = payload["sin"].to(dtype)
    expected_q, expected_k = hf_apply_rotary_pos_emb(q, k, cos, sin)
    actual_q, actual_k = apply_rotary_pos_emb(q, k, cos, sin)
    torch.testing.assert_close(actual_q, expected_q)
    torch.testing.assert_close(actual_k, expected_k)
    assert not torch.isnan(actual_q).any()
    assert not torch.isnan(actual_k).any()


def test_rope_matches_hugging_face_single_token_decode() -> None:
    payload = build_payload()
    q = payload["query"][:, :, -1:, :]
    k = payload["key"][:, :, -1:, :]
    cos = payload["cos"][:, -1:, :]
    sin = payload["sin"][:, -1:, :]
    expected = hf_apply_rotary_pos_emb(q, k, cos, sin)
    actual = apply_rotary_pos_emb(q, k, cos, sin)
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])


def test_repeat_kv_matches_hugging_face() -> None:
    payload = build_payload()
    expected = hf_repeat_kv(payload["key"], payload["num_key_value_groups"])
    actual = repeat_kv(payload["key"], payload["num_key_value_groups"])
    assert actual.shape == (2, 8, 5, 16)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "dtype,atol,rtol",
    [(torch.float32, 1e-5, 1e-5), (torch.bfloat16, 1e-2, 1e-2)],
)
def test_gqa_attention_matches_pytorch_sdpa(
    dtype: torch.dtype, atol: float, rtol: float
) -> None:
    payload = build_payload()
    query = payload["query"].to(dtype)
    key = payload["key"].to(dtype)
    value = payload["value"].to(dtype)
    cos = payload["cos"].to(dtype)
    sin = payload["sin"].to(dtype)
    groups = payload["num_key_value_groups"]

    rotated_q, rotated_k = hf_apply_rotary_pos_emb(query, key, cos, sin)
    expected = F.scaled_dot_product_attention(
        rotated_q.float(),
        hf_repeat_kv(rotated_k, groups).float(),
        hf_repeat_kv(value, groups).float(),
        is_causal=True,
    ).to(dtype)

    actual = gqa_attention(query, key, value, cos, sin, groups)
    assert actual.shape == (2, 8, 5, 16)
    assert actual.dtype == dtype
    assert not torch.isnan(actual).any()
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def test_gqa_attention_single_token_decode() -> None:
    """Q=1 with K=5 keys, i.e. one decode step against a populated KV cache."""
    payload = build_payload()
    query = payload["query"][:, :, -1:, :]
    key = payload["key"]
    value = payload["value"]
    cos = payload["cos"]
    sin = payload["sin"]
    groups = payload["num_key_value_groups"]

    rotated_q_full, rotated_k_full = hf_apply_rotary_pos_emb(
        payload["query"], key, cos, sin
    )
    # The single query sits at the last position and may attend to every key.
    expected = F.scaled_dot_product_attention(
        rotated_q_full[:, :, -1:, :],
        hf_repeat_kv(rotated_k_full, groups),
        hf_repeat_kv(value, groups),
    )

    actual = gqa_attention(query, key, value, cos, sin, groups)
    assert actual.shape == (2, 8, 1, 16)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rms_norm_matches_qwen3(dtype: torch.dtype) -> None:
    torch.manual_seed(7)
    module = Qwen3RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        module.weight.copy_(torch.randn(16))
    module = module.to(dtype)
    x = torch.randn(2, 5, 16, dtype=dtype)

    expected = module(x)
    actual = rms_norm(x, module.weight, eps=1e-6)

    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected)
    assert not torch.isnan(actual).any()
