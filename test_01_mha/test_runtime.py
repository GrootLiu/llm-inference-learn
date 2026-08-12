import math

import pytest
import torch
from torch.nn import functional as F

from .modeling_mha import MultiHeadAttention, make_causal_mask


def test_split_and_merge_are_inverse() -> None:
    model = MultiHeadAttention(hidden_size=32, num_heads=4)
    x = torch.randn(2, 7, 32)
    torch.testing.assert_close(model.merge_heads(model.split_heads(x)), x)


def test_split_heads_uses_bnsd_layout() -> None:
    model = MultiHeadAttention(hidden_size=8, num_heads=2)
    x = torch.arange(2 * 3 * 8).reshape(2, 3, 8)
    expected = x.reshape(2, 3, 2, 4).transpose(1, 2)
    actual = model.split_heads(x)
    assert actual.shape == (2, 2, 3, 4)
    torch.testing.assert_close(actual, expected)


def test_causal_mask_prefill() -> None:
    mask = make_causal_mask(4, 4, torch.device("cpu"))
    assert mask.shape == (1, 1, 4, 4)
    assert torch.equal(mask[0, 0], torch.tril(torch.ones(4, 4, dtype=torch.bool)))


def test_causal_mask_single_token_decode() -> None:
    mask = make_causal_mask(1, 5, torch.device("cpu"))
    assert mask.shape == (1, 1, 1, 5)
    assert mask.all()


def test_causal_mask_chunked_decode() -> None:
    mask = make_causal_mask(2, 5, torch.device("cpu"))
    assert mask.shape == (1, 1, 2, 5)
    expected = torch.tensor(
        [
            [True, True, True, True, False],
            [True, True, True, True, True],
        ]
    )
    assert torch.equal(mask[0, 0], expected)


def test_attention_matches_reference_formula() -> None:
    torch.manual_seed(11)
    model = MultiHeadAttention(hidden_size=32, num_heads=4)
    x = torch.randn(2, 6, 32)
    mask = make_causal_mask(6, 6, x.device)

    actual, weights = model(x, mask)

    q = model.split_heads(model.q_proj(x))
    k = model.split_heads(model.k_proj(x))
    v = model.split_heads(model.v_proj(x))
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(model.head_dim)
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    expected_weights = F.softmax(scores, dim=-1)
    expected = model.o_proj(model.merge_heads(torch.matmul(expected_weights, v)))

    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(weights, expected_weights, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_attention_matches_pytorch_sdpa(batch_size: int) -> None:
    torch.manual_seed(19)
    model = MultiHeadAttention(hidden_size=32, num_heads=4)
    x = torch.randn(batch_size, 6, 32)
    mask = make_causal_mask(6, 6, x.device)

    actual, _ = model(x, mask)

    batch, seq_len, _ = x.shape
    q = model.q_proj(x).reshape(batch, seq_len, 4, 8).transpose(1, 2)
    k = model.k_proj(x).reshape(batch, seq_len, 4, 8).transpose(1, 2)
    v = model.v_proj(x).reshape(batch, seq_len, 4, 8).transpose(1, 2)
    context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    context = context.transpose(1, 2).contiguous().reshape(batch, seq_len, 32)
    expected = model.o_proj(context)

    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
