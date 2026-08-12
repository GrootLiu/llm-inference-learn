import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError("TODO: rotate the two halves of the last dimension")


def apply_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply [B, S, D] cos/sin to [B, N, S, D] query and key tensors."""
    raise NotImplementedError("TODO: apply RoPE to query and key")


def repeat_kv(hidden_states: torch.Tensor, num_key_value_groups: int) -> torch.Tensor:
    raise NotImplementedError("TODO: expand KV heads for grouped-query attention")


def gqa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_key_value_groups: int,
) -> torch.Tensor:
    """Full causal GQA attention built from the pieces above.

    query: [B, num_heads, Q, D] are the queries for the LAST Q positions;
    key/value: [B, num_key_value_heads, K, D] cover all K positions (K >= Q,
    K > Q corresponds to decoding with a KV cache); cos/sin: [B, K, D].

    Apply RoPE to all K key positions and to the last Q positions for the
    query, expand K/V, then causal attention where query i sits at absolute
    position K - Q + i. Returns the context [B, num_heads, Q, D]
    (no output projection).
    """
    raise NotImplementedError("TODO: assemble RoPE + repeat_kv + causal attention")


def rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Match Qwen3RMSNorm: normalize in float32, cast back, then scale by weight."""
    raise NotImplementedError("TODO: implement RMSNorm")
