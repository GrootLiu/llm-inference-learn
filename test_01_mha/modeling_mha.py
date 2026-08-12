import math

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, bias: bool = False):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=bias)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Convert [B, S, H] to [B, N, S, D]."""
        raise NotImplementedError("TODO: reshape and transpose")

    def merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Convert [B, N, S, D] to [B, S, H]."""
        raise NotImplementedError("TODO: transpose and reshape")

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query_states = self.split_heads(self.q_proj(hidden_states))
        key_states = self.split_heads(self.k_proj(hidden_states))
        value_states = self.split_heads(self.v_proj(hidden_states))

        # TODO: [B, N, Q, D] @ [B, N, D, K] -> [B, N, Q, K]
        raise NotImplementedError("TODO: implement attention and output projection")


def make_causal_mask(
    query_length: int,
    key_length: int,
    device: torch.device,
) -> torch.Tensor:
    """Return a boolean mask broadcastable to [B, N, Q, K]."""
    raise NotImplementedError("TODO: support both prefill and decode shapes")
