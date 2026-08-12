"""A small causal language model with real self-attention and KV cache support."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ToyOutput:
    logits: torch.Tensor
    past_key_values: tuple[torch.Tensor, torch.Tensor] | None


class ToyCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 41,
        hidden_size: int = 24,
        num_heads: int = 4,
        max_positions: int = 64,
        eos_token_id: int = 40,
        forced_eos_after: int | None = None,
        kv_cache_appender: Callable | None = None,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        torch.manual_seed(2026)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.eos_token_id = eos_token_id
        self.forced_eos_after = forced_eos_after
        # The attention below delegates cache concatenation to this callable,
        # e.g. starter.append_kv_cache. Without it the model cannot decode
        # with a KV cache.
        self.kv_cache_appender = kv_cache_appender
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_positions, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.call_input_lengths: list[int] = []
        self.call_cache_lengths: list[int] = []
        self.call_logits: list[torch.Tensor] = []

    def reset_trace(self) -> None:
        self.call_input_lengths.clear()
        self.call_cache_lengths.clear()
        self.call_logits.clear()

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        return x.reshape(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().reshape(batch, seq_len, self.hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> ToyOutput:
        batch, query_length = input_ids.shape
        past_length = 0 if past_key_values is None else past_key_values[0].shape[-2]
        positions = torch.arange(
            past_length,
            past_length + query_length,
            device=input_ids.device,
        ).unsqueeze(0)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        query = self._split_heads(self.q_proj(hidden))
        new_key = self._split_heads(self.k_proj(hidden))
        new_value = self._split_heads(self.v_proj(hidden))

        if past_key_values is None:
            key, value = new_key, new_value
        else:
            if self.kv_cache_appender is None:
                raise RuntimeError(
                    "Construct ToyCausalLM with kv_cache_appender "
                    "(e.g. starter.append_kv_cache) to decode with a KV cache."
                )
            key, value = self.kv_cache_appender(
                past_key_values[0], past_key_values[1], new_key, new_value
            )

        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        key_positions = torch.arange(key.shape[-2], device=input_ids.device)
        query_positions = torch.arange(
            past_length,
            past_length + query_length,
            device=input_ids.device,
        )
        causal_mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
        scores = scores.masked_fill(~causal_mask, torch.finfo(scores.dtype).min)
        context = torch.matmul(F.softmax(scores, dim=-1), value)
        hidden = self.norm(hidden + self.o_proj(self._merge_heads(context)))
        logits = self.lm_head(hidden)

        if self.forced_eos_after is not None:
            # Suppress natural EOS before the target so the stop position is
            # deterministic regardless of the random weights.
            early_mask = query_positions < self.forced_eos_after - 1
            if early_mask.any():
                logits[:, early_mask, self.eos_token_id] = torch.finfo(logits.dtype).min
            force_mask = query_positions >= self.forced_eos_after - 1
            if force_mask.any():
                logits[:, force_mask, :] = torch.finfo(logits.dtype).min
                logits[:, force_mask, self.eos_token_id] = 0

        self.call_input_lengths.append(query_length)
        self.call_cache_lengths.append(key.shape[-2])
        self.call_logits.append(logits[:, -1, :].detach().clone())
        cache = (key, value) if use_cache else None
        return ToyOutput(logits=logits, past_key_values=cache)
