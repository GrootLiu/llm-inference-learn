import torch

try:
    from .toy_model import ToyCausalLM
except ImportError:  # Allow running starter.py directly from this directory.
    from toy_model import ToyCausalLM


def append_kv_cache(
    past_key: torch.Tensor,
    past_value: torch.Tensor,
    new_key: torch.Tensor,
    new_value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("TODO: append on the sequence dimension")


def greedy_generate_with_cache(
    model: ToyCausalLM,
    input_ids: torch.Tensor,
    eos_token_id: int,
    max_new_tokens: int = 32,
) -> torch.Tensor:
    """Generate at most max_new_tokens using one prefill then single-token decode."""
    raise NotImplementedError("TODO: implement prefill/decode generation")
