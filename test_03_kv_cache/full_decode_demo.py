"""Toy baseline: full-sequence greedy decoding without a KV cache."""

import torch

try:
    from .toy_model import ToyCausalLM
except ImportError:  # Allow running this file directly from its directory.
    from toy_model import ToyCausalLM


def generate_full_sequence(
    model: ToyCausalLM,
    input_ids: torch.Tensor,
    eos_token_id: int,
    max_new_tokens: int = 32,
    verbose: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Greedy-decode by re-feeding the full sequence every round (no KV cache).

    Returns the generated ids and the last-position logits of every round, so
    cached implementations can be checked for exact equivalence.
    """
    generated = input_ids.clone()
    step_logits: list[torch.Tensor] = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            seq_len = generated.shape[1]
            position_ids = torch.arange(seq_len, device=generated.device).unsqueeze(0)
            logits = model(generated).logits
            last_logits = logits[:, -1, :]
            if verbose:
                print("input_ids.shape:", tuple(generated.shape))
                print("position_ids:", position_ids.tolist())
                print("logits[:, -1].shape:", tuple(last_logits.shape))
            step_logits.append(last_logits.detach().clone())
            next_token = last_logits.argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=-1)
            if next_token[0, -1].item() == eos_token_id:
                break
    return generated, step_logits


if __name__ == "__main__":
    model = ToyCausalLM().eval()
    tokens, _ = generate_full_sequence(
        model,
        torch.tensor([[1, 4, 7]]),
        model.eos_token_id,
        max_new_tokens=8,
        verbose=True,
    )
    print(tokens.tolist())
