"""Generate the small local fixture used by the Qwen Attention exercise."""

from pathlib import Path

import torch


def build_payload() -> dict[str, torch.Tensor | int]:
    torch.manual_seed(123)
    batch, query_heads, kv_heads, seq_len, head_dim = 2, 8, 2, 5, 16
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)
    inv_freq = 1.0 / (
        10000 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    freqs = position_ids.float().unsqueeze(-1) * inv_freq.view(1, 1, -1)
    rope_angles = torch.cat((freqs, freqs), dim=-1)
    return {
        "query": torch.randn(batch, query_heads, seq_len, head_dim),
        "key": torch.randn(batch, kv_heads, seq_len, head_dim),
        "value": torch.randn(batch, kv_heads, seq_len, head_dim),
        # Qwen3 passes [B, S, D] cos/sin and unsqueezes the head dimension.
        "cos": rope_angles.cos(),
        "sin": rope_angles.sin(),
        "position_ids": position_ids,
        "num_key_value_groups": query_heads // kv_heads,
    }


def main() -> None:
    fixture_dir = Path(__file__).with_name("fixtures")
    fixture_dir.mkdir(exist_ok=True)
    torch.save(build_payload(), fixture_dir / "test_inputs.pt")
    print(f"wrote {fixture_dir / 'test_inputs.pt'}")


if __name__ == "__main__":
    main()
