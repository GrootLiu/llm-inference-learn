"""Generate official Hugging Face Qwen3 reference outputs."""

from pathlib import Path

import torch
from transformers.models.qwen3.modeling_qwen3 import (
    apply_rotary_pos_emb as hf_apply_rotary_pos_emb,
    repeat_kv as hf_repeat_kv,
)


def main() -> None:
    fixture_path = Path(__file__).with_name("fixtures") / "test_inputs.pt"
    payload = torch.load(fixture_path, weights_only=True)
    q, k = hf_apply_rotary_pos_emb(
        payload["query"], payload["key"], payload["cos"], payload["sin"]
    )
    repeated_k = hf_repeat_kv(payload["key"], payload["num_key_value_groups"])
    print("rotated query:", tuple(q.shape))
    print("rotated key:", tuple(k.shape))
    print("repeated key:", tuple(repeated_k.shape))


if __name__ == "__main__":
    main()

