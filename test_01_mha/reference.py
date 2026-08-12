import torch
from torch.nn import functional as F


def main() -> None:
    torch.manual_seed(7)
    batch, heads, seq_len, head_dim = 2, 4, 8, 16
    q = torch.randn(batch, heads, seq_len, head_dim)
    k = torch.randn(batch, heads, seq_len, head_dim)
    v = torch.randn(batch, heads, seq_len, head_dim)

    output = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    print("q:", tuple(q.shape))
    print("k:", tuple(k.shape))
    print("v:", tuple(v.shape))
    print("output:", tuple(output.shape))


if __name__ == "__main__":
    main()

