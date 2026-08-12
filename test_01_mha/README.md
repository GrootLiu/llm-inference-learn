# Test 01: Multi-Head Attention Runtime

时间：60-90 分钟。

## 任务零：环境确认

运行参考实现：

```bash
python reference.py
```

它会打印 Q、K、V 和 Attention 输出的形状。SDPA 不返回注意力权重。

## 任务一：补全 MHA

在 `modeling_mha.py` 中补全所有 `TODO`，不得调用：

- `torch.nn.MultiheadAttention`
- `torch.nn.functional.scaled_dot_product_attention`

可以使用 `Linear`、`matmul`、`softmax`、`reshape` 和 `transpose`。

## 输入输出约定

```text
hidden_states: [batch, query_length, hidden_size]
attention_mask: 可广播到 [batch, num_heads, query_length, key_length]
output: [batch, query_length, hidden_size]
```

## 验收

```bash
pytest -q test_runtime.py
```

必须满足：

- 拆头后形状为 `[B, N, S, D]`。
- 合头能恢复原张量。
- causal mask 后不能看到未来 token，覆盖 prefill、单 token decode 和 chunked decode（如 Q=2, K=5）。
- 与参考计算的误差不超过测试容差。
- 支持 batch size 1 和 2（两者均有数值对齐测试）。

## 提示

遇到困难时，打印每一步的 `shape`。重点确认 `K` 在矩阵乘法前交换的是最后两个维度。
