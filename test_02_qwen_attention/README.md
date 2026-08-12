# Test 02: Qwen Attention Runtime

时间：60-90 分钟。前置要求：完成 Test 01。

## 环境文件

练习包通过 `make_test_inputs.py` 生成合法 RoPE toy 输入，并使用 Hugging Face Qwen3 函数作为独立 oracle：

```text
starter.py                   # 待补全的 GQA/RoPE 函数
reference.py                 # Hugging Face 官方对照
test_runtime.py              # 自动验收
fixtures/test_inputs.pt      # 运行生成脚本后产生
```

本地练习先运行：

```bash
python make_test_inputs.py
```

当前目录中的 `starter.py` 定义了要求实现的独立函数。

运行验收：

```bash
pytest -q test_runtime.py
```

## 任务一：GQA

补全 `repeat_kv`，将：

```text
[B, num_key_value_heads, S, D]
```

扩展为可以与全部 Query heads 计算 Attention 的张量。不能假定 Q 头数等于 KV 头数。

## 任务二：RoPE

补全 `rotate_half` 和 `apply_rotary_pos_emb`。只旋转 Q/K，保持 dtype、device 和形状不变。

## 任务三：完整 GQA Attention

补全 `gqa_attention`，用前两个任务的组件组装完整因果注意力：

```text
RoPE(Q, K) -> repeat_kv(K, V) -> QK^T / sqrt(d) -> causal mask -> softmax -> @ V
```

query 允许比 key 短（`Q <= K`），对应带 KV Cache 的 Decode：query i 位于绝对位置
`K - Q + i`，RoPE 对 query 使用 cos/sin 的最后 Q 个位置。输出为
`[B, num_heads, Q, D]` 的 context（不含输出投影），与 PyTorch SDPA 结果对齐。

## 任务四：RMSNorm

补全 `rms_norm`，语义与 `Qwen3RMSNorm` 完全一致：float32 中归一化，
先转换回输入 dtype，再乘以 weight。

## 验收要求

- 支持 `num_heads=8, num_key_value_heads=2`。
- Prefill 和单 token Decode 均可运行；`gqa_attention` 覆盖 `Q=1, K=5` 的
  cache decode 场景。
- `gqa_attention` 与 SDPA 计算的 Attention 输出在 FP32 和 BF16 下对齐
  （value 参与计算，BF16 使用放宽容差且无 NaN）。
- `rms_norm` 与 `Qwen3RMSNorm` 在 FP32 和 BF16 下逐位对齐。
- BF16 输入无 NaN。

## 允许查阅

PyTorch 官方文档、本地 Transformers 中的 Qwen3 源码，以及运行时打印的张量形状。
