# Test 03: KV Cache Runtime

时间：60-90 分钟。前置要求：完成 Test 02。

## 任务零：观察基线

目录中的 `toy_model.py` 包含一个带真实 causal self-attention 的小语言模型。`full_decode_demo.py` 每轮输入完整 token 序列，不使用 KV Cache。运行并观察：

```text
input_ids.shape
position_ids
logits[:, -1].shape
```

## 任务一：为 Attention 增加 Cache

补全 `starter.py` 中的 `append_kv_cache`。约定 cache 形状为：

```text
[batch, num_key_value_heads, cached_length, head_dim]
```

空 cache 的 `cached_length` 可以为 0（测试覆盖该边界）。

`toy_model.ToyCausalLM` 自身不实现 cache 拼接：构造时传入
`kv_cache_appender=append_kv_cache`，模型的 Attention 在 Decode 时会调用你的
实现完成拼接。没有它，带 cache 的 forward 会直接报错。

## 任务二：Prefill/Decode

补全 `greedy_generate_with_cache`：

- Prefill 一次输入完整 prompt。
- Decode 每轮只输入最新 token。
- position 从 cache 已有长度开始。
- 遇到 EOS 停止。

Toy 模型的 `eos_token_id` 为 40；EOS 自动测试会在指定位置强制该 token，以保证停止条件可以稳定验收。

## 核心验收

对同一权重和输入，比较每一步最后位置的 logits：

```python
torch.testing.assert_close(
    logits_without_cache,
    logits_with_cache,
    atol=1e-4,
    rtol=1e-4,
)
```

同时检查 cache 长度在每轮 Decode 后增加 1。这是本套测试最重要的等价性验证。

运行：

```bash
pytest -q test_runtime.py
```

测试会验证：

- toy 模型的最后位置 logits 确实依赖前文。
- Prefill 输入完整 prompt，后续调用长度均为 1。
- 每一步 cache logits 与全序列基线一致。
- `append_kv_cache` 沿正确的序列维拼接。
- EOS 能在准确位置停止。
