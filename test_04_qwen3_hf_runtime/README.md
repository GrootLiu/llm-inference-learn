# Test 04: Standard Hugging Face Qwen3 Runtime

时间：60-90 分钟。前置要求：完成 Test 03。

## 环境准备

本题只依赖标准 Transformers 和一个公开 Qwen3 checkpoint，不需要定制的 `modeling_qwen3.py`。

```text
common.py       # prompt、EOS 和 cache 兼容工具
hf_demo.py      # model.generate() 正确基线
test.py         # 待补全的标准 HF Prefill/Decode
verify.py       # 独立自动验收
```

先确认 checkpoint 和 GPU 环境：

```bash
python hf_demo.py /path/to/Qwen3-checkpoint \
  --prompt "Who is Donald Trump?" \
  --max-new-tokens 32
```

## 任务一：标准 HF Prefill

补全 `test.py` 中的 Prefill TODO：

- 根据 2D `attention_mask` 构造 `[B, prompt_length]` 的 `position_ids`。
- 构造 `[prompt_length]` 的 `cache_position`。
- 调用 `AutoModelForCausalLM.forward(use_cache=True, return_dict=True)`。
- 从 `outputs.past_key_values` 取得 Transformers 原生 cache。
- 从最后位置 logits 选择第一个 token。

不要自己计算 RoPE，也不要创建空 KV tensor。标准 Qwen3 会在模型内部处理 RoPE，并创建与当前 Transformers 版本兼容的 cache。

## 任务二：单 token Decode

每轮只输入上一步生成的 `[B, 1]` token：

- 为 2D `attention_mask` 追加一个可见位置。
- `position_ids` 为当前 token 的绝对位置，形状 `[B, 1]`。
- `cache_position` 使用相同绝对位置，形状 `[1]`。
- 将上一轮 `outputs.past_key_values` 传回模型。
- 更新 cache，并在任意 EOS token 出现时停止。

Prefill 生成的第一个 token 计入 `max_new_tokens`，因此 Decode 最多调用 `max_new_tokens - 1` 次。

## 验收

```bash
python verify.py /path/to/Qwen3-checkpoint \
  --prompt "Who is Donald Trump?" \
  --max-new-tokens 32
```

Verifier 会独立检查：

- token IDs 与 `generate(do_sample=False)` 完全一致；
- 第一次输入完整 prompt，后续输入长度均为 1；
- 每次显式设置 `use_cache=True`；
- Prefill 不传旧 cache，Decode 必须传回原生 cache；
- `position_ids` 和 `cache_position` 连续递增；
- 2D attention mask 每轮增长 1，且完整前缀可见；
- cache 包含每层的 Key 和 Value，共 `2 * num_hidden_layers` 个张量；
- 所有层 cache 长度同步增长，logits/cache 不包含 NaN。

以逻辑正确性为核心，不要求额外的性能和显存优化。

