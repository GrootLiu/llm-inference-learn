# 环境文件说明

练习包中的 Test 01-03 使用本地 toy 数据和随机权重；Test 04 使用标准 Transformers 和一个公开 Qwen3 checkpoint。

## Test 02

运行：

```bash
python test_02_qwen_attention/make_test_inputs.py
```

这会在 `test_02_qwen_attention/fixtures/` 生成 `test_inputs.pt`。

## Test 03

`test_03_kv_cache/full_decode_demo.py` 是不使用 KV Cache 的 toy 基线，只依赖 PyTorch。

## Test 04

只需准备：

```text
Qwen3 checkpoint       # 例如本地 Qwen3-4B-Instruct 目录
```

不再需要定制 `modeling_qwen3.py`。checkpoint 不包含在练习包内，因为模型权重体积较大。
