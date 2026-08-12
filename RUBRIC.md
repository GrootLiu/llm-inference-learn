# 评分标准

每次测试按 100 分计算。

| 项目 | 分数 | 判断标准 |
| --- | ---: | --- |
| 程序可运行 | 20 | 无语法错误、接口符合题目约定 |
| 张量形状 | 25 | batch、head、sequence、head_dim 均正确 |
| 数值正确 | 30 | logits、attention output 或 token 与基线对齐 |
| 推理语义 | 15 | mask、position、cache 更新正确 |
| 边界处理 | 10 | 不同长度、EOS、空 cache 等情况正确 |

## 能力分级

| 总体完成度 | 能力状态 |
| --- | --- |
| 只完成 Test 01 | 能实现基础 Attention |
| 完成 Test 01-02 | 能阅读现代 LLM Attention |
| 完成 Test 01-03 | 能实现基本自回归推理 |
| 完成 Test 01-04 | 能修改 Qwen3 Hugging Face 推理代码，具备初级模型 Runtime 开发能力 |
