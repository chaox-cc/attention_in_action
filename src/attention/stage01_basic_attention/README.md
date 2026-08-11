# Stage 01：基础 Attention

## 目标

理解一个输入如何与所有输入计算相似度，并通过归一化权重得到上下文向量。
这一阶段直接用输入同时充当 query、key 和 value，暂不引入可训练参数。

## 计算过程

1. 选择第二个 token 作为 query。
2. query 与所有输入做点积，得到 attention score。
3. 使用 softmax 将 score 归一化为 attention weight。
4. 对所有输入进行加权求和，得到 context vector。

## 运行

```bash
uv run python -m attention.stage01_basic_attention.main
```
