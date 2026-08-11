# Attention 学习仓库

这是一个按阶段保存 Attention 学习代码的公共仓库。每个阶段使用独立目录，
`main` 分支始终保留可以运行的版本。

## 学习进度

- [x] Stage 01：不带可训练参数的基础 Attention
- [ ] Stage 02：Self-Attention
- [ ] Stage 03：Multi-Head Attention
- [ ] Stage 04：Transformer Block

## 环境与运行

项目使用 Python 3.12、[uv](https://docs.astral.sh/uv/) 和 PyTorch：

```bash
uv sync
uv run attention
```

也可以直接运行指定阶段：

```bash
uv run python -m attention.stage01_basic_attention.main
```

## 多设备同步约定

开始学习前同步远端并恢复环境：

```bash
git pull --rebase
uv sync
```

离开当前设备前提交并推送进度：

```bash
git add .
git commit -m "study: describe the learning step"
git push
```

设备不使用独立分支；短期实验可以使用 `experiment/*` 分支。阶段完成后可以用
`stage-01`、`stage-02` 这样的 Git tag 标记里程碑。

数据集、模型权重、训练日志、虚拟环境和本地配置不会提交到仓库。
