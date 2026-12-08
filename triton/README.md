# Triton 学习笔记

可对照阅读[从 Triton IR 到 GPU kernel 的实现与调优](../RESOURCES.md#triton-与-gpu-算子-dsl)。

## 目录结构

```
triton/
├── code/        # Triton / PyTorch 代码实现
└── meetup/      # Triton 中国 Meetup slides 汇总
```

## code/

依赖：

```
torch
triton
flash_attn
apex
```

| 文件 | 内容 |
|------|------|
| `layernorm.py` | Triton LayerNorm 实现 |
| `benchmark_layernorm.py` | PyTorch / Apex / Triton 三种实现基准测试 |
| `attention_in_pytorch.py` | PyTorch Attention 实现 |
| `flash_attention_v1_in_pytorch.py` | Flash Attention V1 PyTorch 实现 |
| `flash_attention_v2_in_pytorch.py` | Flash Attention V2 PyTorch 实现 |
| `flash_attention_v2_in_triton.py` | Flash Attention V2 Triton 实现 |

### 对照 FlashAttention 的两种分块顺序

两个纯 PyTorch 脚本只依赖 `torch`，直接运行各自文件即可校验。输入取 19 个 query、31 个 key，各用 7 行、11 列的 tile，最后两个轴都有短块。v1 先遍历 K/V，读回已归一化的输出，再按新分母更新。v2 先固定 Q 块，在内部循环累积未归一化的分子，最后只除一次。两者实现的参考式都是 `softmax(Q @ K.T) @ V`。用 PyTorch SDPA 作参考时需显式给 `scale=1.0` 才对应这里的未缩放分数。[FlashAttention-2 论文](https://arxiv.org/abs/2307.08691)

对 FP16 和 BF16 输入，两版都将当前 Q/K/V tile 转为 FP32，再计算分数、指数和与加权 V，最终输出转回输入 dtype。例子中 256 个相同权重对应 256 个值 1000，正确均值仍是 1000，但未归一化分子 256000 超出了 FP16 上限。在仓库根目录运行 `python triton/code/test_flash_attention_reference.py` 可以检查这一场景，以及 BF16 长序列中逐块累加的精度。

## meetup/

Triton 中国生态 Meetup 历期 slides，视频回放参见各 README 中的链接。
