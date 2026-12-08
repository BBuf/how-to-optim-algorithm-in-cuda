## Linear Attention

- causal_product_cuda.cu 是对 Linear Attention 的官方cuda kernel实现进行了一个精简，尽力只保留了forward的逻辑，然后针对三种不同情况下走的 kernel 进行了详细解析。具体见 [【BBuf的CUDA笔记】十，Linear Attention的cuda kernel实现解析](https://mp.weixin.qq.com/s/1EPeU5hsOhB7rNAmmXrZRw) 和 [【BBuf的CUDA笔记】十一，Linear Attention的cuda kernel实现补档](https://mp.weixin.qq.com/s/qDVKclf_AvpZ5qb2Obf4aA)

## 从线性注意力的前缀状态读到 Mamba-2 的分块递推

本目录的 `causal_product_cuda.cu` 针对 causal linear attention。将其写成前缀状态时，当前 token 的 K、V 外积累加进状态，再用 Q 读出。2026 年 10 月 Jane Street 与 NVIDIA 发布的 Mamba-2 cuTile 实现也按块传递状态，不过它要先按时间步衰减旧状态。这个差异决定了两块之间怎样拼接。[cuTile 前向实现说明](https://developer.nvidia.com/blog/accelerating-mamba-2-with-high-performance-forward-pass-kernels-in-nvidia-cuda-tile)

先只看一个标量状态，把一步更新写作 `s_t = a_t * s_(t-1) + u_t`。一整个块对入口状态的作用可以用两个数表示：`gain` 是所有衰减的乘积，`bias` 是块内各项贡献传播到块尾后的总和。两个相邻块组合为 `(a2*a1, a2*b1+b2)`。前一块的贡献还需穿过第二块，因此直接加两个 bias 会丢掉这段衰减。

```python
from math import exp, isclose

def scan_chunk(log_decay, updates):
    # For a chunk, map its incoming state s to gain * s + bias.
    gain, bias = 1.0, 0.0
    for log_a, update in zip(log_decay, updates):
        a = exp(log_a)
        gain, bias = a * gain, a * bias + update
    return gain, bias

log_a = [-0.8, -0.1, -0.3, -2.0, -0.2]
u = [2.0, -1.0, 3.0, 0.5, -4.0]
state = 1.25
for decay, update in zip(log_a, u):
    state = exp(decay) * state + update
for boundary in range(1, len(u)):
    a1, b1 = scan_chunk(log_a[:boundary], u[:boundary])
    a2, b2 = scan_chunk(log_a[boundary:], u[boundary:])
    chunked = (a2 * a1) * 1.25 + (a2 * b1 + b2)
    assert isclose(chunked, state, rel_tol=1e-12, abs_tol=1e-12)
```

论文作者的参考代码先计算块内输出和块末状态，再连接各块边界，最后将块入口状态贡献加回各时间步。cuTile 文章沿这个依赖关系拆成三部分。先由 `chunk_cumsum` 计算对数衰减的前缀和；两个位置之间的衰减可由前缀之差取指数得到。然后由 `fwd_pass_state` 推进块边界状态，`compute_out` 将传入状态的贡献和块内因果项合并生成输出。上面的标量程序只核验块边界公式，文章报告的 B300 数据是作者对完整前向 kernel 的测量。[SSD 原作者的最小实现](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/ssd_minimal.py)
