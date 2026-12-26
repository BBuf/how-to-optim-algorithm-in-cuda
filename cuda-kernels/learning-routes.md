# 从一篇文章走到一个实验

手头没有 CUDA 环境也可以直接看[最后三个问题](#三个可复算的问题)，用 Python 算就行。下面的命令都从仓库根目录运行。

## 访存与 profiling

1. 拿一个 warp 连续读 32 个元素的例子，先改首地址，再改步长，画出请求覆盖的内存段。[Mark Harris · How to Access Global Memory Efficiently](https://developer.nvidia.com/blog/how-access-global-memory-efficiently-cuda-c-kernels/)
2. 让线程把数据搬进 shared memory 后交给另一组线程读。找出代码里哪一道屏障保证数据已经写完。[Mark Harris · Using Shared Memory](https://developer.nvidia.com/blog/using-shared-memory-cuda-cc/)
3. 矩阵转置很适合把两层问题分开研究。先看合并写入怎样改善带宽，再看为什么把 shared tile 的一维从 32 改成 33。[Mark Harris · An Efficient Matrix Transpose](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)
4. 把 reduction 里的通信范围从全局缩小到 block，再到 warp。对照本文代码和仓库里的 v0、v8，数出各自写回多少个部分和。[Superjomn · Reduce kernel in CUDA](https://superjomn.github.io/posts/reduce-cuda/)
5. 用同一段代码分别测主机时间和 CUDA event 时间，检查异步提交、预热和缓存各自影响哪组数据。[Lawrence Atkins、David MacLeod · How to Accurately Time CUDA Kernels in PyTorch](https://blog.speechmatics.com/cuda-timings)
6. 沿 NVTX 区间看 CPU 提交与 GPU 执行之间的空白，把吞吐下降定位到某一次迭代。[Tim在路上 · 使用 Nsight Profiling 工具对大模型进行性能调优](https://zhuanlan.zhihu.com/p/718956195)
7. 最后查 Nsight Compute 怎样收集不同指标，重点读 Replay 和 Memory Chart 两节。不同 replay 策略可能改变缓存条件。[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

运行前猜一下，输入从 512 个数变成 513 个数，两次 launch 各有几个线程从输入读数据？

```sh
nvcc -O3 -arch=native cuda-kernels/reduce/reduce_v8_shfl_down_sync_pack.cu -o /tmp/reduce-v8
/tmp/reduce-v8 512
/tmp/reduce-v8 513
```

[v8](reduce/reduce_v8_shfl_down_sync_pack.cu) 的 `tid` 是全局线程号。两次实验的第一轮都有 128 个线程读 `float4`。多出来的第 513 个数归线程 0，它已经读了第一组 4 个数。多启动的那个 block 没读输入，却要写一个 0。第二轮读部分和的线程才从 2 个变成 3 个。你可以再试试 [1,027 和 1,028](reduce/README.md#v0-launch-count)，或者[用同一套 CUDA event 比较 v0、v8 和 CUB](reduce/README.md#h200-reduction-benchmark)。

## CuTe 到 Tensor Core

1. 给定 shape 和 stride，从坐标算出存储位置。尤其注意带空洞的布局有多少个元素、占用多少个地址。[CUTLASS · CuTe Layouts](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html)
2. 把两个 layout 复合起来，跟踪一次 divide 后的 tile 内坐标和 tile 编号。[CUTLASS · CuTe Layout Algebra](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html)
3. 将 CopyOperation、Traits、Atom 对应到一条硬件指令和实际执行它的线程，区分线程布局与数据布局。[reed · CuTe 之 Copy 抽象](https://zhuanlan.zhihu.com/p/666232173)
4. 看 `ldmatrix` 的源地址由哪些 lane 提供，目标寄存器由哪些 lane 持有。转置版本会改变映射。[Lei Mao · CuTe ldmatrix](https://leimao.github.io/blog/CuTe-ldmatrix/)
5. 沿一个 MMA atom 看 A、B 和累加器的 thread/value 布局，理解 `partition_A/B/C` 各自返回了什么。[CUTLASS · CuTe’s support for Matrix Multiply-Accumulate instructions](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0t_mma_atom.html)
6. 将 atom 复制到更大的 tile，手算某个 lane 在输出矩阵中对应的位置。[Lei Mao · CuTe Tiled MMA](https://leimao.github.io/blog/CuTe-Tiled-MMA/)
7. 进到 Hopper GEMM 的主循环，跟踪生产者填充的 stage 怎样交给消费者使用，找出一个 stage 可以安全重用的时刻。[Colfax Research · Efficient GEMM kernel designs with Pipelining](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/)

给定 `shape=(3,2), stride=(1,4)`，第二列从哪个地址开始？拿纸算一遍，再和 [layout_padding.cu](../cutlass/code/cute-examples/layout_padding.cu) 的输出对一下。把 `CUTLASS_DIR` 设为包含 `include/cute` 的源码根目录。程序只执行主机代码，原例用的是 CUTLASS 3.9.2 的头文件。

```sh
nvcc -std=c++17 -I"$CUTLASS_DIR/include" cutlass/code/cute-examples/layout_padding.cu -o /tmp/layout-padding
/tmp/layout-padding
```

这里的偏移量是 `row + 4 * col`。两列依次占用 `0,1,2` 和 `4,5,6`，地址 3 留空。所以 `size` 数出 6 个元素，按最大偏移量加一分配则要留 `cosize=7` 个位置。

## 推理 kernel 实战

1. 从 prefill 与 decode 的算术强度差异出发，分别列出权重读取、KV cache 和 batch 对性能的影响。[NVIDIA · Mastering LLM Techniques: Inference Optimization](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)
2. 对单条短 query，沿 KV 长度增加并行度，再合并各分块的归一化结果。留意新增的中间读写。[Stanford CRFM · Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)
3. 从连续 KV 转到 paged KV，追踪从请求到 cache page 再到 token 的寻址过程。[FlashInfer · Accelerating Self-Attentions for LLM Serving](https://flashinfer.ai/2024/02/02/introduce-flashinfer.html)
4. 看带缓存前缀的 prefill 如何给 Q 与 KV 分配不同的区间，尝试手算最后一个 tile 的 mask。[DefTruth · vLLM Prefix Prefill Kernel](https://zhuanlan.zhihu.com/p/695799736)
5. 把页表、稀疏模式与调度参数分开，理解 attention 后端需要在哪些信息已知之后才能选择 kernel。[FlashInfer 0.2 · Efficient and Customizable Kernels for LLM Inference Serving](https://flashinfer.ai/2024/12/16/flashinfer-v02-release.html)
6. 把输入换成分给不同专家的小矩阵。看 grouped GEMM 如何安排 tile，让相邻任务有机会重复使用已在缓存中的权重。[PyTorch · Accelerating MoE’s with a Triton Persistent Cache-Aware Grouped GEMM Kernel](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/)
7. 最后看一个会改变待验证 token 数的解码算法。即使模型权重和 GPU 相同，线性层看到的 M 也可能变化。[LMSYS · Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](https://www.lmsys.org/blog/2023-11-21-lookahead-decoding/)

把后端设成 `gemv`，就一定会用到 GEMV kernel 吗？从 [H200 的测量记录](../large-language-model/kernels/sglang-bf16-skinny/)挑四行。只改 M，或只换投影，分别看 Python 最后调了什么、GPU 跑了什么。

```sh
python3 - <<'PY'
import csv
from pathlib import Path

data = Path("large-language-model/kernels/sglang-bf16-skinny/data")
for row in csv.DictReader((data / "gemv.csv").open()):
    if row["m"] in {"1", "2"}:
        print(row["projection"], row["m"], row["route"], row["cuda_kernel_names"])
PY
```

## 三个可复算的问题

下面只用 Python 3 标准库。前两个例子算字节数和搬运次数，第三个读 H200 的 CSV。

### 1. NVFP4 的 scale 要多占多少空间？

按[CuTe DSL 的 NVFP4 示例](../RESOURCES.md#cute-dsl-与-blackwell-流水线)找出 `ab_dtype`、`sf_dtype`、`sf_vec_size`。把 A 看成 M 行，每行 K 个值，B 看成 N 行，每行 K 个值。每个值占 4 位，沿 K 每 16 个值共享一个 8 位 scale。先计算一次矩阵乘的两份输入中有多少有效数据。

```sh
python3 - <<'PY'
M, N, K = 128, 256, 1024
group = 16
assert K % group == 0
for label, rows in (("A", M), ("B", N), ("A+B", M + N)):
    values = rows * K // 2
    scales = rows * (K // group)
    print(label, values, scales, values + scales, f"{scales / values:.1%}")
PY
```

| 输入 | FP4 数据（字节） | 块缩放因子（字节） | 合计（字节） |
| --- | ---: | ---: | ---: |
| A | 65536 | 8192 | 73728 |
| B | 131072 | 16384 | 147456 |
| A+B | 196608 | 24576 | 221184 |

这里容易把两个分母弄混。比只存 FP4 多了 `24576 / 196608 = 12.5%`，但 scale 占总输入的 `24576 / 221184 ≈ 11.1%`。这里只算有效输入，没算输出、布局填充和额外的全局缩放因子。要估算 HBM 流量，还得看哪些数据会重复加载、哪些读能命中缓存。

[Triton 和 Gluon 教程](../RESOURCES.md#triton-与-gluon-的调度实验)里可以接着看 scale 怎么排成连续地址，又怎么搬进 TMEM。

### 2. 每步都选四个专家，搬运次数会一样吗

有 8 个专家，GPU 上有 4 个空槽。每步都挑 4 个不同的专家，用完保留在 GPU 上，下一步只替换用不到的。假设每份权重一样大、只读，看下面三组请求各要搬多少份。

```sh
python3 - <<'PY'
for name, requests in {
    "reuse": ["0123", "0123", "0123", "0123"],
    "rotate": ["0123", "2345", "4567", "6701"],
    "disjoint": ["0123", "4567", "0123", "4567"],
}.items():
    resident = set()
    copies = []
    for request in requests:
        active = set(request)
        assert len(active) == 4
        copies.append(len(active - resident))
        resident = active
    print(name, copies, sum(copies))
PY
```

第一次都要搬 4 份。`rotate` 每次留下两个专家，所以四步共搬 `4 + 2 + 2 + 2 = 10` 份，另外两组分别是 4 和 16 份。若一步要用 6 个专家，4 个槽不够了。[Paged Experts 的 waves](../RESOURCES.md#moe-权重与通信)讲了怎样拆开算、再合并结果。对照同一节的 MegaMoE 时，先分清跨卡传输的是权重、激活还是计算结果。

### 3. 多大差异值得继续测

QKV 的 M=2 没换 kernel，为什么耗时还能差 2 µs 以上？[SGLang 测量程序](../large-language-model/kernels/sglang-bf16-skinny/sweep.py)在 eager 下逐次提交 20 次调用，CUDA Graph 下把 20 次调用一起回放。每个 `batch_i_us` 都是这 20 次的平均耗时。[FlashInfer 的调优策略](../RESOURCES.md#推理性能分析)也区分这两种运行方式。

打印两边五组均值的范围和中位数之差，看看差异集中在哪里。

```sh
python3 - <<'PY'
import csv
import json
from pathlib import Path
from statistics import median

data = Path("large-language-model/kernels/sglang-bf16-skinny/data")

def sample(stem, m):
    with (data / f"{stem}.csv").open() as handle:
        row, = (r for r in csv.DictReader(handle)
                if (r["projection"], r["m"], r["n"], r["k"]) ==
                   ("qkv", str(m), "6144", "4096"))
    times = [float(row[f"batch_{i}_us"]) for i in range(1, 6)]
    return times, json.loads(row["cuda_kernel_names"])

for mode, suffix in (("eager", ""), ("graph", "-graph")):
    for m in (1, 2):
        a, ka = sample("auto" + suffix, m)
        b, kb = sample("gemv" + suffix, m)
        overlap = max(min(a), min(b)) <= min(max(a), max(b))
        print(mode, m, f"{median(b) - median(a):+.2f}",
              f"[{min(a):.2f}, {max(a):.2f}]", f"[{min(b):.2f}, {max(b):.2f}]",
              "overlap", overlap, "same kernel names", ka == kb)
PY
```

| H200 存档 | M | auto 范围（µs） | gemv 范围（µs） | 中位数差值（µs） | 范围重叠 | kernel 名称相同 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| eager | 1 | 15.57–16.03 | 15.71–17.21 | +0.36 | 是 | 否 |
| eager | 2 | 15.84–16.44 | 18.48–19.48 | +2.45 | 否 | 是 |
| CUDA Graph | 1 | 14.05–14.39 | 16.19–16.68 | +2.42 | 否 | 否 |
| CUDA Graph | 2 | 14.66–14.84 | 14.81–14.94 | +0.11 | 是 | 是 |

差值按 `gemv − auto` 算。M=2 的两列，eager 最快的 `gemv` 还比最慢的 `auto` 多用约 2.04 µs。改成图回放，两边的范围已经重叠了。如果接着查，我会先在时间线上看 eager 的两次调用之间有没有空隙。

两个后端分进程测，每个进程各跑五组，不能把同一组号当成同一测量时刻。仅看取值范围也判断不了差异是否显著。要判断差异能否复现，可以固定输入和 stream，交错跑两个后端，逐轮记下时钟和 launch 参数。
