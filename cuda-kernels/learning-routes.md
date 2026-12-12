# 从一篇文章走到一个实验

以下命令从仓库根目录运行。

## 访存与 profiling

1. 拿一个 warp 连续读 32 个元素的例子，先改首地址，再改步长，画出请求覆盖的内存段。[Mark Harris · How to Access Global Memory Efficiently](https://developer.nvidia.com/blog/how-access-global-memory-efficiently-cuda-c-kernels/)
2. 让线程把数据搬进 shared memory 后交给另一组线程读。找出代码里哪一道屏障保证数据已经写完。[Mark Harris · Using Shared Memory](https://developer.nvidia.com/blog/using-shared-memory-cuda-cc/)
3. 矩阵转置很适合把两层问题分开研究。先看合并写入怎样改善带宽，再看为什么把 shared tile 的一维从 32 改成 33。[Mark Harris · An Efficient Matrix Transpose](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)
4. 把 reduction 里的通信范围从全局缩小到 block，再到 warp。对照本文代码和仓库里的 v0、v8，数出各自写回多少个部分和。[Superjomn · Reduce kernel in CUDA](https://superjomn.github.io/posts/reduce-cuda/)
5. 用同一段代码分别测主机时间和 CUDA event 时间，检查异步提交、预热和缓存各自影响哪组数据。[Lawrence Atkins、David MacLeod · How to Accurately Time CUDA Kernels in PyTorch](https://blog.speechmatics.com/cuda-timings)
6. 沿 NVTX 区间看 CPU 提交与 GPU 执行之间的空白，把吞吐下降定位到某一次迭代。[Tim在路上 · 使用 Nsight Profiling 工具对大模型进行性能调优](https://zhuanlan.zhihu.com/p/718956195)
7. 最后查 Nsight Compute 怎样收集不同指标，重点读 Replay 和 Memory Chart 两节。不同 replay 策略可能改变缓存条件。[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

**练习**　在 CUDA 机器上分别输入 512 和 513 个数，核对 CPU 求和与 kernel 结果，并解释增加一个元素后第一轮多出的 block。接着用[同一套 CUDA event 比较 v0、v8 和 CUB](reduce/README.md#h200-reduction-benchmark)。

```sh
nvcc -O3 -arch=native cuda-kernels/reduce/reduce_v8_shfl_down_sync_pack.cu -o /tmp/reduce-v8
/tmp/reduce-v8 512
/tmp/reduce-v8 513
```

## CuTe 到 Tensor Core

1. 给定 shape 和 stride，从坐标算出存储位置。尤其注意带空洞的布局有多少个元素、占用多少个地址。[CUTLASS · CuTe Layouts](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html)
2. 把两个 layout 复合起来，跟踪一次 divide 后的 tile 内坐标和 tile 编号。[CUTLASS · CuTe Layout Algebra](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html)
3. 将 CopyOperation、Traits、Atom 对应到一条硬件指令和实际执行它的线程，区分线程布局与数据布局。[reed · CuTe 之 Copy 抽象](https://zhuanlan.zhihu.com/p/666232173)
4. 看 `ldmatrix` 的源地址由哪些 lane 提供，目标寄存器由哪些 lane 持有。转置版本会改变映射。[Lei Mao · CuTe ldmatrix](https://leimao.github.io/blog/CuTe-ldmatrix/)
5. 沿一个 MMA atom 看 A、B 和累加器的 thread/value 布局，理解 `partition_A/B/C` 各自返回了什么。[CUTLASS · CuTe’s support for Matrix Multiply-Accumulate instructions](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0t_mma_atom.html)
6. 将 atom 复制到更大的 tile，手算某个 lane 在输出矩阵中对应的位置。[Lei Mao · CuTe Tiled MMA](https://leimao.github.io/blog/CuTe-Tiled-MMA/)
7. 进到 Hopper GEMM 的主循环，跟踪生产者填充的 stage 怎样交给消费者使用，找出一个 stage 可以安全重用的时刻。[Colfax Research · Efficient GEMM kernel designs with Pipelining](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/)

**练习**　先写下 `shape=(3,2), stride=(1,4)` 六个坐标的地址，再运行[带断言的 CuTe 程序](../cutlass/code/cute-examples/layout_padding.cu)。回答为什么 `size=6`、`cosize=7`，哪个地址没有元素。设 `CUTLASS_DIR` 指向包含 `include/cute` 的 CUTLASS 源码根目录。此例只运行主机代码，实测使用 CUTLASS 3.9.2 的头文件。

```sh
nvcc -std=c++17 -I"$CUTLASS_DIR/include" cutlass/code/cute-examples/layout_padding.cu -o /tmp/layout-padding
/tmp/layout-padding
```

## 推理 kernel 实战

1. 从 prefill 与 decode 的算术强度差异出发，分别列出权重读取、KV cache 和 batch 对性能的影响。[NVIDIA · Mastering LLM Techniques: Inference Optimization](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)
2. 对单条短 query，沿 KV 长度增加并行度，再合并各分块的归一化结果。留意新增的中间读写。[Stanford CRFM · Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)
3. 从连续 KV 转到 paged KV，追踪从请求到 cache page 再到 token 的寻址过程。[FlashInfer · Accelerating Self-Attentions for LLM Serving](https://flashinfer.ai/2024/02/02/introduce-flashinfer.html)
4. 看带缓存前缀的 prefill 如何给 Q 与 KV 分配不同的区间，尝试手算最后一个 tile 的 mask。[DefTruth · vLLM Prefix Prefill Kernel](https://zhuanlan.zhihu.com/p/695799736)
5. 把页表、稀疏模式与调度参数分开，理解 attention 后端需要在哪些信息已知之后才能选择 kernel。[FlashInfer 0.2 · Efficient and Customizable Kernels for LLM Inference Serving](https://flashinfer.ai/2024/12/16/flashinfer-v02-release.html)
6. 把输入换成分给不同专家的小矩阵。看 grouped GEMM 如何安排 tile，让相邻任务有机会重复使用已在缓存中的权重。[PyTorch · Accelerating MoE’s with a Triton Persistent Cache-Aware Grouped GEMM Kernel](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/)
7. 最后看一个会改变待验证 token 数的解码算法。即使模型权重和 GPU 相同，线性层看到的 M 也可能变化。[LMSYS · Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](https://www.lmsys.org/blog/2023-11-21-lookahead-decoding/)

**练习**　用 Python 标准库读取[H200 实测](../large-language-model/kernels/sglang-bf16-skinny/)。同一投影从 M=1 变成 M=2，或固定 M=1 换投影时，分别指出 Python 分支和 GPU kernel 的变化。文中附有在 Hopper 上重跑整个 sweep 的命令。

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

下面的例子只需 Python 3 标准库。前两个是算例，第三个读取仓库的 H200 计时数据。可以先写下预测，再从仓库根目录运行。

### 1. FP4 矩阵的输入要搬多少字节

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

缩放因子使两份 FP4 数据的字节数增加 12.5%。这一步只统计数值和块缩放因子，未计输出、布局填充或额外的全局缩放因子。沿 [Triton 和 Gluon 教程](../RESOURCES.md#triton-与-gluon-的调度实验)再看两次布局变化。先找出哪个维度被打包成连续加载，再追踪 scale 进入 TMEM 的位置。要估算真实 HBM 流量，还需要根据实际访存指令、重复加载和缓存命中情况核实。

### 2. 每步都选四个专家，搬运次数会一样吗

读 [Paged Experts 和 MegaMoE](../RESOURCES.md#moe-权重与通信)时，分别数每步访问了多少个不同专家，以及其中有多少个已经驻留。设一层有 8 个专家，GPU 有 4 个空槽，每步访问 4 个不同专家，权重只读，每个专家大小相同。这样每步结束时，槽位恰好装下这一步用过的专家，不需要假设淘汰策略。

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

第一次都要搬 4 份，四步累计分别为 4、10 和 16 份。若一次请求要用 6 个不同专家，4 个槽已无法同时容纳。回到原文的 *waves* 一节，看怎样拆分执行和合并输出。再看跨卡的 MegaMoE，查清 profiler 中搬运的是专家权重、路由后的激活，还是结果。不同对象经过的链路和数据量都可能不同。

### 3. 多大差异值得继续测

先看 [FlashInfer 的调优策略](../RESOURCES.md#推理性能分析)，再读仓库的 [SGLang 测量程序](../large-language-model/kernels/sglang-bf16-skinny/sweep.py)。同一种后端在 eager 和 CUDA Graph 中，事件包住的工作边界不同。这里只看 QKV 的两个形状，把两种运行方式分开比较。

每个 `batch_i_us` 是一组调用的平均时间。先比较中位数，再看两边五组均值的取值范围是否重叠。这样能找出只看一个差值容易忽略的情形。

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

差值按 `gemv − auto` 计算，正数表示这次测量里 `gemv` 耗时更长。M=1 换了 kernel 名称，eager 的两组范围却有重叠。M=2 名称相同，eager 的范围分开，图回放下又有重叠。

五组均值的取值范围只能描述这份[存档](../large-language-model/kernels/sglang-bf16-skinny/)，不足以判断统计显著性或解释原因。下一轮可以固定输入和流，交错运行两个后端，记录每轮时钟和 launch 参数，再用独立的时间线检查 eager 调用之间有没有空隙。两边各自的第一组均值并非同一次配对实验，不能把组号相同当成测量时刻相同。
