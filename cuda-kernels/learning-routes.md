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
