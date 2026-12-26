# CUDA kernel and inference notes

I keep the code for my CUDA experiments here, along with the notes I wrote while trying to explain the timings. Most of the notes are in Chinese. The [reading list](RESOURCES.md) includes the original papers and engineering posts.

## Two experiments you can check without a GPU

These two commands use only the Python standard library. Run them from the repository root.

```sh
python3 cuda-kernels/reduce/summarize.py cuda-kernels/reduce/gb300.csv --capacity 1216
python3 large-language-model/kernels/sglang-bf16-skinny/audit.py
```

- **Why does one more float cost almost 2 µs?** Compare 65,536 and 65,537 in the GB300 table. The first pass of v0 takes nearly the same time. The full sum needs [one more kernel launch](cuda-kernels/reduce/README.md#v0-launch-count).
- **Did SGLang use GEMV?** [On this H200](large-language-model/kernels/sglang-bf16-skinny/), changing the backend changed the GPU kernel name for just one of 384 eager shape pairs. The audit prints the projection and row count.

The [exercises](cuda-kernels/learning-routes.md#三个可复算的问题) cover FP4 storage, expert weight transfers and the spread in those H200 timings.

One of the trickier bugs we ran into showed up only 3–5 times in 1,000 requests with the same prompt. [How we traced it to RMSNorm](large-language-model/kernels/RMSNorm%E7%9A%84%E7%B2%BE%E5%BA%A6%E9%99%B7%E9%98%B1%EF%BC%9A%E8%AE%B0%E4%B8%80%E6%AC%A1LLM%E6%8E%A8%E7%90%86%E7%B2%BE%E5%BA%A6%E8%B0%83%E6%9F%A5.md).

## Follow a reduction from v0 to v8

![Nine A100 kernel timings, from the baseline at 990.66 microseconds to v8 at 99.71 microseconds.](cuda-kernels/reduce/a100-kernel-times.png)

I measured [these nine versions](cuda-kernels/reduce/README.md) on an A100 PCIe 40 GB with CUDA 11.8. I've since changed [the v8 example](cuda-kernels/reduce/reduce_v8_shfl_down_sync_pack.cu) to handle inputs that don't fill a whole `float4`. Try these two sizes on a CUDA machine.

```sh
nvcc -O3 -arch=native cuda-kernels/reduce/reduce_v8_shfl_down_sync_pack.cu -o /tmp/reduce-v8
/tmp/reduce-v8 512
/tmp/reduce-v8 513
```

Look for sums of `-20` and `-21`. With 513 inputs, the first pass reads 128 vectors and one scalar. The second pass has only three partial sums to read, so it takes the scalar path for all three. The [Nsight Systems example](cuda-kernels/reduce/README.md#gb300-logical-traffic) shows how to count bytes across both launches.

## Repository Map

- [`cuda-kernels/`](cuda-kernels/) — handwritten CUDA kernels for reduce, softmax, elementwise, GEMV, indexing, atomic add, upsampling, and linear attention.
- [`cuda-mode/`](cuda-mode/) — notes and code from the CUDA-MODE lecture series.
- [`cutlass/`](cutlass/) — CUTLASS and CuTe DSL notes, including GEMM, TMA, WGMMA, swizzling, and instruction-level material.
- [`triton/`](triton/) — Triton kernels, PyTorch interop examples, and meetup notes.
- [`large-language-model/`](large-language-model/) — LLM serving, training, and systems optimization notes.
- [`pytorch/`](pytorch/) — PyTorch internals and CUDA-related notes.
- [`papers/`](papers/) — GPU architecture and ML systems paper notes.
- [`ptx-isa/`](ptx-isa/) — PTX ISA study notes.
- [`tools/`](tools/) — small helper scripts.
- [`ml-engineering/`](ml-engineering/) — system debugging, benchmarks and distributed training.
- [`deprecated/`](deprecated/) — older material kept for reference.

## Related Repositories

- Deep learning compiler notes: https://github.com/BBuf/tvm_mlir_learn
- Deep learning framework notes: https://github.com/BBuf/how-to-learn-deep-learning-framework

## Star History

[![Star History Chart](https://star-history.dera.page/svg?repos=BBuf/how-to-optim-algorithm-in-cuda&type=Date)](https://star-history.dera.page/#BBuf/how-to-optim-algorithm-in-cuda&Date)
