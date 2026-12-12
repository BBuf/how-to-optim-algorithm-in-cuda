# CUDA kernel and inference notes

- **[Run a reduction kernel](cuda-kernels/reduce/reduce_v8_shfl_down_sync_pack.cu).** Build the packed-load version and check its result against a CPU sum, including the scalar tail.
- **[Trace a precision issue in RMSNorm](large-language-model/kernels/RMSNorm%E7%9A%84%E7%B2%BE%E5%BA%A6%E9%99%B7%E9%98%B1%EF%BC%9A%E8%AE%B0%E4%B8%80%E6%AC%A1LLM%E6%8E%A8%E7%90%86%E7%B2%BE%E5%BA%A6%E8%B0%83%E6%9F%A5.md).** Follow an LLM inference discrepancy from the output back to the computation. More cases live in the [inference notebook](large-language-model/README.md).
- **[Find a paper or engineering blog](RESOURCES.md).** Browse the annotated reading list on CuTe, Triton, PTX, PyTorch, distributed training and inference.

[Three reading routes with exercises](cuda-kernels/learning-routes.md) connect memory profiling, CuTe layouts and inference dispatch to runnable examples. [Three CPU exercises](cuda-kernels/learning-routes.md#三个可复算的问题) cover FP4 scale storage, expert reuse and timing variability on H200. The [H200 skinny BF16 projection study](large-language-model/kernels/sglang-bf16-skinny/) includes per-shape kernel names and timings for SGLang.

## Follow a reduction from v0 to v8

![Nine A100 kernel timings, from the baseline at 990.66 microseconds to v8 at 99.71 microseconds.](cuda-kernels/reduce/a100-kernel-times.png)

The original experiment profiled nine kernel variants on an A100 PCIe 40 GB with CUDA 11.8. Read the [step-by-step analysis and full table](cuda-kernels/reduce/README.md) to see which changes shortened kernel time and how bandwidth utilization moved.

On a CUDA machine, run the current v8 example from the repository root. An input of 513 tests the scalar tail in both launches.

```sh
nvcc -O3 -arch=native cuda-kernels/reduce/reduce_v8_shfl_down_sync_pack.cu -o v8
./v8 513
```

A separate [GB300 byte-accounting example](cuda-kernels/reduce/README.md#gb300-logical-traffic) follows the two launches in Nsight Systems and counts every partial sum read and written.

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

- CUDA and GPU optimization: this repository.
- Deep learning compiler notes: https://github.com/BBuf/tvm_mlir_learn
- Deep learning framework notes: https://github.com/BBuf/how-to-learn-deep-learning-framework

## Status

Actively curated around CUDA kernels, LLM inference optimization, and AI infrastructure. Older Chinese-language notes are being consolidated or replaced with English entry points.

## Star History

[![Star History Chart](https://star-history.dera.page/svg?repos=BBuf/how-to-optim-algorithm-in-cuda&type=Date)](https://star-history.dera.page/#BBuf/how-to-optim-algorithm-in-cuda&Date)
