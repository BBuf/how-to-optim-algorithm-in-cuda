# cuda-kernels

第一次写规约的话，可以从 [v0](reduce/reduce_v0_baseline.cu) 开始。这个程序每个 block 只写一个部分和。想看怎么把它们加成一个数，再读 [compare.cu](reduce/compare.cu) 里的 `v0/full`。

[动手练习](learning-routes.md) · [CUDA 计时与访存资料](../RESOURCES.md#cuda-计时与访存)

| 子目录 | 内容 |
|--------|------|
| [reduce](reduce/) | v0 到 v8 共 9 个版本，另附 H200、GB300 上与 CUB 的对比 |
| [softmax](softmax/) | OneFlow 和 FasterTransformer 的 Softmax kernel 实现对比 |
| [elementwise](elementwise/) | OneFlow Element-wise 的模板实现 |
| [gemv](gemv/) | GEMV 矩阵向量乘优化，含 Half/Complex 版本 |
| [fast-atomic-add](fast-atomic-add/) | Half 类型 AtomicAdd 优化（pack + fastAtomicAdd） |
| [upsample-nearest2d](upsample-nearest2d/) | OneFlow UpsampleNearest2D 前后向优化 kernel |
| [indexing](indexing/) | PyTorch index_add 优化实现解析 |
| [linear-attention](linear-attention/) | Linear Attention CUDA kernel 实现 |
