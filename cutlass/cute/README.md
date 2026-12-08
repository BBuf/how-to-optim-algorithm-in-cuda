# cute

CuTe Layout 代数与 CuTe 编程模型学习笔记。

## 笔记列表

- [reed 的 CuTe 笔记](cute笔记-reed.md) — CuTe Layout、Tensor、MMA 抽象，GEMM 流水线等核心概念整理
- [HPC-Ops gemm_bf16xfp32 kernel逐行解析：从CuTe基础到Hopper warp specialization.md](HPC-Ops%20gemm_bf16xfp32%20kernel逐行解析：从CuTe基础到Hopper%20warp%20specialization.md) — 以 hpc-ops 的 bf16x2 拆分 GEMM 为样本，逐段讲解 Hopper 上 TMA/GMMA/mbarrier 流水线、warp specialization、persistent kernel 和单 kernel split-k

## 参考资源

- [reed 的 CUDA 高性能编程 cutlass 相关专栏](https://zhuanlan.zhihu.com/c_1696937812497235968)
- [CUTLASS CuTe GEMM细节分析（一）——ldmatrix的选择](https://zhuanlan.zhihu.com/p/702818267)

## 对应代码

相关实验代码位于 [../code/cute-examples/](../code/cute-examples/)：

| 文件 | 对应文章 |
|------|---------|
| `vector_add.cu` | reed 的 [cute Tensor](https://zhuanlan.zhihu.com/c_1696937812497235968) 复原实验代码 |
| `gemm-simple.cu` | [cute 之 简单GEMM实现](https://zhuanlan.zhihu.com/p/667521327) 实验代码 |
| `s2r_copy.cu` | [CUTLASS CuTe GEMM细节分析（一）](https://zhuanlan.zhihu.com/p/702818267) 实验代码 |

## 用 6 个元素看清 size 和 cosize

同一个形状 `(3,2)`，把行和列的 stride 分别设为 `(1,4)`，可得到两列偏移 `0,1,2` 和 `4,5,6`。偏移 3 是列间 padding。逻辑元素数是 6，要覆盖从 0 到最后一个元素的存储跨度则是 7。给这样的 layout 分配静态数组时，少掉的第 7 个槽位会影响坐标 `(2,1)`。

[layout_padding.cu](../code/cute-examples/layout_padding.cu)直接调用 CuTe 的 `size`、`cosize` 和坐标映射，既有编译期断言，也逐个打印坐标。设 `CUTLASS_DIR` 指向 CUTLASS 源码根目录，在本目录运行以下命令。例子只调用 host 代码。

```bash
nvcc -std=c++17 -I"$CUTLASS_DIR/include" ../code/cute-examples/layout_padding.cu -o layout_padding
./layout_padding
```

对这个非负 stride 的矩形映射，也可手算最大偏移为 `(3-1)*1 + (2-1)*4 = 6`。维度变得嵌套时再回到 CuTe 对 layout 的定义，避免把 shape 的乘积当成底层空间大小。[CuTe layout 源码](https://github.com/NVIDIA/cutlass/blob/53cf432ba9159479f80a175964ba06265c1e41a7/include/cute/layout.hpp)
