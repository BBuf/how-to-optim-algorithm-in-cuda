# cuda-mode

可对照阅读[对照课程练习的计时、规约与访存实验](../RESOURCES.md#cuda-计时与访存)。

CUDA-MODE 课程学习笔记与代码，以及相关技术博客翻译。

## 找课程录像、代码与中文笔记

课程现在使用 [GPU MODE 录像频道](https://www.youtube.com/@GPUMODE)；旧的 `@CUDAMODE` 入口可改用[主办方的课程索引](https://github.com/gpu-mode/lectures)。上游按讲次给出主讲人、课件和示例。找某节课时，先在索引搜索讲次或英文标题，再在频道中用标题查录像；索引里有的讲次只有课件。

| 想解决的问题 | 建议顺序与练习 |
|---|---|
| 怎么区分 PyTorch 调用和 GPU 上的一次 kernel launch？ | 从 [Lecture 1 的原始练习](https://github.com/gpu-mode/lectures/tree/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_001) 开始，对照[第一课中文实战](practice/CUDA-MODE%20第一课课后实战（上）.md)，记录输入、编译选项和一次预热后的 trace。 |
| 有很多 global load，如何定位访存瓶颈？ | 看[第 8 讲中文笔记](lectures/Lecture%208%20CUDA%20Performance%20Checklist.md)，在[原课代码](https://github.com/gpu-mode/lectures/tree/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_008)中寻找 coalescing 实验，对同一形状比较线程映射与访问地址。 |
| 已经会写 CUDA，想理解 tile 布局和 DSL？ | [第 86 讲](https://github.com/gpu-mode/lectures/tree/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_086)从 CuTeDSL 入手，[第 103 讲](https://github.com/gpu-mode/lectures/tree/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_103)讲布局代数，[第 104 讲](https://github.com/gpu-mode/lectures/tree/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_104)讲 Triton Gluon。可以选一个二维 tile，手算几个坐标的 offset，再对照两套表达方式。 |

## 目录结构

```
cuda-mode/
├── code/              # 【代码】课程相关 CUDA 实验代码
│   ├── YHs_Sample/    #   CUDA 采样示例代码
│   └── cudabmk/       #   GPU 微基准测试工具（cudabmk）
├── slides/            # 【幻灯片】课程 PPT / PDF 讲义
├── lectures/          # 【笔记】CUDA-MODE 各讲课程笔记（Lecture 1~77+）
├── blog-translations/ # 【笔记】CUDA 相关博客翻译
├── cute-dsl/          # 【笔记】CuTe DSL 学习笔记
├── lei-mao-blogs/     # 【笔记】Lei Mao CUDA 系列博客转载（28 篇）
├── practice/          # 【笔记】课程课后实战练习
└── tech-notes/        # 【笔记】GPU 技术专题笔记
```

## 内容说明

| 子目录 | 说明 |
|--------|------|
| [code/](code/) | YHs CUDA 示例 + cudabmk GPU 微基准测试工具 |
| [slides/](slides/) | 课程原版 PPT/PDF（Lecture 2/7/8/10/16/17/20/29 等）|
| [lectures/](lectures/) | Lecture 1-77+ 各课笔记，覆盖 Profiling、GEMM、Flash Attention、Triton、NCCL 等 |
| [blog-translations/](blog-translations/) | GPU Assembly、PTX、TMA、CuTe Layout、Prefix Sum、RMSNorm 等博客翻译 |
| [cute-dsl/](cute-dsl/) | CUTLASS 4.x CuTe DSL 文档翻译与学习笔记 |
| [lei-mao-blogs/](lei-mao-blogs/) | Lei Mao 的 CUDA 系列博客：内存、shared memory、tensor core、ldmatrix 等 |
| [practice/](practice/) | 第一课课后实战（上）（下）|
| [tech-notes/](tech-notes/) | GPU 内存演进、异步计算、nsight、Green Context 等技术专题 |
