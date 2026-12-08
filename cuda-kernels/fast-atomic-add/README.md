## FastAtomicAdd


构建会记录 `NVCC`、`CPPFLAGS`、`NVCCFLAGS` 和 `ARCH`。在同一目录切换显式架构或编译选项时再次执行 `make` 即可；配置和源文件未变时 `make -q` 返回 0。若 `ARCH=native` 而可见 GPU 发生了变化，使用 `make -B` 重新探测，或显式指定架构。

三份程序分别测试 [half 标量原子加](atomic_add_half.cu)、[half2 两分量原子加](atomic_add_half_pack2.cu) 和 [向相邻 half 加零的快速路径](fast_atomic_add_half.cu)。在本目录执行 `make -j3`，或在没有可见 GPU 的构建机上用 `make ARCH=sm_80` 选择目标。这里的标量 `atomicAdd(__half*)` 需要计算能力 7.0 或更高；`__half2` 版本从 6.x 起可用，原子性按分量保证。可以用 `cuobjdump --list-elf bin/atomic_add_half` 核对生成的目标。[CUDA 编程指南](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#atomicadd)

**怎么看程序打印的结果。** 这里让大量线程争抢同一个 FP16 累加器，输入都接近 0.1。结果增长后，FP16 相邻数的间距会超过单次增量，进一步更新可能舍入回原值。pack 示例会把线程局部和同时加到两个分量里；fast 示例给相邻分量加零。它们适合观察高冲突下的原子指令与时间。要核验内积精度，应单独计算 FP32 参考，并记录原子写入次数、累加类型和输入规模。下表来自原文的 A100 PCIe 40G。

下面展示3个脚本通过ncu profile之后的性能表现：

|原子加方式|性能(ms)|
|--|--|
|纯half类型|422.36ms|
|pack half2类型|137.02ms|
|fastAtomicAdd|137.01ms|

可以看到使用pack half的方式和直接使用half的fastAtomicAdd方式得到的性能结果一致，均比原始的half的原子加快3-4倍。

