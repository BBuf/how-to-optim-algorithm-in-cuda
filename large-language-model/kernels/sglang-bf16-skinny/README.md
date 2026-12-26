# H200 上 SGLang 的 BF16 skinny projection 实际走哪条路径？

[有人问](https://github.com/BBuf/how-to-optim-algorithm-in-cuda/issues/28)，明明设了 `--bf16-gemm-backend gemv`，怎么还是跑到了 `F.linear`？

我在 H200 上把 Qwen3-8B 的 QKV 和 gate/up 各测了 192 个形状。开了 `gemv`，384 个形状里也只有一个用到了 Hopper 的单行 kernel，合并 QKV、M=1。把输入多加一行，或者行数不变换成 gate/up，都回到了 `F.linear`。下面的 M 指一次矩阵乘的输入行数。数据来自 [2026-12-10 的 SGLang 源码](https://github.com/sgl-project/sglang/tree/7a7c0c7140b8a95396b61606bd28632dbac94c48)，TP=1。

## 从模型配置到两个形状

固定 TP=1，`x[M,K] @ w[N,K].T`。Qwen3-8B 的 hidden size 为 4096，32 个 query heads、8 个 KV heads，head dim 为 128。一次合并 QKV 的 N 为 `(32 + 2 × 8) × 128 = 6144`。MLP 的 gate 与 up 一起算，N 为 `2 × 12288 = 24576`。两组 K 都为 4096，BF16 权重分别为 48 MiB 和 192 MiB。[模型配置](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) · [SGLang QKV](https://github.com/sgl-project/sglang/blob/7a7c0c7140b8a95396b61606bd28632dbac94c48/python/sglang/srt/models/qwen3.py) · [Qwen3 复用的 Qwen2MLP](https://github.com/sgl-project/sglang/blob/7a7c0c7140b8a95396b61606bd28632dbac94c48/python/sglang/srt/models/qwen2.py)

| Eager 后端 | 投影 | M=1 | M=2…192（每个整数） |
| --- | --- | --- | --- |
| auto | QKV | F.linear | F.linear |
| auto | gate/up | F.linear | F.linear |
| gemv | QKV | hopper_bf16_gemv | F.linear |
| gemv | gate/up | F.linear | F.linear |

[sweep.py](sweep.py) 用 `ServerArgs` 设置后端，发布 scheduler runtime context，再调用 `initialize_bf16_gemm_config`。测的是 `UnquantizedLinearMethod.apply`，没有加载整套模型权重。每个 eager 形状分别观察一次实际 Python 调用并用 Torch Profiler 记录一次 GPU launch。QKV 的 M=1 在 `gemv` 下记录到 `sglang::hopper_bf16_gemv_kernel<6144u, 4096u, 1u, 2u, 8u, true>`，换成 `auto` 则记录到 `nvjet_sm90_tst_64x8_64x16_4x1_v_bz_TNT`。同样是 `F.linear`，QKV 在 M=192 时已经换成 `nvjet_sm90_tst_144x64_64x8_2x1_v_bz_TNN`。[auto 的 384 条记录](data/auto.csv) · [gemv 的 384 条记录](data/gemv.csv)

## 为什么和旧 issue 的结论不同？

- 最初的 Hopper BF16 GEMV 由 Qwen3.8-27B 的支持 PR 引入。CUDA C++ 模板把输入向量放进 shared memory，每个 warp 计算连续的输出行，用带 evict-first 策略的加载读取权重，warp 内规约后直接写结果。[引入 kernel 的 #34859](https://github.com/sgl-project/sglang/pull/34859) · [实测版本的 CUDA 实现](https://github.com/sgl-project/sglang/blob/7a7c0c7140b8a95396b61606bd28632dbac94c48/python/sglang/kernels/jit/csrc/gemm/hopper_bf16_gemv.cuh)
- 提问引用的版本 `a55ab7d5` 中，`apply` 进入 dispatcher 的确只检查 `is_cutedsl()`。2026-10-19 合入的 #44518 把这个判断改成了 `is_cutedsl() or is_gemv()`。另一个改同一处的 #42124 已于 12 月 14 日关闭，没有合并。[旧入口](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/srt/layers/quantization/unquant.py#L592) · [已合入的 #44518](https://github.com/sgl-project/sglang/pull/44518/files) · [提议 #42124](https://github.com/sgl-project/sglang/pull/42124)
- 在实测版本中，Hopper 上显式选择 `gemv` 才会安装这两个 Hopper 特化。单行 kernel 有 M、N、K、对齐和连续性限制。QKV 符合其中的 `n < 12288`；gate/up 的 N=24576 落在排除区间 `[12288,32768)`。另有 tiny GEMV，范围是 M=1…4、N≤64，且 K 需满足额外条件。这个分支覆盖的矩阵比这两个投影窄得多。[SGLang dispatch](https://github.com/sgl-project/sglang/blob/7a7c0c7140b8a95396b61606bd28632dbac94c48/python/sglang/srt/layers/quantization/unquant.py#L723) · [单行选择条件](https://github.com/sgl-project/sglang/blob/7a7c0c7140b8a95396b61606bd28632dbac94c48/python/sglang/kernels/ops/gemm/hopper_bf16_gemv.py#L57) · [tiny GEMV 选择条件](https://github.com/sgl-project/sglang/blob/7a7c0c7140b8a95396b61606bd28632dbac94c48/python/sglang/kernels/ops/gemm/hopper_bf16_tiny_gemv.py#L28)

## TP 改成 2，gate/up 能用上这个 kernel 吗？

我又对了一遍 [SGLang 的 BF16 入口](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/srt/layers/quantization/unquant.py#L1227-L1242)。在 `eb5e1dfe` 这版里，设为 `gemv` 能进入 dispatcher。接下来要看传给它的 `weight.shape[0]`，也就是**这一张卡**上的 N。

Qwen3 [沿用 Qwen2MLP](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/srt/models/qwen3.py#L58)，[gate 和 up 各输出 12,288 列](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/srt/models/qwen2.py#L93-L100)。[列并行层](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/srt/layers/linear.py#L487-L496)把两份输出分别切开，再把本卡的两份拼起来。固定 M=1、K=4096，按 [Hopper 的形状判断](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/kernels/ops/gemm/hopper_bf16_gemv.py#L70-L85) 算一下。

| MLP 的 TP | 每张卡的 gate/up 宽度 N | 通过单行 GEMV 形状检查？ |
| ---: | ---: | --- |
| 1 | 12,288 + 12,288 = 24,576 | 否 |
| 2 | 6,144 + 6,144 = 12,288 | 否，判断用的是 `n < 12288` |
| 4 | 3,072 + 3,072 = 6,144 | 是，与上面 TP=1 时的 QKV 同形状 |

TP=2 恰好卡在等号上。TP=4 这行很适合拿来做下一次实验。还得检查[前面的分支、bias、连续性和 16 字节对齐](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/srt/layers/quantization/unquant.py#L776-L816)，再用 profiler 看发射了哪个 kernel。这里的 TP=2 和 TP=4 都是按源码推算的，CSV 只测了 TP=1。

## 选中专用 kernel 后快了多少？

单位为每次投影的微秒数，取 5 组均值的中位数。Eager 逐次从 Python 提交调用，如果两次调用之间 GPU 在等下一次提交，这段空隙也会计入时间。另取七个 M，将相同投影连续捕获 20 次，一次 CUDA Graph replay 测整组后除以 20。捕获时观察 Python 路径，回放时单独用 profiler 记录 GPU kernel。两种计时都在复用相同的输入和权重，未主动清空缓存或锁定时钟。

| 投影 | M | Eager auto | Eager gemv | Graph auto | Graph gemv |
| --- | ---: | ---: | ---: | ---: | ---: |
| QKV | 1 | 15.61 | 15.98 | 14.12 | 16.54 |
| QKV | 2 | 16.24 | 18.69 | 14.76 | 14.87 |
| QKV | 32 | 16.53 | 18.48 | 15.32 | 15.46 |
| QKV | 192 | 21.06 | 21.15 | 19.67 | 19.89 |
| gate/up | 1 | 51.26 | 51.44 | 49.82 | 49.73 |
| gate/up | 192 | 66.18 | 65.17 | 61.01 | 60.42 |

M=1 的 QKV 确实用上了专用 kernel，图回放却比默认库 kernel 慢了 2.42 µs。再看 M=2，两个后端发射的是同名 kernel，eager 差了 2.45 µs，图回放只差 0.11 µs。可以用[这个小脚本](../../../cuda-kernels/learning-routes.md#3-多大差异值得继续测)把五组均值摊开看。这里只测了一层投影，换成整模型还要看各层的形状和调度出来的实际批次。[auto graph 记录](data/auto-graph.csv) · [gemv graph 记录](data/gemv-graph.csv)

![H200 上 QKV 和 gate/up 在 auto 与 gemv 设置下的延迟，中位数单位为微秒](latency.png)

上排画出 eager 的全部 192 个 M，下排只标出实测的 7 个 CUDA Graph 形状，横轴为对数刻度。图例表示后端设置，实际命中的 GPU kernel 名保存在对应的 CSV。安装 Matplotlib 后，在本目录运行 `python plot.py` 即可从原始数据重画。

## 从耗时曲线追到 kernel 切换

在本目录运行下面两条命令。第一条检查 796 条记录。第二条把相邻 M 的 GPU 符号变化列出来，只用 Python 标准库。

```sh
python3 audit.py
python3 audit.py --transitions
```

固定 M 换后端。Eager 的 384 对记录中，383 对的 GPU 符号相同。Graph 的 14 对中有 13 对相同。两种模式唯一的例外都是 QKV 的 M=1。启用 `gemv` 后，即使 Python 多经过一层 dispatcher，也可能仍然落入相同的 `F.linear` kernel。仅凭两条线有高低差，无法说明专用 kernel 被选中。

固定后端，让 M 每次加 1。QKV 走 `auto` 时，从 M=1 到 192 共出现 21 次相邻 GPU 符号变化。走 `gemv` 时有 22 次，多出 M=1 到 2 的切换。gate/up 在两种设置下各有 19 次变化。取 QKV 的一个例子，耗时单位为 µs。

| M | auto | gemv | 两个后端共同记录的 GPU 符号 |
| ---: | ---: | ---: | --- |
| 167 | 20.50 | 20.67 | `nvjet_sm90_tst_64x168_64x7_4x1_v_bz_TNT` |
| 168 | 28.04 | 28.23 | `nvjet_sm90_tst_144x64_64x8_2x1_v_bz_TNN` |

这四个点的 Python 调用都止于 `F.linear`。它们展示了同一接口下 GPU 符号也会变化，无法单独确定性能变化的原因。Graph 只测了 7 个离散的 M，不能据此推断相邻切换位置。

[复算脚本](audit.py) 核对四份元数据、形状覆盖、每行五组均值和中位数、每次 profiler 记录的符号数及两条路径的一致性。它还能复算误差列最大值。原始输出张量没有随 CSV 保存，逐元素正确性仍要用下面的 GPU 实验重测。

## 正确性和复现

在合成随机 BF16 激活、权重上测量，固定种子 42，无 bias，权重连续且不求梯度。所有结果逐元素对照相同 BF16 输入转为 FP32 后的矩阵乘，FP32 采用 `highest` 精度，输出需为 BF16，容差为 `rtol=0.01, atol=0.005`。768 个 eager 记录和 28 个 graph 记录均通过，最大绝对误差为 0.015607，最大的相对 L2 误差为 0.001716。每条记录保留这两种误差、kernel 名、五组原始均值和中位数。[实测脚本](sweep.py)

实测机器为 NVIDIA H200（SM90，143771 MiB），驱动 595.71.05，Python 3.12.16，PyTorch 2.14.1+cu130，NVCC 13.0.88，apache-tvm-ffi 0.1.11。用 `lmsysorg/sglang:dev-cu13` 提供依赖，容器中已装的发行包标记为 `0.0.0.dev1+g3079fec21`，测量时通过 `PYTHONPATH` 导入上述固定提交的源码。`unquant.py` 的 SHA-256 为 `69ceecffc0584079a8f00edccb0726e71f56c5ede11ab4939c1032e4cb1a0884`，已与对应 GitHub 文件核对。容器 tag 会随时间更新。[运行环境与配置哈希](data/gemv.json)

在本目录、同等依赖的 Hopper 环境中运行，只下载 SGLang 源码与模型配置。分别用新进程初始化每种 backend。

```sh
workdir=$(mktemp -d)
mkdir -p "$workdir/src" "$workdir/model"
curl -fLsS https://codeload.github.com/sgl-project/sglang/tar.gz/7a7c0c7140b8a95396b61606bd28632dbac94c48 |
  tar -xz --strip-components=1 -C "$workdir/src"
curl -fLsS https://huggingface.co/Qwen/Qwen3-8B/resolve/b968826d9c46dd6066d109eabc6255188de91218/config.json \
  -o "$workdir/model/config.json"
export PYTHONPATH="$workdir/src/python${PYTHONPATH:+:$PYTHONPATH}"
for backend in auto gemv; do
  python sweep.py --backend "$backend" --model-config-dir "$workdir/model" --out "$workdir/results"
  python sweep.py --backend "$backend" --model-config-dir "$workdir/model" --out "$workdir/results" --graph
done
```
