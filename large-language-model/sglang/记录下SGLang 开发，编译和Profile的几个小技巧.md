> 我的课程笔记，欢迎关注：https://github.com/BBuf/how-to-optim-algorithm-in-cuda 。

# 0x0. 前言

在SGLang参与了快要一年开源，学到了一些开发和Profile的技巧。这里记录一下SGLang 编译，开发和Profile的几个技巧，可以避免踩坑并且在开发过程中省时省力。

# 0x1. perfetto 可视化 PyTorch Profiler 结果出现 kernel 丢失情况

这是以前看Profile比较头疼的问题，下面分享下前因后果以及来自SGLang Tom神的解决方法。

原图用的是 GPT-OSS-120B 的 TP8 profile。按 2026-12-04 发布的 SGLang v1.0.0 复现时，在服务端和发请求的终端中都预先导出同一枚 `SGLANG_ADMIN_API_KEY`。benchmark 会用它调用 `/start_profile` 和 `/stop_profile`。下面沿用原来的请求形状，让服务选择该机器支持的 attention 后端；对比旧图时同时记录实际后端。[v1.0 profiler 指南](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/docs/docs/developer_guide/benchmark_and_profiling.mdx)

```bash
# 终端一，启动服务
: "${SGLANG_ADMIN_API_KEY:?请先导出服务的管理员密钥}"
python -m sglang.launch_server --model-path openai/gpt-oss-120b \
  --tp-size 8 --host 127.0.0.1 --port 30000
```

```bash
# 终端二，服务就绪后发同一组 benchmark 请求
: "${SGLANG_ADMIN_API_KEY:?请先导出同一枚管理员密钥}"
trace_dir="$(mktemp -d)"
python -m sglang.benchmark.serving --model openai/gpt-oss-120b \
  --dataset-name random --backend sglang-oai --random-range-ratio 1 \
  --random-input-len 1200 --random-output-len 20 --max-concurrency 1 \
  --num-prompts 5 --profile --profile-output-dir "$trace_dir" \
  --host 127.0.0.1 --port 30000
```

客户端会在 `$trace_dir` 下追加时间戳子目录，可用 `find "$trace_dir" -type f` 找到各 rank 写出的 trace。这里两个终端共享文件系统；跨容器时需要将输出目录挂到服务端也能写入的路径。下面是原实验在默认目录中的截图。[benchmark 客户端](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/benchmark/serving.py)

![](https://github.com/BBuf/how-to-optim-algorithm-in-cuda/releases/download/mdnice-assets-2026-08-05-3/ad531656-b4b5-4d38-a37c-5538b197741d.png)

接着我们只需要把这个文件下载之后拖到perfetto(https://ui.perfetto.dev)里打开，然后我们就可以对着这个Profiler的cuda kernel执行序做优化了，无论是Kernel Fuse还是Kernel本身的加速都可以非常准确的反应在perfetto对Torch Profiler渲染出的kernel时间执行图上。

然后这里的有几个问题，如果不知道的话可能会陷入一些怀疑。

## 0x1.1 kernel之间出现空洞

我们挑一个gpt-oss-120b decode layer的kernel执行时间图来看： 

![](https://github.com/BBuf/how-to-optim-algorithm-in-cuda/releases/download/mdnice-assets-2026-08-05-3/f2210734-b6f5-40bf-8a00-d4f8d806770e.png)

我们发现开头和中间都有一些空洞，由于我们已经开启了cuda graph，这些明显的空洞按道理来说应该是cuda kernel才对，为什么这里是空洞呢？如果你没有对比过Nsight System结果并且对这段代码执行的kernel不熟悉的话，那么你很容易忽略这点，可能还以为是个奇怪的bug。

但是事实上，这些空洞其实对应的也是正常的cuda kernel，只是因为这些kernel因为PDL的原因和这个kernel的前一个kernel有部分重叠，导致perfetto的渲染出了bug，无法正常在一条Stream上的时间线上去显示所有的kernel，导致出现了空洞。

这个问题被SGLang 核心开发者 Tom(https://github.com/fzyzcjy) 发现并解决，解决的方案也很简单优雅，具体见：

https://github.com/fzyzcjy/torch_utils/blob/master/src/convert_to_perfetto_compatible/convert_to_perfetto_compatible.py

简单来说就是解析kernel的执行时间，把有重叠的kernel临时放到另外一个Stream上显示。只需要把我们上面得到的Profiler文件过一次这个脚本，我们就可以把空洞部分对应的kernel完整显示出来了。效果如下：

![](https://github.com/BBuf/how-to-optim-algorithm-in-cuda/releases/download/mdnice-assets-2026-08-05-1/53ac9cca-a507-44f9-81af-c1f362c59fba.png)

这个问题困扰了我很长的时间，2024年就发现过这个问题，有时候用Perfetto老版本的chrome插件偶尔又可以显示出所有kernel，弄清楚之后只能说Tom神yyds。大家可以到Tom神仓库获得这个脚本：https://github.com/fzyzcjy/torch_utils/blob/master/src/convert_to_perfetto_compatible/convert_to_perfetto_compatible.py

## 0x1.2 合并各个Rank的Profiler结果

如上面的截图所示，以TP8运行gpt-oss-120b，我们就可以看到8个Rank的Profiler结果。一般我们可以选择rank0的结果来看单个gpu上kernel执行的耗时和kernel laucnh等细节信息。但是如果我们要查看不同rank之间的交互操作例如多个rank之间做AllReduce，那么我们就可以选择合并各个Rank的Profiler结果清楚看到AllReduce的开始和结束等细节。

我们依然可以使用Tom提供的多Rank Profiler结果合并脚本(https://github.com/fzyzcjy/torch_utils/blob/master/src/torch_profile_trace_merger/sglang_profiler_trace_merger.py)过一下上面的Profiler文件，就可以得到合并后的Profiler结果。



# 0x2. PR 切换分支

https://github.com/yyihuang 前两天教我的。

![](https://github.com/BBuf/how-to-optim-algorithm-in-cuda/releases/download/mdnice-assets-2026-08-05-2/5bab643a-5a5f-45dd-a2c5-cdc2dba5d2c0.png)

如果我们要测试这个sglang的branch，但是这个branch是一个开发者的clone分支，我们如何快速切换到这个分支的代码。

可以点击右上角的code：

![](https://github.com/BBuf/how-to-optim-algorithm-in-cuda/releases/download/mdnice-assets-2026-08-05-1/11a037d4-1f1f-4ba9-8cb2-fdde32f3a91a.png)

需要装一下gh并和github账号关联，然后就可以用下面的命令切换到这个branch了。

```shell
gh pr checkout 9065
```

有了这种方式之后如果你要合并几个有关联的fork仓库的PR做测试也变得很容易了。

我已经傻乎乎的set upstream或者手动cherry-pick pr很多年了。。。真的吐血

# 0x3. 二分 SGLang 回归时，怎样固定依赖和 JIT 缓存

原来二分旧版 SGLang 时，我会从源码重编 FlashInfer 和 sgl-kernel。现在先读待测 revision 自己的依赖表。例如 2026-12-04 发布的 SGLang v1.0.0 在 `python/pyproject.toml` 钉了 `torch==2.14.1` 和 `flashinfer_python[cu13]==0.7.4`；FlashInfer 同日发布的独立版本为 `v0.7.6.post1`。如果两边一起换，测到的回归可能来自任一边。[SGLang v1.0 发布说明](https://www.lmsys.org/blog/2026-12-04-sglang-v1) · [该 tag 的依赖表](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/pyproject.toml) · [FlashInfer 发布记录](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.6.post1)

在与目标 CUDA 匹配的容器或虚拟环境里，切到待测的 SGLang checkout，记录其 SHA。在含有 `python/pyproject.toml` 的版本，从仓库根目录用 `python -m pip install -e ./python` 指定安装目录，然后跑 `python -m pip check`。如果问题指向 FlashInfer，再单独固定它的源码 SHA、初始化该 checkout 的子模块，并在 **FlashInfer 仓库根目录** 构建。早期 SGLang 的 `sgl-kernel` 子目录和今天的源码布局有差异，构建命令以待测 commit 为准。[FlashInfer 源码构建步骤](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/docs/installation.rst#install-from-source)

在 Linux 上比较两次 JIT 冷启动，可以为每次实验单独分配 workspace。下面的命令在已安装依赖的同一 shell 中运行，打印当前解释器看到的包版本和实际缓存目录；随后从这个 shell 启动相同的复现命令。保留该目录后再跑是热缓存实验，另一次冷启动则重新执行第一行。

```bash
FLASHINFER_WORKSPACE_BASE="$(mktemp -d)" && export FLASHINFER_WORKSPACE_BASE
python - <<'PYTHON'
from importlib.metadata import version
from pathlib import Path
import os
from flashinfer.jit import env

for package in ("sglang", "torch", "flashinfer-python"):
    print(package, version(package))
expected = Path(os.environ["FLASHINFER_WORKSPACE_BASE"]) / ".cache" / "flashinfer"
assert env.FLASHINFER_CACHE_DIR.resolve() == expected.resolve()
print("FlashInfer cache:", env.FLASHINFER_CACHE_DIR)
PYTHON
```

上面核对的是 FlashInfer 在 Linux 的 workspace。若装有预编译的 cubin 或架构专用的 jit-cache wheel，算子仍可能直接使用预编译内核。比较编译耗时要同时记录这些包、GPU 架构、运行参数和日志里的内核来源；比较稳态吞吐则先在各自环境完成相同的 warm-up。这样可以保留用户原有的 `~/.cache/flashinfer`，也能把一次实验所用的缓存和依赖对上。[v0.7.4 缓存路径](https://github.com/flashinfer-ai/flashinfer/blob/77039051b0be921788dc2784ec41423b558878ec/flashinfer/jit/env.py#L65-L72) · [FlashInfer 安装选项](https://docs.flashinfer.ai/installation.html)

# 0x4. 结束

我好像前几天还想到了一些来着，但是现在忘了。暂时就记得这些了，以后想起来啥活着有新的再补一下。











