# large-language-model

想知道同一个 `F.linear` 怎么会跑出不同的 kernel，可以从 [H200 上 Qwen3 的两个投影](kernels/sglang-bf16-skinny/)看起。文中用到的计时和 GPU 符号都在 [CSV 里](kernels/sglang-bf16-skinny/data/)。

- [源码与工程笔记](#源码与工程笔记) · [课程与会议回放](#课程与会议回放) · [译文与译述](#译文与译述) · [转载与署名文章](#转载与署名文章)
- 相关外部原文见[总资源表的 Attention 与 MoE](../RESOURCES.md#attention-与-moe)和[多卡通信](../RESOURCES.md#多卡通信)。

## 目录结构

```
large-language-model/
├── codex/           # OpenAI Cookbook 译文
├── sglang/          # SGLang 推理框架相关（优化技巧、MLA、PD分离、Diffusion 等）
├── vllm/            # vLLM 相关（PagedAttention、CUDA Graph、P2P 等）
├── moe/             # MoE 模型推理优化（DeepEP、EP并行、moe kernel等）
├── diffusion/       # Diffusion 模型推理（Cache-DiT、LightX2V 等）
├── flash-attention/ # Flash Attention 相关（dispatch逻辑、FlashInfer 等）
├── trt-llm/         # TensorRT-LLM（量化、应用与部署）
├── kernels/         # 具体 kernel 优化分析与 debug 经验
├── infra/           # 通用 Infra 经验（ZeRO、开源框架参与记录等）
└── rl/              # 强化学习（veRL、GRPO 等）
```

## 源码与工程笔记

<details>
<summary>Attention 与算子</summary>

- [H200 上 SGLang BF16 skinny projection 在 M=1…192 的实测](kernels/sglang-bf16-skinny/)
- [了解下 FlashInfer SKILLS 写法](flash-attention/了解下%20FlashInfer%20SKILLS%20写法.md)
- [梳理下Flash Attention的dispatch逻辑](flash-attention/梳理下Flash%20Attention的dispatch逻辑.md)
- [Fused AllGather_MatMul Triton工程实现](kernels/Fused%20AllGather_MatMul%20Triton工程实现.md)
- [GTX 4090 的 Attention 诡异](kernels/GTX%204090%20的%20Attention%20诡异.md)
- [GTX 4090 的 cuda graph 诡异](kernels/GTX%204090%20的%20cuda%20graph%20诡异.md)
- [RMSNorm的精度陷阱：记一次LLM推理精度调查](kernels/RMSNorm的精度陷阱：记一次LLM推理精度调查.md)
- [从DeepSeek V3.2 DSA算子看TileLang编译器的细节](kernels/从DeepSeek%20V3.2%20DSA算子看TileLang编译器的细节.md)
- [使用NCU和Cursor Claude-sonnet-3.5写出高效cuda算子的正确姿势](kernels/使用NCU和Cursor%20Claude-sonnet-3.5写出高效cuda算子的正确姿势.md)
- [详解vLLM和SGLang awq dequantize kernel的魔法](kernels/详解vLLM和SGLang%20awq%20dequantize%20kernel的魔法.md)

</details>

<details>
<summary>专家并行</summary>

- [MoE之年的总结和MoE 推理优化的一些认识](moe/MoE之年的总结和MoE%20推理优化的一些认识.md)
- [moe_align_block_size_kernel优化详解](moe/moe_align_block_size_kernel优化详解.md)

</details>

<details>
<summary>扩散模型与缓存</summary>

- [Cache-Dit 学习笔记](diffusion/Cache-Dit%20学习笔记.md)
- [LightX2V Ulysses Attention 实现学习笔记](diffusion/LightX2V%20Ulysses%20Attention%20实现学习笔记.md)
- [上新：Cache-DIT 支持LTX-2模型](diffusion/上新：Cache-DIT%20支持LTX-2模型.md)
- [在 Cache-DiT 框架下实现原生 Serving功能](diffusion/在%20Cache-DiT%20框架下实现原生%20Serving功能.md)
- [KDA-Pilot 优化 SGLang Diffusion Kernel 效果与经验](sglang/KDA-Pilot%20优化%20SGLang%20Diffusion%20Kernel%20效果与经验.md)
- [SGLang Diffusion 学习笔记](sglang/SGLang%20Diffusion%20学习笔记.md)
- [分享下 KDA 优化SGLang Diffusion Kernel 需要注意的一些坑和prompt实践](sglang/分享下%20KDA%20优化SGLang%20Diffusion%20Kernel%20需要注意的一些坑和prompt实践.md)
- [记录下SGLang Diffusion BCG的实现和调试](sglang/记录下SGLang%20Diffusion%20BCG的实现和调试.md)
- [通过零开销逐层权重卸载技术将SGLang Diffusion wan2.2的推理速度加速60%](sglang/通过零开销逐层权重卸载技术将SGLang%20Diffusion%20wan2.2的推理速度加速60%25.md)

</details>

<details>
<summary>训练与框架</summary>

- [ZeRO 与通信原语](infra/Zero.md)
- [第一视角参与开源推理框架开发的一年](infra/第一视角参与开源推理框架开发的一年.md)

</details>

<details>
<summary>vLLM 与 TensorRT-LLM</summary>

- [FlashInfer集成TensorRT-LLM cubin kernel技术分析](trt-llm/FlashInfer集成TensorRT-LLM%20cubin%20kernel技术分析.md)
- [vLLM PIECEWISE CUDA Graph 技术学习笔记](vllm/vLLM%20PIECEWISE%20CUDA%20Graph%20技术学习笔记.md)

</details>

<details>
<summary>SGLang 推理与算子</summary>

- [DeepSeek-V4.1 Flash推理优化实录：从35到873 tokens每秒](sglang/DeepSeek-V4.1%20Flash推理优化实录：从35到873%20tokens每秒.md)
- [HPC-Ops gemm_bf16xfp32 Kernel笔记：FP32权重拆两个BF16跑Tensor Core](sglang/HPC-Ops%20gemm_bf16xfp32%20Kernel笔记：FP32权重拆两个BF16跑Tensor%20Core.md)
- [LMCache + SGLang Feature 解读](sglang/LMCache%20+%20SGLang%20Feature%20解读.md)
- [SGLang 2025-8月性能优化技巧记录](sglang/SGLang%202025-8月性能优化技巧记录.md)
- [SGLang 2025-9月性能优化技巧记录](sglang/SGLang%202025-9月性能优化技巧记录.md)
- [SGLang Custom AllReduce v1 与 v2 实现原理详解](sglang/SGLang%20Custom%20AllReduce%20v1%20与%20v2%20实现原理详解.md)
- [SGLang DP MLA 特性解读](sglang/SGLang%20DP%20MLA%20特性解读.md)
- [SGLang MLA 实现解析](sglang/SGLang%20MLA%20实现解析.md)
- [SGLang 优化Triton FusedMoE 的一个新技巧](sglang/SGLang%20优化Triton%20FusedMoE%20的一个新技巧%E2%80%8B.md)
- [SGLang 支持Flash Attention V3 Backend](sglang/SGLang%20支持Flash%20Attention%20V3%20Backend.md)
- [SGLang 某些模型的 CUDA Graph 为什么会有上百条decode cuda stream](sglang/SGLang%20某些模型的%20CUDA%20Graph%20为什么会有上百条decode%20cuda%20stream.md)
- [SGLang 确定性推理实现技术细节笔记](sglang/SGLang%20确定性推理实现技术细节笔记.md)
- [SGLang的Expert Parallel特性解读](sglang/SGLang的Expert%20Parallel特性解读.md)
- [SM100 NVFP4 Quant实现笔记](sglang/SM100%20NVFP4%20Quant实现笔记.md)
- [一个Dispatch Dtype引起的fp8 quant kernel性能问题](sglang/一个Dispatch%20Dtype引起的fp8%20quant%20kernel性能问题.md)
- [分享一个DeepSeek V3和R1中 Shared Experts和普通Experts融合的小技巧](sglang/分享一个DeepSeek%20V3和R1中%20Shared%20Experts和普通Experts融合的小技巧.md)
- [单机H200最快DeepSeek V3和R1推理系统优化秘籍](sglang/单机H200最快DeepSeek%20V3和R1推理系统优化秘籍.md)
- [图解DeepSeek V3 biased_grouped_topk cuda融合算子fused_moe_gate kernel](sglang/图解DeepSeek%20V3%20biased_grouped_topk%20cuda融合算子fused_moe_gate%20kernel.md)
- [如何系统性定位并分析 PyTorch 模型推理中的性能瓶颈](sglang/如何系统性定位并分析%20PyTorch%20模型推理中的性能瓶颈.md)
- [智源 FlagOS × SGLang 多芯片算子优化挑战赛：从可移植 Kernel 到生产级 Serving](sglang/智源%20FlagOS%20×%20SGLang%20多芯片算子优化挑战赛：从可移植%20Kernel%20到生产级%20Serving.md)
- [面向 SGLang 的自动驾驶开发：远程连接、CUDA Crash 排查，自动benchmark 与 Profile 分析](sglang/面向%20SGLang%20的自动驾驶开发：远程连接、CUDA%20Crash%20排查，自动benchmark%20与%20Profile%20分析%E2%80%8B.md)

</details>

<details>
<summary>开发工具与性能排查</summary>

- [AI Agent 驱动的 SGLang Kernel 一等公民化：sglang.kernels 的设计与实践](sglang/AI%20Agent%20驱动的%20SGLang%20Kernel%20一等公民化：sglang.kernels%20的设计与实践.md)
- [AI-Infra-Auto-Driven-SKILLS v0.1.5：给 Codex 和 Claude Code 的推理框架工作流](sglang/AI-Infra-Auto-Driven-SKILLS%20v0.1.5：给%20Codex%20和%20Claude%20Code%20的推理框架工作流.md)
- [An Initial Exploration of Agent-Assisted SGLang Development](sglang/An%20Initial%20Exploration%20of%20Agent-Assisted%20SGLang%20Development.md)
- [Codex goal 代码解读：原生长任务目标的实现，以及它和 Humanize 1.0区别的一点理解](sglang/Codex%20goal%20代码解读：原生长任务目标的实现，以及它和%20Humanize%201.0区别的一点理解.md)
- [Codex在推理框架上能蹬出什么优化](sglang/Codex在推理框架上能蹬出什么优化.md)
- [Codex正在重塑传统推理框架开发流程](sglang/Codex正在重塑传统推理框架开发流程.md)
- [Humanize 带来的Codex使用范式变化，解锁 Agent 优化 kernel 上限](sglang/Humanize%20带来的Codex使用范式变化，解锁%20Agent%20优化%20kernel%20上限.md)
- [SGLang SOTA Humanize Loop：让 Codex 自动追推理性能到 SOTA](sglang/SGLang%20SOTA%20Humanize%20Loop：让%20Codex%20自动追推理性能到%20SOTA.md)
- [使用 Agent 助力 SGLang 开发的初步探索](sglang/使用%20Agent%20助力%20SGLang%20开发的初步探索.md)
- [基于Agent的SGLang Diffusion Kernel优化实践：Qwen-Image、FLUX.2和视频模型](sglang/基于Agent的SGLang%20Diffusion%20Kernel优化实践：Qwen-Image、FLUX.2和视频模型.md)
- [把Codex装进飞书：在手机上远程开发SGLang推理框架](sglang/把Codex装进飞书：在手机上远程开发SGLang推理框架.md)
- [记录下SGLang 开发，debug的几个技巧第二弹](sglang/记录下SGLang%20开发，debug的几个技巧第二弹.md)
- [记录下SGLang 开发，编译和Profile的几个小技巧](sglang/记录下SGLang%20开发，编译和Profile的几个小技巧.md)
- [记录下SGLang开发，优化，debug的技巧之大SKILL时代已来临](sglang/记录下SGLang开发，优化，debug的技巧之大SKILL时代已来临.md)
- [面向 SGLang 的 Profile Analysis SKILL：3 张表定位 Kernel Fuse 和 Overlap 机会](sglang/面向%20SGLang%20的%20Profile%20Analysis%20SKILL：3%20张表定位%20Kernel%20Fuse%20和%20Overlap%20机会.md)
- [面向 SGLang 的自动驾驶开发SKILLS更新：Serving 排障 SKILLS，如性能异常，CUDA Crash，通信Hang等](sglang/面向%20SGLang%20的自动驾驶开发SKILLS更新：Serving%20排障%20SKILLS，如性能异常，CUDA%20Crash，通信Hang等.md)
- [飞书和 cc-connect 详细配置教程](sglang/飞书和%20cc-connect%20详细配置教程.md)

</details>

## 课程与会议回放

- [GOSIM Hangzhou技术回放解读之GLM-4.5系列模型开源生态](infra/GOSIM%20Hangzhou技术回放解读之GLM-4.5系列模型开源生态.md)
- [GOSIM Hangzhou技术回放解读之IndustrializingContinuousLearning](infra/GOSIM%20Hangzhou技术回放解读之IndustrializingContinuousLearning.md)
- [GOSIM Hangzhou技术回放解读之Omni-Infer中的MTP投机推理方案](infra/GOSIM%20Hangzhou技术回放解读之Omni-Infer中的MTP投机推理方案.md)
- [GOSIM Hangzhou技术回放解读之OpenSeek开源驱动的下一代AI模型](infra/GOSIM%20Hangzhou技术回放解读之OpenSeek开源驱动的下一代AI模型.md)
- [GOSIM Hangzhou技术回放解读之蚂蚁AI网关大规模在线推理服务集群优化](infra/GOSIM%20Hangzhou技术回放解读之蚂蚁AI网关大规模在线推理服务集群优化.md)
- [GOSIM Hangzhou技术回放解读之蚂蚁多模态大模型Ming-Omni实践](infra/GOSIM%20Hangzhou技术回放解读之蚂蚁多模态大模型Ming-Omni实践.md)
- [DeepEP：介绍与最佳实践](moe/DeepEP：介绍与最佳实践.md)
- [NVIDIA技术沙龙 《大规模EP优化：PD分离MoE并行方式》课程笔记](moe/NVIDIA技术沙龙%20《大规模EP优化：PD分离MoE并行方式》课程笔记.md)
- [NVIDIA技术沙龙《强化学习流水线优化：性能分析与 Rollout加速》演讲笔记](rl/NVIDIA技术沙龙《强化学习流水线优化：性能分析与%20Rollout加速》演讲笔记.md)
- [verl: Flexible and Efficient RL for LLMs](rl/verl%3A%20Flexible%20and%20Efficient%20RL%20for%20LLMs.md)
- [GOSIM Hangzhou技术回放解读之SpecForge与EAGLE3训练框架](sglang/GOSIM%20Hangzhou技术回放解读之SpecForge与EAGLE3训练框架.md)
- [GOSIM Hangzhou技术回放解读之verl大规模LLM RL框架和SGLang推理后端](sglang/GOSIM%20Hangzhou技术回放解读之verl大规模LLM%20RL框架和SGLang推理后端.md)
- [GOSIM Hangzhou技术回放解读之训练中释放和拉起SGLang](sglang/GOSIM%20Hangzhou技术回放解读之训练中释放和拉起SGLang.md)
- [蚂蚁开源 x SGLang Meetup技术回放解读之基于CUTE DSL的通信计算重叠算子实践](sglang/蚂蚁开源%20x%20SGLang%20Meetup技术回放解读之基于CUTE%20DSL的通信计算重叠算子实践.md)
- [蚂蚁开源 x SGLang Meetup技术回放解读之蚂蚁面向大规模分布式推理的KVCache 多级缓存系统](sglang/蚂蚁开源%20x%20SGLang%20Meetup技术回放解读之蚂蚁面向大规模分布式推理的KVCache%20多级缓存系统.md)
- [蚂蚁开源 x SGLang Meetup技术回放解读之面向DeepSeek系列模型的深度优化与实践](sglang/蚂蚁开源%20x%20SGLang%20Meetup技术回放解读之面向DeepSeek系列模型的深度优化与实践.md)
- [青稞社区SGLang DeepSeek V4回放解读之在SGLang上部署和优化DeepSeek-V4](sglang/青稞社区SGLang%20DeepSeek%20V4回放解读之在SGLang上部署和优化DeepSeek-V4.md)
- [NVIDIA AI 加速精讲堂-TensorRT-LLM 应用与部署](trt-llm/NVIDIA%20AI%20加速精讲堂-TensorRT-LLM%20应用与部署.md)
- [NVIDIA AI 加速精讲堂-TensorRT-LLM量化原理、实现与优化](trt-llm/NVIDIA%20AI%20加速精讲堂-TensorRT-LLM量化原理、实现与优化.md)

## 译文与译述

<details>
<summary>推理框架与算子</summary>

- [在 SGLang 实现 Flash Attention 后端：基础与 KV Cache（GiantPandaLLM 译）](sglang/Implement%20Flash%20Attention%20Backend%20in%20SGLang%20-%20Basics%20and%20KV%20Cache.md)
- [SGLang JIT Kernel 介绍（含官方指南节译）](sglang/SGLang_JIT_技术文档.md)
- [SGLang支持Gpt-Oss性能优化博客](sglang/SGLang支持Gpt-Oss性能优化博客.md)
- [【DistServe 博客翻译】通过PD分离实现LLM服务中的最大有效吞吐量](sglang/【DistServe%20博客翻译】通过PD分离实现LLM服务中的最大有效吞吐量.md)
- [【博客翻译·译述】PyTorch 用 torch.compile 把 LayerNorm 和 RMSNorm 做到 SOTA](sglang/【博客翻译·译述】PyTorch%20用%20torch.compile%20把%20LayerNorm%20和%20RMSNorm%20做到%20SOTA.md)
- [【博客翻译】MiniMax-H3 在 8×H200 上：无损加速 1.95 倍，在 0.76–0.91 SSIM 下最高加速 6.24 倍](sglang/【博客翻译】MiniMax-H3%20在%208×H200%20上：无损加速%201.95%20倍，在%200.76–0.91%20SSIM%20下最高加速%206.24%20倍.md)
- [【博客翻译】Qwen3.8-Flash-Next：SGLang Day-0 支持](sglang/【博客翻译】Qwen3.8-Flash-Next：SGLang%20Day-0%20支持.md)
- [【博客翻译】SGLang 中的 DSpark：置信度驱动、可变长度验证的推测解码](sglang/【博客翻译】SGLang%20中的%20DSpark：置信度驱动、可变长度验证的推测解码.md)
- [【博客翻译】SGLang 和 Miles 为 Kimi K3 提供 Day-0 支持](sglang/【博客翻译】SGLang%20和%20Miles%20为%20Kimi%20K3%20提供%20Day-0%20支持.md)
- [【博客翻译】在SGLang中使用reasoning模型](sglang/【博客翻译】在SGLang中使用reasoning模型.md)
- [【博客翻译】用 SGLang-JAX 在 TPU 上优化 Ling-2.6-1T：用一个 Pallas Kernel 把 MoE 数据搬运隐藏到计算后面](sglang/【博客翻译】用%20SGLang-JAX%20在%20TPU%20上优化%20Ling-2.6-1T：用一个%20Pallas%20Kernel%20把%20MoE%20数据搬运隐藏到计算后面.md)
- [vLLM P2P NCCL Connector 设计文档（中文）](vllm/vllm-p2p_nccl_connector_zh.md)

</details>

<details>
<summary>OpenAI Cookbook</summary>

- [【翻译】使用 Codex CLI 和 Agents SDK 构建一致的工作流](codex/【翻译】使用%20Codex%20CLI%20和%20Agents%20SDK%20构建一致的工作流.md)
- [【翻译】使用 Codex SDK 构建代码审查](codex/【翻译】使用%20Codex%20SDK%20构建代码审查.md)
- [【翻译】使用 Codex 进行代码库现代化改造](codex/【翻译】使用%20Codex%20进行代码库现代化改造.md)
- [【翻译】使用 PLANS.md 解决多小时复杂问题](codex/【翻译】使用%20PLANS.md%20解决多小时复杂问题.md)
- [【翻译】使用 codex-cli 自动化 Jira 与 GitHub 工作流](codex/【翻译】使用%20codex-cli%20自动化%20Jira%20与%20GitHub%20工作流.md)
- [【翻译】在 Codex 中使用 Goals：长时间工作的持久目标](codex/【翻译】在%20Codex%20中使用%20Goals：长时间工作的持久目标.md)
- [【翻译】在 GitLab 中使用 Codex CLI 自动修复代码质量和安全问题](codex/【翻译】在%20GitLab%20中使用%20Codex%20CLI%20自动修复代码质量和安全问题.md)
- [【翻译】用 Codex CLI 在 GitHub 上自动修复 CI 失败](codex/【翻译】用%20Codex%20CLI%20在%20GitHub%20上自动修复%20CI%20失败.md)
- [【翻译】用 Codex 构建迭代式修复循环](codex/【翻译】用%20Codex%20构建迭代式修复循环.md)

</details>

## 转载与署名文章

- [DeepSeek-V3 + SGLang 推理优化（Paul Chang，授权翻译转载）](sglang/DeepSeek-V3%20+%20SGLang%3A%20推理优化%20%28v0.4.3.post2+sgl-kernel%3A0.0.3.post6%29.md)
- [PDL 在 SGLang Kimi K3 中的应用（SGLang Team）](sglang/PDL%20在%20SGLang%20Kimi%20K3%20中的应用.md)
- [SGLang v4.8.0 PD 分离性能研究（Lei Wang 等，GiantPandaCV 编辑）](sglang/SGLang%20v4.8.0%20PD分离性能研究.md)
- [SGLang 中的 CUDA Graph 进阶指南（SGLang Team）](sglang/SGLang%20中的%20CUDA%20Graph%20进阶指南.md)
- [【博客转载】142 TFLOPS 的差距：为什么在 Blackwell 上 FP4 MoE 算子工程至关重要](sglang/【博客转载】142%20TFLOPS%20的差距：为什么在%20Blackwell%20上%20FP4%20MoE%20算子工程至关重要.md)
- [【转载】SGLang 贴近硬件：用编译产物（PTX-SASS）评审 PR #26588、DeepGEMM 与架构迁移](sglang/【转载】SGLang%20贴近硬件：用编译产物（PTX-SASS）评审%20PR%20%2326588、DeepGEMM%20与架构迁移.md)
