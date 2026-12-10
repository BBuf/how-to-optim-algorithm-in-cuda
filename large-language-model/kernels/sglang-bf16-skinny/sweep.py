"""Measure eager SGLang BF16 linear dispatch on one Hopper GPU (one backend per process)."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from sglang.srt.layers.quantization import unquant
from sglang.srt.runtime_context import SpawnRanks, publish
from sglang.srt.server_args import ServerArgs


def record_route(apply):
    # Observe calls during one untimed invocation; leave the dispatch functions intact.
    calls = []

    def observe(frame, event, arg):
        if event == "c_call" and arg is torch.nn.functional.linear:
            calls.append("F.linear")
        if event == "call" and frame.f_globals.get("__name__", "").startswith(
            "sglang."
        ):
            name = frame.f_code.co_name
            if name in {
                "_bf16_gemm_dispatch_impl",
                "hopper_bf16_tiny_gemv",
                "hopper_bf16_gemv",
            }:
                calls.append(name)

    sys.setprofile(observe)
    try:
        apply()
    finally:
        sys.setprofile(None)
    if not calls or calls[-1] == "_bf16_gemm_dispatch_impl":
        raise RuntimeError(f"unrecognized dispatch: {calls}")
    return " > ".join(calls)


def sample(apply, ref, x, batches, repetitions, graph_mode):
    # Keep the weights and activation live throughout; no L2 flush between invocations.
    for _ in range(10):
        actual = apply()
    if graph_mode:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            route = record_route(apply)
            # Retain the last output so it can be compared after a replay.
            for _ in range(repetitions - 2):
                apply()
            actual = apply()
        launch = graph.replay
        calls_per_batch = 1
        launch()
    else:
        route = record_route(apply)
        launch = apply
        calls_per_batch = repetitions
    if actual.dtype != torch.bfloat16 or actual.shape != ref.shape:
        raise RuntimeError(f"unexpected output {actual.shape} {actual.dtype}")
    torch.testing.assert_close(actual.float(), ref, rtol=0.01, atol=0.005)
    error = actual.float() - ref
    max_abs = error.abs().max().item()
    rel_l2 = (error.norm() / ref.norm()).item()
    for _ in range(10):
        launch()
    torch.cuda.synchronize()
    us = []
    for _ in range(batches):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for _ in range(calls_per_batch):
            launch()
        end.record()
        end.synchronize()
        us.append(start.elapsed_time(end) * 1000 / repetitions)

    # A separate profile for each shape keeps kernel attribution unambiguous.
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        launch()
        torch.cuda.synchronize()
    launches = [
        event.name
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    if not launches:
        raise RuntimeError(f"no CUDA kernel events for input {x.shape}")
    return [route, json.dumps(launches), max_abs, rel_l2, statistics.median(us), *us]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "gemv"), required=True)
    parser.add_argument(
        "--model-config-dir", required=True, help="local Qwen3-8B config.json directory"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-m", type=int, default=192)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument(
        "--graph",
        action="store_true",
        help="capture a batch in a CUDA Graph at seven selected M values",
    )
    args = parser.parse_args()
    if min(args.max_m, args.batches, args.repetitions) <= 0:
        parser.error("max-m, batches and repetitions must be positive")
    if args.graph and args.repetitions < 2:
        parser.error("graph mode needs at least two repetitions")
    config_path = Path(args.model_config_dir).resolve()
    config = json.loads((config_path / "config.json").read_text())
    publish(
        ServerArgs(model_path=str(config_path), bf16_gemm_backend=args.backend),
        role="scheduler",
        ranks=SpawnRanks(world_rank=0, gpu_id=0),
    )
    unquant.initialize_bf16_gemm_config()
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    method = unquant.UnquantizedLinearMethod()
    k = config["hidden_size"]
    projections = {
        "qkv": (config["num_attention_heads"] + 2 * config["num_key_value_heads"])
        * config["head_dim"],
        "gate_up": 2 * config["intermediate_size"],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    info = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "sglang_distribution": importlib.metadata.version("sglang"),
        "source_sha256": hashlib.sha256(
            Path(unquant.__file__).read_bytes()
        ).hexdigest(),
        "config_sha256": hashlib.sha256(
            (config_path / "config.json").read_bytes()
        ).hexdigest(),
        "device": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(),
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip(),
        "backend": args.backend,
        "resolved_backend": unquant.get_bf16_gemm_backend().value,
        "cuda_graph": args.graph,
        "batches": args.batches,
        "repetitions": args.repetitions,
        "warmup": 10,
        "seed": 42,
    }
    stem = args.backend + ("-graph" if args.graph else "")
    (args.out / f"{stem}.json").write_text(json.dumps(info, indent=2) + "\n")
    with (args.out / f"{stem}.csv").open("w", newline="") as f, torch.inference_mode():
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow(
            [
                "projection",
                "m",
                "n",
                "k",
                "route",
                "cuda_kernel_names",
                "max_abs_error",
                "relative_l2_error",
                "median_us",
                *[f"batch_{i+1}_us" for i in range(args.batches)],
            ]
        )
        for projection, n in projections.items():
            layer = torch.nn.Module()
            layer.weight = torch.nn.Parameter(
                (torch.randn((n, k), device="cuda") / math.sqrt(k)).bfloat16(),
                requires_grad=False,
            )
            weights_fp32 = layer.weight.float()
            inputs = torch.randn((args.max_m, k), device="cuda").bfloat16()
            sizes = (
                [1, 2, 8, 32, 64, 128, 192] if args.graph else range(1, args.max_m + 1)
            )
            for m in sizes:
                if m > args.max_m:
                    continue
                x = inputs[:m]
                ref = x.float() @ weights_fp32.T
                measurements = sample(
                    lambda: method.apply(layer, x),
                    ref,
                    x,
                    args.batches,
                    args.repetitions,
                    args.graph,
                )
                rows.writerow([projection, m, n, k, *measurements])
                if m == 1 or m % 32 == 0:
                    f.flush()
                    print(projection, m, measurements[0], flush=True)


if __name__ == "__main__":
    main()
