"""Replay the archived H200 sweep from CSVs and sidecars without GPUs or PyTorch."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


PROJECTIONS = {"qkv": 6144, "gate_up": 24576}
GRAPH_M = (1, 2, 8, 32, 64, 128, 192)


def read_run(directory, backend, graph):
    name = backend + ("-graph" if graph else "")
    config = json.loads((directory / f"{name}.json").read_text())
    expected = dict(backend=backend, resolved_backend=backend, cuda_graph=graph,
                    batches=5, repetitions=20, device="NVIDIA H200", capability=[9, 0],
                    warmup=10, seed=42)
    if any(config.get(k) != value for k, value in expected.items()):
        raise ValueError(f"{name}: unexpected run metadata")
    for key in ("torch", "cuda", "driver", "source_sha256", "config_sha256", "sglang_distribution"):
        if not config.get(key):
            raise ValueError(f"{name}: missing {key}")
    for key in ("backend", "resolved_backend", "cuda_graph"):
        del config[key]
    rows = {}
    shapes = GRAPH_M if graph else range(1, 193)
    with (directory / f"{name}.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            projection, m = row["projection"], int(row["m"])
            key = projection, m
            where = f"{name}: {projection} M={m}"
            if key in rows or m not in shapes or projection not in PROJECTIONS:
                raise ValueError(f"{where}: duplicate or unexpected projection")
            if int(row["n"]) != PROJECTIONS[projection] or int(row["k"]) != 4096:
                raise ValueError(f"{where}: invalid matrix dimensions")
            samples = [float(row[f"batch_{i}_us"]) for i in range(1, 6)]
            if not all(math.isfinite(x) and x > 0 for x in samples):
                raise ValueError(f"{where}: invalid duration")
            if median(samples) != float(row["median_us"]):
                raise ValueError(f"{where}: incorrect median")
            errors = [float(row[k]) for k in ("max_abs_error", "relative_l2_error")]
            if not all(math.isfinite(x) and x >= 0 for x in errors):
                raise ValueError(f"{where}: invalid recorded error")
            symbols = json.loads(row["cuda_kernel_names"])
            if (not isinstance(symbols, list) or len(symbols) != (20 if graph else 1)
                    or len(set(symbols)) != 1 or not isinstance(symbols[0], str) or not symbols[0]):
                raise ValueError(f"{where}: missing or mixed GPU launches")
            special = backend == "gemv" and key == ("qkv", 1)
            route = "_bf16_gemm_dispatch_impl > " if backend == "gemv" else ""
            route += "hopper_bf16_gemv" if special else "F.linear"
            if row["route"] != route or ("hopper_bf16_gemv_kernel" in symbols[0]) != special:
                raise ValueError(f"{where}: Python route or GPU symbol changed")
            rows[key] = symbols[0], median(samples), errors
    if len(rows) != len(PROJECTIONS) * len(shapes):
        raise ValueError(f"{name}: incomplete sweep")
    return config, rows


def audit(directory, transitions=False):
    metadata = None
    all_errors = []
    for graph in (False, True):
        runs = {}
        for backend in ("auto", "gemv"):
            config, runs[backend] = read_run(directory, backend, graph)
            if metadata is not None and metadata != config:
                raise ValueError("inconsistent environments across runs")
            metadata = config
            all_errors.extend(row[2] for row in runs[backend].values())
        diff = sorted(key for key, row in runs["auto"].items() if row[0] != runs["gemv"][key][0])
        if diff != [("qkv", 1)]:
            raise ValueError(f"unexpected backend symbol differences: {diff}")
        print("Graph" if graph else "Eager", len(runs["auto"]), "pairs, differing symbols:", diff)
        if graph:
            continue  # These points are sparse. Do not infer boundaries between them.
        for projection in PROJECTIONS:
            for backend, rows in runs.items():
                sequence = [rows[projection, m] for m in range(1, 193)]
                changes = [m for m in range(2, 193) if sequence[m-1][0] != sequence[m-2][0]]
                print(projection, backend, len(changes), "changes")
                if transitions:
                    for m in changes:
                        prev, new = sequence[m-2], sequence[m-1]
                        print(f"  M={m-1}->{m}: {prev[1]:.2f}->{new[1]:.2f} us, {prev[0]} -> {new[0]}")
    absolute, relative = (max(column) for column in zip(*all_errors))
    print(f"{len(all_errors)} rows, max abs={absolute:.6f}, max relative L2={relative:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path, default=Path(__file__).with_name("data"))
    parser.add_argument("--transitions", action="store_true", help="show adjacent eager symbol changes")
    args = parser.parse_args()
    audit(args.data, args.transitions)
