"""Recompute the H200/GB300 reduction tables from complete CSV runs."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

MODES = (("v0", "first_pass"), ("v8", "first_pass"), ("v0", "full"),
         ("v8", "full"), ("CUB", "full"))


def summarize(path, capacity):
    measurements = defaultdict(dict)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            n = int(row["n"])
            block_count = (n + 255) // 256
            op = row["operation"], row["scope"]
            if op not in MODES or not 1 <= n <= 2**27:
                raise ValueError(f"unexpected operation or size: {op}, n={n}")
            outputs = 1
            if op[1] == "first_pass":
                outputs = block_count if op[0] == "v0" else min(block_count, capacity)
            # Complete periods (-6..6) contribute zero, then sum the prefix.
            r = n % 13
            expected = r * (r - 13) // 2
            if int(row["correct_sum"]) != expected or int(row["output_elements"]) != outputs:
                raise ValueError(f"incorrect sum or output count at {op}, n={n}")
            batch = int(row["batch"])
            us = float(row["mean_us"])
            key = n, op
            if batch in measurements[key] or not math.isfinite(us) or us <= 0:
                raise ValueError(f"duplicate batch or invalid duration: {key}, batch={batch}")
            measurements[key][batch] = us

    if not measurements:
        raise ValueError("empty run")
    for n in sorted({n for n, op in measurements}):
        values = []
        for op in MODES:
            batches = measurements[n, op]
            if set(batches) != set(range(1, 8)):
                raise ValueError(f"incomplete batch set: {op}, n={n}")
            values.append(median(batches.values()))
        yield n, values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--capacity", type=int, required=True,
                        help="v8 grid cap, e.g. 1056 on the recorded H200 or 1216 on GB300")
    args = parser.parse_args()
    print("n | v0 first | v8 first | v0 full | v8 full | CUB full (us)")
    for n, values in summarize(args.file, args.capacity):
        print(f"{n:,}", *(f"{us:.3f}" for us in values), sep=" | ")
