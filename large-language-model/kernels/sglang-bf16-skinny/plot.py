"""Render the checked-in H200 latency samples. Requires matplotlib."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def load(backend, suffix, projection):
    with (HERE / "data" / f"{backend}{suffix}.csv").open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["projection"] == projection]
    return sorted((int(r["m"]), float(r["median_us"])) for r in rows)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharey="col", layout="constrained")
    for col, (projection, title) in enumerate([("qkv", "QKV  ·  N = 6,144"),
                                               ("gate_up", "Gate / up  ·  N = 24,576")]):
        for row, suffix in enumerate(["", "-graph"]):
            ax = axes[row, col]
            for backend, color, marker in [("auto", "#245b91", "o"), ("gemv", "#ba4c28", "x")]:
                samples = load(backend, suffix, projection)
                x, y = zip(*samples)
                if suffix:
                    ax.scatter(x, y, label=backend, color=color, marker=marker,
                               s=30, linewidths=1.3, zorder=3,
                               facecolors="none" if marker == "o" else color)
                else:
                    ax.plot(x, y, label=backend, color=color, linewidth=1.15, alpha=.85)
            if row == 0:
                ax.set_title(title, loc="left", weight="bold")
                ax.set_xticks([1, 32, 64, 96, 128, 160, 192])
            else:
                ax.set_xscale("log", base=2)
                measured = [m for m, _ in samples]
                ax.set_xticks(measured, labels=[str(m) for m in measured])
                ax.set_xlabel("M (input rows, log scale)")
            ax.set_ylabel(("Eager" if row == 0 else "Graph replay") + " median (µs)")
            ax.grid(axis="y", alpha=.22)
            ax.spines[["right", "top"]].set_visible(False)
            ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.suptitle("SGLang BF16 projection latency on one H200  ·  K = 4,096",
                 fontsize=15, weight="bold")
    fig.savefig(HERE / "latency.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
