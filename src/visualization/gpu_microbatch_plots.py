import argparse
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/local")
    args = parser.parse_args()

    output = Path(args.results_dir)
    data = pd.read_csv(output / "gpu_microbatch_repeated_summary.csv")

    # Throughput graph with standard deviation.
    plt.figure(figsize=(9, 5))
    plt.errorbar(
        data["microbatch_size"],
        data["mean_throughput"],
        yerr=data["std_throughput"],
        marker="o",
        capsize=5,
    )
    plt.title("GPU Throughput vs Microbatch Size")
    plt.xlabel("Microbatch Size")
    plt.ylabel("Throughput (samples/second)")
    plt.ylim(bottom=0)
    plt.xticks(data["microbatch_size"])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        output / "gpu_microbatch_throughput.png",
        dpi=300,
    )
    plt.close()

    # Peak memory graph.
    plt.figure(figsize=(9, 5))
    plt.plot(
        data["microbatch_size"],
        data["mean_peak_memory_mb"],
        marker="o",
    )
    plt.title("GPU Peak Memory vs Microbatch Size")
    plt.xlabel("Microbatch Size")
    plt.ylabel("Peak Allocated GPU Memory (MB)")
    plt.ylim(bottom=0)
    plt.xticks(data["microbatch_size"])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        output / "gpu_microbatch_memory.png",
        dpi=300,
    )
    plt.close()

    print("Graphs generated successfully:")
    print(output / "gpu_microbatch_throughput.png")
    print(output / "gpu_microbatch_memory.png")


if __name__ == "__main__":
    main()
