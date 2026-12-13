import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path


RESULTS_FILE = Path(
    "results/rtx5060ti/gpu_microbatch_repeated_raw.csv"
)


def load_benchmark_results():
    required_columns = {
        "microbatch_size",
        "time_seconds",
        "throughput",
        "peak_memory_mb",
        "trial",
    }

    grouped = defaultdict(list)

    with RESULTS_FILE.open("r", newline="") as file:
        reader = csv.DictReader(file)

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                "Benchmark CSV is missing required columns."
            )

        for row in reader:
            grouped[int(row["microbatch_size"])].append({
                "throughput": float(row["throughput"]),
                "time": float(row["time_seconds"]),
                "memory": float(row["peak_memory_mb"]),
            })

    results = []

    for microbatch_size, trials in sorted(grouped.items()):
        throughputs = [trial["throughput"] for trial in trials]
        times = [trial["time"] for trial in trials]
        memories = [trial["memory"] for trial in trials]

        results.append({
            "microbatch_size": microbatch_size,
            "throughput": statistics.mean(throughputs),
            "std": (
                statistics.stdev(throughputs)
                if len(throughputs) > 1 else 0.0
            ),
            "time": statistics.mean(times),
            "memory": max(memories),
            "trial_count": len(trials),
        })

    if not results:
        raise ValueError("No benchmark results found.")

    return results


def optimize_microbatch(memory_budget_mb):
    results = load_benchmark_results()

    feasible = [
        result for result in results
        if result["memory"] <= memory_budget_mb
    ]

    print("\nRTX 5060 Ti HARDWARE-AWARE MICROBATCH OPTIMIZATION")
    print(f"GPU memory budget: {memory_budget_mb:.2f} MB\n")

    print(
        f"{'Microbatch':>10} | {'Mean throughput':>16} | "
        f"{'Max memory':>12} | {'Trials':>6} | {'Status':>10}"
    )
    print("-" * 75)

    for result in results:
        status = (
            "FEASIBLE"
            if result["memory"] <= memory_budget_mb
            else "REJECTED"
        )

        print(
            f"{result['microbatch_size']:>10} | "
            f"{result['throughput']:>16.2f} | "
            f"{result['memory']:>12.2f} | "
            f"{result['trial_count']:>6} | "
            f"{status:>10}"
        )

    if not feasible:
        print("\nNo configuration fits the specified memory budget.")
        return None

    best = max(feasible, key=lambda item: item["throughput"])

    print("\nOPTIMAL MEASURED CONFIGURATION")
    print(f"Microbatch size : {best['microbatch_size']}")
    print(f"Mean throughput : {best['throughput']:.2f} samples/second")
    print(f"Mean time       : {best['time']:.3f} seconds")
    print(f"Maximum memory  : {best['memory']:.2f} MB")
    print(f"Throughput std  : {best['std']:.2f} samples/second")
    print(f"Number of trials: {best['trial_count']}")

    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--memory-budget-mb",
        type=float,
        default=80.0,
        help="Maximum allowed observed peak allocated GPU memory.",
    )

    args = parser.parse_args()

    if args.memory_budget_mb <= 0:
        parser.error("Memory budget must be positive.")

    optimize_microbatch(args.memory_budget_mb)