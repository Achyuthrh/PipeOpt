import argparse
import csv
import random
import statistics
from pathlib import Path

import torch

from src.benchmarks.gpu_microbatch_benchmark import benchmark_microbatch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/local")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    sizes = [16, 32, 64, 128]
    trials = 5
    effective_batch_size = 128
    epochs = 3

    torch.manual_seed(42)
    X = torch.randn(8192, 512, device="cuda")
    y = torch.randint(0, 10, (8192,), device="cuda")

    rng = random.Random(2026)
    raw_results = []

    print("GPU:", torch.cuda.get_device_name(0))
    print(f"Running {trials} trials per microbatch size.")

    # Warm up every configuration once; discard these measurements.
    warmup_order = sizes.copy()
    rng.shuffle(warmup_order)

    print("\nWarming up configurations...")
    for size in warmup_order:
        benchmark_microbatch(
            X, y, size, effective_batch_size, epochs
        )

    # Run randomized trials.
    for trial in range(1, trials + 1):
        order = sizes.copy()
        rng.shuffle(order)

        print(f"\nTRIAL {trial}: order {order}")

        for size in order:
            result = benchmark_microbatch(
                X, y, size, effective_batch_size, epochs
            )
            result["trial"] = trial
            raw_results.append(result)

            print(
                f"Microbatch {size}: "
                f"{result['throughput']:.2f} samples/s, "
                f"{result['time_seconds']:.3f}s, "
                f"{result['peak_memory_mb']:.2f} MB"
            )

    summary = []

    for size in sizes:
        measurements = [
            r for r in raw_results
            if r["microbatch_size"] == size
        ]

        throughputs = [r["throughput"] for r in measurements]
        times = [r["time_seconds"] for r in measurements]
        memories = [r["peak_memory_mb"] for r in measurements]

        summary.append({
            "microbatch_size": size,
            "mean_throughput": statistics.mean(throughputs),
            "std_throughput": statistics.stdev(throughputs),
            "mean_time_seconds": statistics.mean(times),
            "mean_peak_memory_mb": statistics.mean(memories),
        })

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    with (output / "gpu_microbatch_repeated_raw.csv").open(
        "w", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=raw_results[0].keys())
        writer.writeheader()
        writer.writerows(raw_results)

    with (output / "gpu_microbatch_repeated_summary.csv").open(
        "w", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    print("\nFINAL AVERAGES")
    print("-" * 85)
    print(
        f"{'Microbatch':<13}{'Mean throughput':<20}"
        f"{'Std deviation':<18}{'Mean time':<15}{'Peak memory':<15}"
    )

    for row in summary:
        print(
            f"{row['microbatch_size']:<13}"
            f"{row['mean_throughput']:<20.2f}"
            f"{row['std_throughput']:<18.2f}"
            f"{row['mean_time_seconds']:<15.3f}"
            f"{row['mean_peak_memory_mb']:<15.2f}"
        )

    print(f"\nSaved raw trials and summary in {output}.")


if __name__ == "__main__":
    main()
