import argparse
import csv
import gc
import time
from pathlib import Path

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 10),
        )

    def forward(self, x):
        return self.network(x)


def benchmark_microbatch(
    X,
    y,
    microbatch_size,
    effective_batch_size=128,
    epochs=3,
):
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    model = MLP().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    num_samples = len(X)

    # Warm up GPU kernels.
    optimizer.zero_grad(set_to_none=True)
    warmup_output = model(X[:microbatch_size])
    warmup_loss = criterion(warmup_output, y[:microbatch_size])
    warmup_loss.backward()
    optimizer.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    for epoch in range(epochs):
        indices = torch.randperm(num_samples, device="cuda")

        for start in range(0, num_samples, effective_batch_size):
            batch_indices = indices[start:start + effective_batch_size]
            batch_x = X[batch_indices]
            batch_y = y[batch_indices]

            optimizer.zero_grad(set_to_none=True)

            for micro_start in range(
                0, effective_batch_size, microbatch_size
            ):
                micro_x = batch_x[
                    micro_start:micro_start + microbatch_size
                ]
                micro_y = batch_y[
                    micro_start:micro_start + microbatch_size
                ]

                output = model(micro_x)
                loss = criterion(output, micro_y)

                # Accumulate gradients for the effective batch.
                scaled_loss = loss * (
                    microbatch_size / effective_batch_size
                )
                scaled_loss.backward()

            optimizer.step()

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time

    total_samples = num_samples * epochs
    throughput = total_samples / elapsed
    peak_memory_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
    )

    result = {
        "microbatch_size": microbatch_size,
        "effective_batch_size": effective_batch_size,
        "time_seconds": elapsed,
        "throughput": throughput,
        "peak_memory_mb": peak_memory_mb,
    }

    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/local")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)

    torch.manual_seed(42)

    num_samples = 8192
    effective_batch_size = 128
    epochs = 3

    X = torch.randn(num_samples, 512, device="cuda")
    y = torch.randint(0, 10, (num_samples,), device="cuda")

    microbatch_sizes = [16, 32, 64, 128]
    results = []

    print("\nRunning GPU microbatch benchmarks...\n")

    for microbatch_size in microbatch_sizes:
        print(f"Testing microbatch size: {microbatch_size}")

        result = benchmark_microbatch(
            X,
            y,
            microbatch_size=microbatch_size,
            effective_batch_size=effective_batch_size,
            epochs=epochs,
        )

        results.append(result)

        print(
            f"Time: {result['time_seconds']:.3f}s | "
            f"Throughput: {result['throughput']:.2f} samples/s | "
            f"Peak memory: {result['peak_memory_mb']:.2f} MB\n"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "gpu_microbatch_benchmark.csv"

    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nFINAL RESULTS")
    print("-" * 78)
    print(
        f"{'Microbatch':<15}"
        f"{'Time (s)':<15}"
        f"{'Throughput':<20}"
        f"{'Peak Memory (MB)':<20}"
    )
    print("-" * 78)

    for result in results:
        print(
            f"{result['microbatch_size']:<15}"
            f"{result['time_seconds']:<15.3f}"
            f"{result['throughput']:<20.2f}"
            f"{result['peak_memory_mb']:<20.2f}"
        )

    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()
