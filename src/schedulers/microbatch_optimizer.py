
from src.schedulers.pipeline_simulator import PipelineSimulator


def estimate_peak_activations(results, num_stages):
    tasks = results["tasks"]
    stage_peaks = []

    for stage in range(num_stages):
        events = []

        for task in tasks:
            if task.stage != stage:
                continue

            if task.direction == "forward":
                events.append((task.end, 1))
            else:
                events.append((task.end, -1))

        events.sort(key=lambda event: (event[0], event[1]))

        retained = 0
        peak = 0

        for _, change in events:
            retained += change
            peak = max(peak, retained)

        stage_peaks.append(peak)

    return max(stage_peaks, default=0)


def optimize_microbatches(
    num_stages=4,
    activation_mb=16,
    memory_budget_mb=96,
    candidates=None,
    forward_times=None,
    backward_times=None,
    communication_time=0.0,
):
    if candidates is None:
        candidates = [1, 2, 4, 8, 16, 32]

    if forward_times is None:
        forward_times = [1.0] * num_stages

    if backward_times is None:
        backward_times = [1.0] * num_stages

    if len(forward_times) != num_stages:
        raise ValueError("forward_times must match num_stages")

    if len(backward_times) != num_stages:
        raise ValueError("backward_times must match num_stages")

    if activation_mb <= 0 or memory_budget_mb <= 0:
        raise ValueError("Memory values must be positive")

    if communication_time < 0:
        raise ValueError("Communication time cannot be negative")

    results_table = []

    print("\n===== PIPEOPT ADAPTIVE MICROBATCH OPTIMIZER =====")
    print(f"Pipeline stages: {num_stages}")
    print(f"Activation size: {activation_mb} MB")
    print(f"Per-stage memory budget: {memory_budget_mb} MB")
    print(f"Forward stage times: {forward_times}")
    print(f"Backward stage times: {backward_times}")
    print(f"Communication cost: {communication_time}")

    for microbatches in candidates:
        sim = PipelineSimulator(
            num_stages=num_stages,
            num_microbatches=microbatches,
            forward_times=forward_times,
            backward_times=backward_times,
            communication_time=communication_time,
        )

        result = sim.run_1f1b()

        peak_activations = estimate_peak_activations(
            result,
            num_stages,
        )

        estimated_memory = peak_activations * activation_mb
        makespan = result["makespan"]

        throughput = (
            microbatches / makespan
            if makespan > 0
            else 0
        )

        feasible = estimated_memory <= memory_budget_mb

        results_table.append({
            "microbatches": microbatches,
            "makespan": makespan,
            "memory": estimated_memory,
            "throughput": throughput,
            "utilization": result["utilization_percent"],
            "feasible": feasible,
        })

    print(
        "\nMicrobatches | Makespan | Peak Memory | "
        "Utilization | Throughput | Status"
    )
    print("-" * 86)

    feasible_results = []

    for row in results_table:
        status = "FEASIBLE" if row["feasible"] else "REJECTED"

        print(
            f"{row['microbatches']:12} | "
            f"{row['makespan']:8.2f} | "
            f"{row['memory']:10.2f} MB | "
            f"{row['utilization']:10.2f}% | "
            f"{row['throughput']:10.4f} | "
            f"{status}"
        )

        if row["feasible"]:
            feasible_results.append(row)

    if not feasible_results:
        print("\nNo feasible configuration found.")
        return None

    best = max(
        feasible_results,
        key=lambda row: row["throughput"],
    )

    print("\n===== OPTIMAL CONFIGURATION =====")
    print(f"Microbatches: {best['microbatches']}")
    print(f"Makespan: {best['makespan']:.2f}")
    print(f"Estimated memory: {best['memory']:.2f} MB")
    print(f"Utilization: {best['utilization']:.2f}%")
    print(f"Throughput: {best['throughput']:.4f} microbatches/time unit")

    return best


if __name__ == "__main__":
    optimize_microbatches(
        num_stages=4,
        activation_mb=16,
        memory_budget_mb=96,
        forward_times=[1.0, 1.5, 2.0, 1.0],
        backward_times=[1.0, 1.5, 2.0, 1.0],
        communication_time=0.1,
    )

