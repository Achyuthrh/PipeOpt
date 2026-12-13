
from src.schedulers.pipeline_simulator import PipelineSimulator
from src.schedulers.memory_analysis import analyze_activation_memory


def run_comparison():
    num_stages = 4
    microbatch_counts = [1, 2, 4, 8, 16, 32]

    print("\n========== PIPEOPT SCHEDULE COMPARISON ==========")
    print(f"Pipeline stages: {num_stages}")
    print("Schedule comparison: GPipe vs 1F1B")
    print("-" * 90)

    print(
        f"{'Microbatches':>12} | "
        f"{'Schedule':>8} | "
        f"{'Makespan':>10} | "
        f"{'Utilization':>12} | "
        f"{'Peak activations':>18} | "
        f"{'Throughput':>10}"
    )
    print("-" * 90)

    for num_microbatches in microbatch_counts:
        for schedule_name in ["GPipe", "1F1B"]:
            sim = PipelineSimulator(
                num_stages=num_stages,
                num_microbatches=num_microbatches,
            )

            if schedule_name == "GPipe":
                results = sim.run_gpipe()
            else:
                results = sim.run_1f1b()

            peaks = analyze_activation_memory(
                results,
                num_stages,
                verbose=False,
            )

            total_peak_activations = sum(peaks.values())
            throughput = (
                num_microbatches / results["makespan"]
                if results["makespan"] > 0
                else 0
            )

            print(
                f"{num_microbatches:>12} | "
                f"{schedule_name:>8} | "
                f"{results['makespan']:>10.2f} | "
                f"{results['utilization_percent']:>11.2f}% | "
                f"{total_peak_activations:>18} | "
                f"{throughput:>10.4f}"
            )

        print("-" * 90)


if __name__ == "__main__":
    run_comparison()
