from src.schedulers.pipeline_simulator import PipelineSimulator


def estimate_memory(results, num_stages, activation_mb):
    tasks = results["tasks"]

    print("\n===== MEMORY ESTIMATION =====")

    for stage in range(num_stages):
        events = []

        for task in tasks:
            if task.stage != stage:
                continue

            if task.direction == "forward":
                events.append((task.end, 1))
            else:
                events.append((task.end, -1))

        # Release activations before allocating new ones
        # when events have the same timestamp.
        events.sort(key=lambda event: (event[0], event[1]))

        retained = 0
        peak = 0

        for _, change in events:
            retained += change
            peak = max(peak, retained)

        peak_mb = peak * activation_mb

        print(
            f"Stage {stage}: "
            f"{peak} activations | "
            f"{peak_mb:.2f} MB"
        )


sim = PipelineSimulator(
    num_stages=4,
    num_microbatches=8,
)

activation_mb = 16

gpipe = sim.run_gpipe()
onef1b = sim.run_1f1b()

print("\n--- GPipe ---")
estimate_memory(gpipe, 4, activation_mb)

print("\n--- 1F1B ---")
estimate_memory(onef1b, 4, activation_mb)
