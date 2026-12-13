
def analyze_activation_memory(results, num_stages, verbose=True):
    tasks = results["tasks"]
    peak_activations = {}

    if verbose:
        print("\n===== ACTIVATION MEMORY ANALYSIS =====")

    for stage in range(num_stages):
        stage_tasks = [
            task for task in tasks
            if task.stage == stage
        ]

        events = []

        for task in stage_tasks:
            if task.direction == "forward":
                events.append((task.end, 1))
            else:
                events.append((task.end, -1))

        # Release activations before adding new ones
        # when events occur at the same time.
        events.sort(key=lambda event: (event[0], event[1]))

        retained = 0
        peak_retained = 0

        for time, change in events:
            retained += change
            peak_retained = max(peak_retained, retained)

        peak_activations[stage] = peak_retained

        if verbose:
            print(
                f"Stage {stage}: "
                f"Peak retained activations = {peak_retained}"
            )

    return peak_activations


if __name__ == "__main__":
    from src.schedulers.pipeline_simulator import PipelineSimulator

    sim = PipelineSimulator(
        num_stages=4,
        num_microbatches=8,
    )

    gpipe = sim.run_gpipe()
    onef1b = sim.run_1f1b()

    print("\n--- GPipe ---")
    analyze_activation_memory(gpipe, 4)

    print("\n--- 1F1B ---")
    analyze_activation_memory(onef1b, 4)

