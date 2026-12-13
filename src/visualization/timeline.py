from pathlib import Path

import matplotlib.pyplot as plt
from src.schedulers.pipeline_simulator import PipelineSimulator


def plot_schedule(ax, results, title):
    tasks = results["tasks"]

    for task in tasks:
        color = "royalblue" if task.direction == "forward" else "darkorange"

        ax.barh(
            task.stage,
            task.end - task.start,
            left=task.start,
            height=0.6,
            color=color,
            edgecolor="black",
        )

        ax.text(
            (task.start + task.end) / 2,
            task.stage,
            f"{task.direction[0].upper()}{task.microbatch}",
            ha="center",
            va="center",
            fontsize=7,
        )

    ax.set_title(title)
    ax.set_xlabel("Simulation time")
    ax.set_ylabel("Pipeline stage")
    ax.set_yticks(range(4))
    ax.set_yticklabels([f"Stage {i}" for i in range(4)])
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.4)


sim = PipelineSimulator(
    num_stages=4,
    num_microbatches=8,
)

gpipe = sim.run_gpipe()
onef1b = sim.run_1f1b()

fig, axes = plt.subplots(2, 1, figsize=(14, 9))

plot_schedule(axes[0], gpipe, "GPipe Pipeline Schedule")
plot_schedule(axes[1], onef1b, "1F1B Pipeline Schedule")

plt.tight_layout()

Path("results/simulation").mkdir(parents=True, exist_ok=True)
plt.savefig(
    "results/simulation/pipeline_schedule_comparison.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()

print("Timeline chart saved successfully.")
