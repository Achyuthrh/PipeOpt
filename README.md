# PipeOpt — An Adaptive Microbatch and Pipeline Scheduling Framework

**PGC Course Project | Project No. 20 | Team 8**  

**KLE Technological University**

PipeOpt is a research-oriented framework for exploring pipeline-parallel scheduling, microbatch optimization, memory-aware configuration selection, and training performance.

The project combines a pipeline scheduling simulator with empirical single-GPU microbatch benchmarks and a hardware-aware optimizer.

---

## 1. Team Members

| Name | Role |
|---|---|
| Chirag Salecha | Team Member |
| Achyuth R H | Team Member |
| Adarsh M R | Team Member |

## 2. Project Objectives

The main objectives of PipeOpt are:

- Study pipeline-parallel scheduling strategies.
- Simulate GPipe and simplified non-interleaved 1F1B schedules.
- Analyze pipeline bubbles, idle time, and stage utilization.
- Study activation-memory requirements under different schedules.
- Evaluate different microbatch sizes experimentally.
- Select high-throughput microbatch configurations under user-defined memory budgets.
- Compare simulated scheduling behavior with empirical GPU benchmark results.

## 3. Key Features

### Pipeline Scheduling Simulator

The simulator models pipeline execution across multiple stages and microbatches.

Supported scheduling strategies:

- GPipe
- Simplified non-interleaved 1F1B

It calculates:

- Pipeline makespan
- Total compute time
- GPU-stage utilization
- Idle time
- Scheduling validity
- Communication-delay effects

### Memory Analysis

The memory analysis module estimates retained activations under different scheduling strategies.

For a four-stage pipeline with eight microbatches, the simulator reports:

| Schedule | Stage 0 | Stage 1 | Stage 2 | Stage 3 |
|---|---:|---:|---:|---:|
| GPipe | 8 | 8 | 8 | 8 |
| Simplified 1F1B | 4 | 3 | 2 | 1 |

These values represent simulated peak retained activation counts per stage, not measured GPU memory.

### Microbatch Optimization

PipeOpt includes a simulated microbatch optimizer that evaluates candidate configurations under a modeled memory budget.

It also includes a hardware-aware optimizer that uses measured benchmark data to select the highest-throughput tested microbatch configuration satisfying a memory constraint.

### Benchmarking and Visualization

The project includes experiments for:

- Communication overhead
- Stage imbalance
- Memory-budget sensitivity
- Scheduling comparisons
- GPU microbatch throughput
- GPU memory usage

---

## 4. System Architecture

```text
                    PipeOpt Framework
                           |
          +----------------+----------------+
          |                |                |
          v                v                v
   Pipeline Simulator  Memory Analysis  GPU Benchmarking
          |                |                |
          v                v                v
    GPipe / 1F1B      Activation Model   Microbatch Tests
          |                |                |
          +----------------+----------------+
                           |
                           v
                 Microbatch Optimization
                           |
                           v
                 Performance Evaluation
                           |
                           v
                 Results and Visualizations
```

## 5. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| Deep learning framework | PyTorch |
| GPU acceleration | CUDA |
| Numerical computing | NumPy (indirectly, through Pandas and Matplotlib) |
| Data processing | Pandas |
| Visualization | Matplotlib |
| Testing | Python unittest |
| Version control | Git |

## 6. Project Structure

```text
PipeOpt/
├── docs/                      Experiment write-ups (RTX 3050 and RTX 5060 Ti)
├── results/
│   ├── simulation/            Simulator outputs and graphs (not hardware measurements)
│   ├── rtx3050/               Measured, RTX 3050 Laptop GPU
│   └── rtx5060ti/             Measured, RTX 5060 Ti
├── src/
│   ├── models/sequential.py   Single-device training baseline
│   ├── schedulers/            Simulator, activation analysis, simulated optimizer
│   ├── benchmarks/            Simulation experiments, GPU benchmarks, hardware optimizers
│   └── visualization/         Timeline and benchmark plots
├── tests/test_pipeline_simulator.py
├── requirements.txt
└── README.md
```

## 7. Experimental Results

### 7.1 Pipeline Scheduling Simulation

For a balanced four-stage pipeline with eight microbatches and equal unit forward/backward execution times:

| Metric | Result |
|---|---:|
| Makespan | 22.00 |
| Total compute time | 64.00 |
| Stage utilization | 72.73% |
| Total idle time | 24.00 |

For four stages and eight microbatches with stage times `[1.0, 1.5, 2.0, 1.0]` (forward and backward) and communication delay 0.1:

| Schedule | Makespan |
|---|---:|
| GPipe | 39.60 |
| Simplified 1F1B | 37.80 |

In this particular simulated scenario, simplified 1F1B achieved a 4.55% lower makespan.

In the balanced, zero-delay case both schedules have the same makespan (22.00); they differ there in retained activations.

These are simulator results, not measurements from distributed GPU hardware.

### 7.2 RTX 5060 Ti Microbatch Benchmark

**Hardware:** NVIDIA GeForce RTX 5060 Ti (16 GB)

**Model:** MLP with architecture 512 → 1024 → 1024 → 10.

**Experiment configuration:**

- Synthetic dataset: 8,192 samples
- Effective batch size: 128
- Training epochs: 3
- Optimizer: Adam
- Five repeated trials per microbatch configuration
- Gradient accumulation enabled

| Microbatch size | Mean throughput (samples/s) | Mean peak allocated memory (MB) |
|---:|---:|---:|
| 16 | 17,339.79 | 76.76 |
| 32 | 31,002.09 | 76.95 |
| 64 | 56,268.36 | 77.32 |
| 128 | **99,740.36** | **73.07** |

Microbatch size 128 achieved the highest mean throughput in this particular workload, approximately 5.75 times the throughput of microbatch size 16.

Peak memory refers to PyTorch allocated memory, not total GPU memory usage.

### 7.3 RTX 5060 Ti Hardware-Aware Optimizer

The optimizer selects the highest-throughput measured configuration that satisfies a user-defined memory budget.

| Memory budget | Feasible configurations | Selected microbatch |
|---:|---|---:|
| 80 MB | 16, 32, 64, 128 | 128 |
| 73.1 MB | 128 | 128 |
| 73 MB | None | None |

The optimizer uses maximum observed peak allocated memory across the five trials for each configuration.

### 7.4 RTX 3050 Experiment

An earlier benchmark was performed on an NVIDIA GeForce RTX 3050 Laptop GPU (6 GB).

| Microbatch size | Mean throughput (samples/s) |
|---:|---:|
| 16 | 7,762.59 |
| 32 | 12,999.73 |
| 64 | 23,122.13 |
| 128 | 34,166.69 |

Details: [benchmark](docs/gpu_microbatch_experiment.md), [optimizer](docs/hardware_optimizer_experiment.md). RTX 5060 Ti details: [benchmark](docs/rtx5060ti_microbatch_experiment.md), [optimizer](docs/rtx5060ti_optimizer_experiment.md).

---

## 8. Installation and Setup

### Prerequisites

- Python 3.12
- Windows or Linux
- An NVIDIA GPU and compatible driver for the GPU benchmarks. The simulator, tests and hardware optimizers need no GPU.

### Steps

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd PipeOpt
```

Create and activate a virtual environment. On Windows (CMD):

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate
```

On Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install PyTorch with CUDA first, then the remaining dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements.txt
```

Verify the GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 9. Running the Project

Run all commands from the repository root.

### Tests (standard library only)

```bash
python -m unittest discover -s tests -v
```

### Simulation experiments (printed to the terminal)

```bash
python -m src.benchmarks.schedule_comparison
python -m src.benchmarks.communication_overhead
python -m src.benchmarks.stage_imbalance
python -m src.benchmarks.optimizer_scenario_comparison
python -m src.benchmarks.memory_budget_sweep
python -m src.schedulers.memory_analysis
python -m src.schedulers.memory_estimator
python -m src.schedulers.microbatch_optimizer
```

### Simulation graphs (overwrite files in `results/simulation/`)

```bash
python -m src.visualization.benchmark_plots
python -m src.visualization.timeline
```

### GPU benchmarks (CUDA required)

New measurements go to `results/local/`, which Git ignores, so recorded data is not overwritten. Use `--output-dir` to choose another folder.

```bash
python -m src.models.sequential
python -m src.benchmarks.gpu_microbatch_benchmark
python -m src.benchmarks.gpu_microbatch_repeated
python -m src.visualization.gpu_microbatch_plots
```

The last command plots `results/local/` by default; pass `--results-dir` to plot another folder.

### Hardware-aware optimizers (use the recorded CSV files)

RTX 5060 Ti (maximum observed peak memory across trials):

```bash
python -m src.benchmarks.hardware_microbatch_optimizer_rtx5060ti --memory-budget-mb 80
python -m src.benchmarks.hardware_microbatch_optimizer_rtx5060ti --memory-budget-mb 73.1
python -m src.benchmarks.hardware_microbatch_optimizer_rtx5060ti --memory-budget-mb 73
```

RTX 3050 (mean peak memory across trials):

```bash
python -m src.benchmarks.hardware_microbatch_optimizer --memory-budget-mb 52
```

## 10. Theoretical Background

A simplified forward-only balanced pipeline model can estimate the bubble fraction as:

$$
\text{Bubble Fraction} = \frac{P-1}{M+P-1}
$$

Where:

- $P$ = number of pipeline stages
- $M$ = number of microbatches

This is a simplified theoretical model and should not be interpreted as the exact bubble formula for every training schedule, particularly schedules involving backward passes and unequal stage execution times.

---

## 11. Limitations

- Pipeline execution is currently evaluated using a simulator.
- GPU benchmarks use a single GPU.
- Actual distributed multi-GPU pipeline training has not yet been demonstrated.
- The empirical microbatch benchmark uses a relatively small synthetic MLP workload.
- Simulated memory estimates are not equivalent to measured physical GPU memory.
- Performance results depend on hardware, workload, model architecture, and software configuration.
- Reported peak memory includes the synthetic dataset tensors, which are held on the GPU.
- The simulated optimizer's throughput is microbatches per time unit with fixed time per microbatch. It does not model splitting a fixed batch into smaller pieces, so it is not comparable with the GPU throughput figures.
- The hardware-aware optimizers only choose among measured configurations.
- Simulated schedules and GPU measurements have not yet been directly compared with each other.

## 12. Future Work

- Implement actual distributed multi-GPU pipeline execution.
- Evaluate larger neural network architectures.
- Investigate more advanced scheduling strategies.
- Improve memory-aware microbatch selection.
- Compare simulated scheduling results with real distributed execution.
- Evaluate performance across different GPU configurations.

## 13. Project Conclusion

PipeOpt explores pipeline-parallel scheduling and microbatch optimization through simulation, memory analysis, empirical GPU benchmarking, and hardware-aware configuration selection.

The current implementation provides a foundation for studying pipeline scheduling behavior and evaluating microbatch performance under memory constraints.

Further development will focus on validating the scheduling and optimization strategies using actual distributed multi-GPU workloads.

---

**Project:** PipeOpt — An Adaptive Microbatch and Pipeline Scheduling Framework  

**Course:** PGC  

**Project No.:** 20  

**Team:** 8  

**Institution:** KLE Technological University
