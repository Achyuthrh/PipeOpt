

flowchart TD

&#x20;   A\["User Configuration<br/>Stages, Microbatches, Stage Times,<br/>Communication Delay, Memory Budget"]



&#x20;   A --> B\["PipeOpt Framework"]



&#x20;   B --> C\["Pipeline Scheduling Simulator"]

&#x20;   B --> D\["Memory Analysis"]

&#x20;   B --> E\["GPU Benchmarking"]



&#x20;   C --> F\["GPipe Scheduler"]

&#x20;   C --> G\["Simplified 1F1B Scheduler"]



&#x20;   F --> H\["Schedule Validation"]

&#x20;   G --> H



&#x20;   H --> I\["Performance Metrics<br/>Makespan, Utilization, Idle Time"]



&#x20;   D --> J\["Activation Memory Analysis"]

&#x20;   J --> K\["Memory Estimator"]



&#x20;   I --> L\["Microbatch Optimizer"]

&#x20;   K --> L



&#x20;   L --> M\["Selected Microbatch Configuration"]



&#x20;   E --> N\["Real Single-GPU Experiments"]

&#x20;   N --> O\["Throughput and GPU Memory Measurements"]



&#x20;   M --> P\["Results and Visualization"]

&#x20;   O --> P

&#x20;   I --> P

&#x20;   K --> P



&#x20;   P --> Q\["Graphs, CSV Files and Reports"]



