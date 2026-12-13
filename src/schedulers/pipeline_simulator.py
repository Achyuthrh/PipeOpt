from dataclasses import dataclass
from typing import List


@dataclass
class Task:
    microbatch: int
    stage: int
    direction: str
    start: float
    end: float


class PipelineSimulator:
    """
    Discrete-event simulator for GPipe and simplified 1F1B.
    Simulates multiple stages; it does not execute across multiple GPUs.
    """

    def __init__(
        self,
        num_stages: int,
        num_microbatches: int,
        forward_times=None,
        backward_times=None,
        communication_time: float = 0.0,
    ):
        if num_stages < 1 or num_microbatches < 1:
            raise ValueError("Stages and microbatches must be positive")

        if communication_time < 0:
            raise ValueError("Communication time cannot be negative")

        self.P = num_stages
        self.M = num_microbatches
        self.communication_time = communication_time

        self.forward_times = (
            list(forward_times)
            if forward_times is not None
            else [1.0] * self.P
        )
        self.backward_times = (
            list(backward_times)
            if backward_times is not None
            else [1.0] * self.P
        )

        if len(self.forward_times) != self.P:
            raise ValueError("forward_times must match num_stages")
        if len(self.backward_times) != self.P:
            raise ValueError("backward_times must match num_stages")
        if any(t <= 0 for t in self.forward_times):
            raise ValueError("Forward times must be positive")
        if any(t <= 0 for t in self.backward_times):
            raise ValueError("Backward times must be positive")

        self.tasks: List[Task] = []

    def _build_gpipe_sequences(self):
        sequences = []
        for stage in range(self.P):
            operations = []
            for mb in range(self.M):
                operations.append((mb, "forward"))
            for mb in range(self.M):
                operations.append((mb, "backward"))
            sequences.append(operations)
        return sequences

    def _build_1f1b_sequences(self):
        sequences = []
        for stage in range(self.P):
            operations = []
            warmup = min(self.P - stage - 1, self.M)

            for mb in range(warmup):
                operations.append((mb, "forward"))

            for i in range(self.M - warmup):
                operations.append((warmup + i, "forward"))
                operations.append((i, "backward"))

            for mb in range(self.M - warmup, self.M):
                operations.append((mb, "backward"))

            sequences.append(operations)
        return sequences

    def _execute_schedule(self, sequences, schedule_name):
        self.tasks = []
        stage_available = [0.0] * self.P
        stage_position = [0] * self.P
        forward_finish = {}
        backward_finish = {}

        total_operations = sum(len(seq) for seq in sequences)
        completed_operations = 0

        while completed_operations < total_operations:
            candidates = []

            for stage in range(self.P):
                position = stage_position[stage]
                if position >= len(sequences[stage]):
                    continue

                mb, direction = sequences[stage][position]
                dependencies = []

                if direction == "forward":
                    if stage > 0:
                        key = (mb, stage - 1)
                        if key not in forward_finish:
                            continue
                        dependencies.append(
                            forward_finish[key] + self.communication_time
                        )
                    duration = self.forward_times[stage]

                else:
                    forward_key = (mb, stage)
                    if forward_key not in forward_finish:
                        continue
                    dependencies.append(forward_finish[forward_key])

                    if stage < self.P - 1:
                        backward_key = (mb, stage + 1)
                        if backward_key not in backward_finish:
                            continue
                        dependencies.append(
                            backward_finish[backward_key]
                            + self.communication_time
                        )

                    duration = self.backward_times[stage]

                dependency_finish = max(dependencies, default=0.0)
                start = max(stage_available[stage], dependency_finish)
                candidates.append((start, stage, mb, direction, duration))

            if not candidates:
                raise RuntimeError(
                    "Scheduler deadlock: no operation is ready. "
                    "Check the scheduling dependencies."
                )

            candidates.sort(key=lambda item: (item[0], item[1]))
            start, stage, mb, direction, duration = candidates[0]
            end = start + duration

            self.tasks.append(
                Task(mb, stage, direction, start, end)
            )
            stage_available[stage] = end

            if direction == "forward":
                forward_finish[(mb, stage)] = end
            else:
                backward_finish[(mb, stage)] = end

            stage_position[stage] += 1
            completed_operations += 1

        return self.metrics(schedule_name)

    def run_gpipe(self):
        return self._execute_schedule(
            self._build_gpipe_sequences(), "GPipe"
        )

    def run_1f1b(self):
        return self._execute_schedule(
            self._build_1f1b_sequences(), "1F1B"
        )

    def validate_schedule(self):
        eps = 1e-9

        expected = {
            (mb, stage, direction)
            for mb in range(self.M)
            for stage in range(self.P)
            for direction in ("forward", "backward")
        }

        task_map = {}

        for task in self.tasks:
            if not (0 <= task.microbatch < self.M):
                return False

            if not (0 <= task.stage < self.P):
                return False

            if task.direction not in ("forward", "backward"):
                return False

            if task.start < -eps or task.end <= task.start:
                return False

            key = (task.microbatch, task.stage, task.direction)

            if key in task_map:
                return False

            task_map[key] = task

        if set(task_map.keys()) != expected:
            return False

        for stage in range(self.P):
            stage_tasks = sorted(
                [t for t in self.tasks if t.stage == stage],
                key=lambda t: t.start,
            )

            for previous, current in zip(stage_tasks, stage_tasks[1:]):
                if current.start < previous.end - eps:
                    return False

        for mb in range(self.M):
            for stage in range(self.P):
                forward = task_map[(mb, stage, "forward")]

                if stage > 0:
                    previous_forward = task_map[
                        (mb, stage - 1, "forward")
                    ]
                    required_start = (
                        previous_forward.end + self.communication_time
                    )

                    if forward.start < required_start - eps:
                        return False

        for mb in range(self.M):
            for stage in range(self.P):
                backward = task_map[(mb, stage, "backward")]
                forward = task_map[(mb, stage, "forward")]

                if backward.start < forward.end - eps:
                    return False

                if stage < self.P - 1:
                    next_backward = task_map[
                        (mb, stage + 1, "backward")
                    ]
                    required_start = (
                        next_backward.end + self.communication_time
                    )

                    if backward.start < required_start - eps:
                        return False

        return True

    def metrics(self, schedule_name="Pipeline"):
        if not self.tasks:
            return {
                "schedule": schedule_name,
                "tasks": [],
                "makespan": 0.0,
                "compute_time": 0.0,
                "total_compute_time": 0.0,
                "utilization_percent": 0.0,
                "idle_time": 0.0,
            }

        makespan = max(task.end for task in self.tasks)

        compute_time = sum(
            task.end - task.start
            for task in self.tasks
        )

        total_capacity = self.P * makespan

        utilization = (
            100.0 * compute_time / total_capacity
            if total_capacity else 0.0
        )

        idle_time = total_capacity - compute_time

        return {
            "schedule": schedule_name,
            "tasks": self.tasks,
            "makespan": makespan,
            "compute_time": compute_time,
            "total_compute_time": compute_time,
            "utilization_percent": utilization,
            "idle_time": idle_time,
        }

    def print_results(self, results):
        print(f"Schedule: {results['schedule']}")
        print(f"Makespan: {results['makespan']:.2f}")
        print(f"Compute time: {results['compute_time']:.2f}")
        print(
            f"Utilization: {results['utilization_percent']:.2f}%"
        )
        print(f"Idle time: {results['idle_time']:.2f}")
