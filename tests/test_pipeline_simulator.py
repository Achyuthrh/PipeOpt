import unittest

from src.schedulers.pipeline_simulator import PipelineSimulator


class TestPipelineSimulator(unittest.TestCase):

    def test_multiple_configurations(self):
        for stages in [1, 2, 4, 8]:
            for microbatches in [1, 2, 3, 4, 8, 16]:
                for schedule in ["GPipe", "1F1B"]:
                    with self.subTest(
                        stages=stages,
                        microbatches=microbatches,
                        schedule=schedule,
                    ):
                        sim = PipelineSimulator(
                            num_stages=stages,
                            num_microbatches=microbatches,
                            forward_times=[
                                1.0 + 0.2 * i for i in range(stages)
                            ],
                            backward_times=[
                                1.0 + 0.2 * i for i in range(stages)
                            ],
                            communication_time=0.1,
                        )

                        if schedule == "GPipe":
                            result = sim.run_gpipe()
                        else:
                            result = sim.run_1f1b()

                        self.assertEqual(
                            len(result["tasks"]),
                            2 * stages * microbatches,
                        )
                        self.assertTrue(sim.validate_schedule())

    def test_detects_corrupted_schedule(self):
        sim = PipelineSimulator(
            num_stages=4,
            num_microbatches=8,
            communication_time=0.1,
        )

        sim.run_1f1b()

        self.assertTrue(sim.validate_schedule())

        task = next(
            t for t in sim.tasks
            if t.stage == 1 and t.direction == "forward"
        )

        task.start = 0.0

        self.assertFalse(sim.validate_schedule())


if __name__ == "__main__":
    unittest.main(verbosity=2)
