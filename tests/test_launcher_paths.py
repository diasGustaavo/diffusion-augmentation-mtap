from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import run_all_experiments_supervisor as supervisor
import run_rerun_queue as queue


class LauncherPathTests(unittest.TestCase):
    def test_supervisor_uses_repository_entrypoint_not_data_workspace(self) -> None:
        args = SimpleNamespace(
            experiment_specs_path="",
            output_suffix="",
            summary_name="",
            use_imagenet_weights=False,
            unfreeze_base=True,
            batch_size=32,
            epochs=300,
            learning_rate=3e-4,
            early_stopping_patience=50,
            optimizer_name="adamw",
            momentum=0.9,
            weight_decay=1e-4,
            reduce_lr_patience=15,
            reduce_lr_min_lr=1e-6,
            no_resume_training=False,
            smoke_test=False,
            defer_test_evaluation=True,
            selection_plan="/tmp/frozen_plan.json",
            selection_campaign_id="campaign-v1",
            allow_legacy_ungrouped_cv=False,
            skip_real_source_hash_check=False,
            strict_generator_fold_isolation=False,
        )
        workspace = Path("/home/guga/masters")
        command = supervisor.build_child_command(args, workspace, "python")
        expected = Path(supervisor.__file__).resolve().parent / "run_all_experiments.py"
        self.assertEqual(Path(command[1]), expected)
        self.assertNotEqual(Path(command[1]), workspace / "run_all_experiments.py")

    def test_queue_uses_repository_supervisor_not_data_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            command = queue.build_supervisor_command(
                workspace,
                "python",
                queue.QUEUE_ITEMS[0],
                cpu_only=False,
                defer_test_evaluation=True,
                selection_plan_path="/tmp/frozen_plan.json",
                selection_campaign_id="campaign-v1",
            )
            expected = Path(queue.__file__).resolve().parent / "run_all_experiments_supervisor.py"
            self.assertEqual(Path(command[1]), expected)
            self.assertNotEqual(Path(command[1]), workspace / "run_all_experiments_supervisor.py")


if __name__ == "__main__":
    unittest.main()
