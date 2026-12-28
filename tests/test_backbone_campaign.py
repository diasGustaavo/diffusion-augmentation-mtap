import json
import tempfile
import unittest
import signal
from pathlib import Path
from unittest.mock import patch

import numpy as np

from backbone_training import (Warmup, atomic_predictions, validate_probabilities,
                               verified_completed, load_job, run_fold_process, run)
from backbone_runtime_revision import validate_runtime
from scripts.run_backbone_campaign import immutable_plan, verified_job_result
from lineage_cv import sha256_file


class CampaignSafetyTests(unittest.TestCase):
    def test_isolation_reuses_completed_folds_and_launches_remaining_separately(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            job = {"id": "example", "fold_count": 5, "output_dir": str(output),
                   "physical_volume": str(output)}
            args = SimpleNamespace(plan=str(output / "plan.json"), job_id="example",
                                   fold=None, isolate_folds=True)
            def completed(path, fingerprint):
                return {"status": "completed"} if path.name in {"fold_1", "fold_2"} else None
            with patch("backbone_training.load_job", return_value=({}, job)), \
                 patch("backbone_training.Path.is_mount", return_value=True), \
                 patch("backbone_training.sha256_file", return_value="plan"), \
                 patch("backbone_training.digest", return_value="fp"), \
                 patch("backbone_training.legacy.load_json", return_value={
                     "fingerprint": "fp", "lineage_fingerprint": "lineage"}), \
                 patch("backbone_training.verified_completed", side_effect=completed), \
                 patch("backbone_training.run_fold_process") as worker, \
                 patch("backbone_training.train_locked", return_value="ensemble") as aggregate:
                self.assertEqual(run(args), "ensemble")
            self.assertEqual([call.args[0][-1] for call in worker.call_args_list], ["3", "4", "5"])
            aggregate.assert_called_once()

    def test_fold_process_success_is_reaped(self):
        from unittest.mock import Mock
        child = Mock()
        child.wait.return_value = 0
        child.poll.return_value = 0
        with patch("backbone_training.subprocess.Popen", return_value=child):
            run_fold_process(["worker", "--fold", "3"])
        child.wait.assert_called_once()
        child.kill.assert_not_called()

    def test_fold_process_failure_propagates(self):
        from unittest.mock import Mock
        child = Mock()
        child.wait.return_value = 1
        child.poll.return_value = 1
        with patch("backbone_training.subprocess.Popen", return_value=child):
            with self.assertRaises(SystemExit) as stopped:
                run_fold_process(["worker"])
        self.assertEqual(stopped.exception.code, 1)

    def test_signal_terminates_and_reaps_fold_worker(self):
        from unittest.mock import Mock
        child = Mock()
        child.poll.return_value = 0
        original = signal.getsignal(signal.SIGTERM)
        def interrupt_wait(*args, **kwargs):
            if not kwargs:
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            return 0
        child.wait.side_effect = interrupt_wait
        with patch("backbone_training.subprocess.Popen", return_value=child):
            with self.assertRaises(SystemExit) as stopped:
                run_fold_process(["worker"])
        self.assertEqual(stopped.exception.code, 130)
        child.terminate.assert_called_once()
        self.assertEqual(signal.getsignal(signal.SIGTERM), original)

    def test_operational_revision_preserves_scientific_plan_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            code = root / "backbone_training.py"
            archive = root / "original.py"
            code.write_text("new isolated execution")
            archive.write_text("old execution")
            plan = {"code_hashes": {code.name: sha256_file(archive)}}
            path = root / "plan.json"
            path.write_text(json.dumps(plan))
            revision = {"scientific_changes": False, "plan_hashes": [sha256_file(path)],
                        "changes": {code.name: {"original_sha256": sha256_file(archive),
                            "current_sha256": sha256_file(code), "archive_path": str(archive)}}}
            with self.assertRaises(ValueError):
                validate_runtime(path, plan, root)
            (root / "runtime_revision.json").write_text(json.dumps(revision))
            validate_runtime(path, plan, root)
            code.write_text("unapproved change")
            with self.assertRaises(ValueError):
                validate_runtime(path, plan, root)

    def test_predictions_roundtrip_and_probability_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.npz"
            values = np.array([[0.2, 0.8], [0.9, 0.1]], dtype=np.float32)
            validate_probabilities(values)
            atomic_predictions(path, values, [1, 0], ["first", "second"])
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["probabilities"], values)
                np.testing.assert_array_equal(saved["source_ids"], ["first", "second"])
            self.assertFalse(path.with_suffix(".tmp.npz").exists())
        for bad in (np.array([[0.2, 0.3]]), np.array([[np.nan, 1]]), np.array([[-0.1, 1.1]])):
            with self.assertRaises(ValueError):
                validate_probabilities(bad)

    def test_completed_fold_rejects_corruption_and_partial_certificate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = ("best_weights.h5", "history.json", "predictions_val.npz")
            for name in files:
                (root / name).write_bytes(b"expected")
            state = {"status": "completed", "fingerprint": "abc",
                     "artifact_hashes": {name: sha256_file(root / name) for name in files}}
            (root / "state.json").write_text(json.dumps(state))
            self.assertEqual(verified_completed(root, "abc"), state)
            (root / "history.json").write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                verified_completed(root, "abc")
            state["artifact_hashes"] = {}
            (root / "state.json").write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError, "certificate"):
                verified_completed(root, "abc")

    def test_partial_fold_is_not_accepted_as_completed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "state.json").write_text(json.dumps({"status": "interrupted", "fingerprint": "abc"}))
            self.assertIsNone(verified_completed(root, "abc"))
            with self.assertRaisesRegex(ValueError, "Stale"):
                verified_completed(root, "different")

    def test_frozen_plan_refuses_recipe_change(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            first = {"jobs": [{"epochs": 30}], "test_evaluation": False}
            immutable_plan(path, first)
            self.assertEqual(immutable_plan(path, first), first)
            with self.assertRaises(ValueError):
                immutable_plan(path, {"jobs": [{"epochs": 300}], "test_evaluation": False})

    def test_warmup_stops_overwriting_plateau_scheduler(self):
        import tensorflow as tf
        model = tf.keras.Sequential([tf.keras.Input((1,)), tf.keras.layers.Dense(1)])
        model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=3e-4), loss="mse")
        callback = Warmup(5)
        callback.set_model(model)
        callback.on_epoch_begin(0)
        self.assertAlmostEqual(float(model.optimizer.learning_rate.numpy()), 6e-5, places=8)
        callback.on_epoch_begin(4)
        self.assertAlmostEqual(float(model.optimizer.learning_rate.numpy()), 3e-4, places=8)
        model.optimizer.learning_rate.assign(1e-4)
        callback.on_epoch_begin(5)
        self.assertAlmostEqual(float(model.optimizer.learning_rate.numpy()), 1e-4, places=8)

    def test_test_gate_cannot_be_enabled_in_training_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            path.write_text(json.dumps({"phase": "definitive_training", "test_evaluation": True}))
            with self.assertRaisesRegex(ValueError, "gate"):
                load_job(path, "anything")


if __name__ == "__main__":
    unittest.main()
