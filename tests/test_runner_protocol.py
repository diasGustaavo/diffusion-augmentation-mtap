from __future__ import annotations

import random
import json
import hashlib
from types import SimpleNamespace
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from efficientnetv2b0_kfold_runner import (
    PipelineConfig,
    StopOnMinLRStagnation,
    apply_backbone_with_correct_mode,
    choose_interesting_cases,
    derive_fold_seed,
    derive_condition_audit,
    filter_gradcam_rights_allowlist,
    load_frozen_validation_evaluation,
    manifest_cell_matches_selection,
    save_prediction_audit,
    set_global_seed,
    run_pipeline,
)
from lineage_cv import sha256_file
from variant_protocol import RETIRED_VARIANT_IDS, VARIANT_SPECS


class RunnerProtocolTests(unittest.TestCase):
    def test_manifest_local_cell_id_matches_namespaced_selection_id(self) -> None:
        self.assertTrue(
            manifest_cell_matches_selection(
                "real_only", "architecture", "architecture__real_only"
            )
        )
        self.assertTrue(
            manifest_cell_matches_selection(
                "architecture__real_only", "architecture", "architecture__real_only"
            )
        )
        self.assertFalse(
            manifest_cell_matches_selection(
                "real_only", "generalist", "architecture__real_only"
            )
        )

    def test_variant_ids_are_canonical_and_f_is_retired(self) -> None:
        self.assertEqual(
            [item["variant_name"] for item in VARIANT_SPECS],
            ["Variant_A", "Variant_B", "Variant_C", "Variant_D", "Variant_E", "Variant_G", "Variant_H"],
        )
        self.assertEqual(VARIANT_SPECS[-2]["dense_units"], [64])
        self.assertEqual(VARIANT_SPECS[-2]["dropout_rate"], 0.0)
        self.assertEqual(VARIANT_SPECS[-1]["dense_units"], [64])
        self.assertEqual(VARIANT_SPECS[-1]["dropout_rate"], 0.2)
        self.assertIn("Variant_F", RETIRED_VARIANT_IDS)
        self.assertTrue(
            all("methodology_label" not in item and "results_label" not in item for item in VARIANT_SPECS)
        )

    def test_test_evaluation_is_off_by_default_and_requires_frozen_selection(self) -> None:
        self.assertFalse(PipelineConfig("dataset", "output").evaluate_test)
        with self.assertRaisesRegex(ValueError, "global-head-selection"):
            run_pipeline(PipelineConfig("dataset", "output", evaluate_test=True))

    def test_backbone_training_mode_is_not_hard_coded_for_trainable_model(self) -> None:
        class FakeBackbone:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def __call__(self, inputs, **kwargs):
                self.calls.append(kwargs)
                return inputs

        trainable = FakeBackbone()
        apply_backbone_with_correct_mode(trainable, "x", freeze_base=False)
        self.assertEqual(trainable.calls, [{}])

        frozen = FakeBackbone()
        apply_backbone_with_correct_mode(frozen, "x", freeze_base=True)
        self.assertEqual(frozen.calls, [{"training": False}])

    def test_fold_seed_is_independent_of_preceding_fold_history(self) -> None:
        base_seed = 42
        target_fold = 4
        set_global_seed(derive_fold_seed(base_seed, target_fold))
        direct = (random.random(), np.random.random())

        for fold in range(1, target_fold):
            set_global_seed(derive_fold_seed(base_seed, fold))
            random.random()
            np.random.random(100)
        set_global_seed(derive_fold_seed(base_seed, target_fold))
        after_prior_folds = (random.random(), np.random.random())
        self.assertEqual(direct, after_prior_folds)
        self.assertEqual(derive_fold_seed(base_seed, target_fold), base_seed)
        self.assertEqual(PipelineConfig("dataset", "output").partial_fold_resume_policy, "restart_fold")

    def test_prediction_audit_persists_per_image_and_per_fold_probabilities(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            records = pd.DataFrame(
                {
                    "path": ["/data/a.jpg", "/data/b.jpg"],
                    "source_id": ["a", "b"],
                }
            )
            fold_probabilities = [
                np.array([[0.8, 0.2], [0.4, 0.6]], dtype=float),
                np.array([[0.6, 0.4], [0.2, 0.8]], dtype=float),
            ]
            mean_probabilities = np.mean(fold_probabilities, axis=0)
            audit = save_prediction_audit(
                records=records,
                y_true=np.array([0, 1]),
                y_pred=np.array([0, 1]),
                mean_probabilities=mean_probabilities,
                probabilities_per_fold=fold_probabilities,
                class_names=["class_a", "class_b"],
                split_name="val",
                output_dir=output_dir,
            )
            csv_path = Path(audit["csv_path"])
            npz_path = Path(audit["npz_path"])
            frame = pd.read_csv(csv_path)
            arrays = np.load(npz_path)
            self.assertEqual(len(frame), 2)
            self.assertIn("fold_02_probability_class_001", frame.columns)
            self.assertEqual(arrays["fold_probabilities"].shape, (2, 2, 2))
            self.assertEqual(audit["csv_sha256"], sha256_file(csv_path))
            self.assertEqual(audit["npz_sha256"], sha256_file(npz_path))

    def test_gradcam_case_quota_is_two_errors_two_correct_then_fallback(self) -> None:
        records = pd.DataFrame(
            {
                "source_id": ["e1", "e2", "e3", "c1", "c2", "c3"],
                "label": [0, 0, 0, 1, 1, 1],
            }
        )
        predictions = np.array([1, 1, 1, 1, 1, 1])
        probabilities = np.array(
            [[0.01, 0.99], [0.02, 0.98], [0.03, 0.97], [0.04, 0.96], [0.05, 0.95], [0.06, 0.94]]
        )
        selected = choose_interesting_cases(records, probabilities, predictions, 4)
        self.assertEqual(selected["source_id"].tolist(), ["e1", "e2", "c1", "c2"])
        self.assertEqual(
            selected["selection_reason"].tolist(),
            [
                "highest_confidence_error",
                "highest_confidence_error",
                "highest_confidence_correct",
                "highest_confidence_correct",
            ],
        )

    def test_gradcam_rights_filter_is_hash_bound_and_mask_aligned(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images = []
            for index in range(3):
                image_path = root / f"image_{index}.jpg"
                image_path.write_bytes(f"image-{index}".encode())
                images.append(image_path)
            evidence_path = root / "manual_rights_evidence.txt"
            evidence_path.write_text("Reviewed publication authorization", encoding="utf-8")
            evidence_sha = sha256_file(evidence_path)
            records = pd.DataFrame(
                {
                    "source_id": ["s2", "s1", "s3"],
                    "path": [str(path) for path in images],
                    "label": [0, 1, 0],
                }
            )

            def entry(source_id: str, image_path: Path) -> dict[str, object]:
                return {
                    "source_id": source_id,
                    "image_sha256": sha256_file(image_path),
                    "rights_basis": "written_permission",
                    "rights_evidence_path": str(evidence_path),
                    "rights_evidence_sha256": evidence_sha,
                    "human_verified_by": "test-reviewer",
                    "human_verified_at_utc": "2026-08-25T12:00:00.123456Z",
                    "authorized_for_publication": True,
                }

            def declaration(entries: list[dict[str, object]]) -> dict[str, str]:
                manifest_path = root / "rights.json"
                manifest_path.write_text(
                    json.dumps({"schema_version": 1, "dataset_id": "tiny", "entries": entries}),
                    encoding="utf-8",
                )
                return {"path": str(manifest_path), "sha256": sha256_file(manifest_path)}

            eligible, mask, audit = filter_gradcam_rights_allowlist(
                records,
                declaration([entry("s2", images[0]), entry("s3", images[2])]),
                "tiny",
            )
            self.assertEqual(mask.tolist(), [True, False, True])
            self.assertEqual(eligible["source_id"].tolist(), ["s2", "s3"])
            self.assertEqual(audit["eligible_source_ids"], ["s2", "s3"])
            self.assertEqual(audit["excluded_source_ids"], ["s1"])

            bad_hash = entry("s2", images[0])
            bad_hash["image_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "validation failed"):
                filter_gradcam_rights_allowlist(records, declaration([bad_hash]), "tiny")
            for field, invalid_value in (
                ("rights_evidence_sha256", "0" * 64),
                ("authorized_for_publication", False),
                ("rights_basis", ""),
            ):
                with self.subTest(field=field):
                    invalid_entry = entry("s2", images[0])
                    invalid_entry[field] = invalid_value
                    with self.assertRaisesRegex(ValueError, "validation failed"):
                        filter_gradcam_rights_allowlist(
                            records, declaration([invalid_entry]), "tiny"
                        )
            for invalid_timestamp in (
                "not-a-timestampZ",
                "2026-08-25T12:00:00",
                "2026-08-25T09:00:00-03:00",
                "2026-08-25T12:00:00+00:00",
                "2026-02-30T12:00:00Z",
                "2026-08-25T12:00:00.1234567Z",
            ):
                with self.subTest(timestamp=invalid_timestamp):
                    invalid_entry = entry("s2", images[0])
                    invalid_entry["human_verified_at_utc"] = invalid_timestamp
                    with self.assertRaisesRegex(ValueError, "validation failed"):
                        filter_gradcam_rights_allowlist(
                            records, declaration([invalid_entry]), "tiny"
                        )
            invalid_manifest_declaration = declaration([entry("s2", images[0])])
            invalid_manifest_declaration["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "missing or hash-mismatched"):
                filter_gradcam_rights_allowlist(
                    records, invalid_manifest_declaration, "tiny"
                )
            with self.assertRaisesRegex(ValueError, "duplicate/non-test"):
                filter_gradcam_rights_allowlist(
                    records,
                    declaration([entry("not-test", images[0])]),
                    "tiny",
                )
            with self.assertRaisesRegex(ValueError, "duplicate/non-test"):
                filter_gradcam_rights_allowlist(
                    records,
                    declaration([entry("s2", images[0]), entry("s2", images[0])]),
                    "tiny",
                )
            empty, empty_mask, empty_audit = filter_gradcam_rights_allowlist(
                records, declaration([]), "tiny"
            )
            self.assertTrue(empty.empty)
            self.assertFalse(empty_mask.any())
            self.assertEqual(empty_audit["excluded_source_ids"], ["s1", "s2", "s3"])

    def test_test_stage_reuses_frozen_validation_predictions_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            csv_path = root / "predictions_val.csv"
            npz_path = root / "predictions_val.npz"
            csv_path.write_text("frozen-csv", encoding="utf-8")
            npz_path.write_bytes(b"frozen-npz")
            prediction_audit = {
                "csv_path": str(csv_path),
                "csv_sha256": sha256_file(csv_path),
                "npz_path": str(npz_path),
                "npz_sha256": sha256_file(npz_path),
                "class_index_to_name": {"0": "class_a", "1": "class_b"},
            }
            source_path = root / "artifacts_summary.json"
            source_path.write_text(
                json.dumps(
                    {
                        "config": {"evaluate_test": False},
                        "class_names": ["class_a", "class_b"],
                        "validation_metrics": {"available": True, "accuracy": 0.5, "macro_f1": 0.5},
                        "saved_files": {"validation_predictions": prediction_audit},
                    }
                ),
                encoding="utf-8",
            )
            selection_audit = {
                "validation_only_artifact_path": str(source_path),
                "validation_only_artifact_sha256": sha256_file(source_path),
                "validation_predictions_csv_sha256": sha256_file(csv_path),
                "validation_predictions_npz_sha256": sha256_file(npz_path),
            }
            before = (csv_path.read_bytes(), npz_path.read_bytes())
            result = load_frozen_validation_evaluation(
                selection_audit, ["class_a", "class_b"]
            )
            self.assertTrue(result["reused_frozen_selection_evidence"])
            self.assertEqual(before, (csv_path.read_bytes(), npz_path.read_bytes()))
            csv_path.write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                load_frozen_validation_evaluation(selection_audit, ["class_a", "class_b"])

    def test_materialized_control_is_50_50_only_when_global_totals_are_equal(self) -> None:
        def records_with_counts(synthetic_counts: tuple[int, int]) -> tuple[pd.DataFrame, dict[str, object]]:
            rows: list[dict[str, object]] = []
            runs: dict[str, object] = {}
            for source_index, synthetic_count in enumerate(synthetic_counts):
                source_id = f"train:s{source_index}"
                rows.append({"split": "train", "role": "real", "source_id": source_id, "generation_id": None})
                for index in range(synthetic_count):
                    generation_id = f"g:{source_index}:{index}"
                    rows.append({"split": "train", "role": "synthetic", "source_id": source_id, "generation_id": generation_id})
                    runs[generation_id] = SimpleNamespace(adapter_condition="lora", pool_ratio="10:1")
                for index in range(5 - synthetic_count):
                    rows.append({"split": "train", "role": "traditional", "source_id": source_id, "generation_id": None})
            return pd.DataFrame(rows), runs

        balanced_records, balanced_runs = records_with_counts((2, 3))
        balanced = derive_condition_audit(balanced_records, balanced_runs, "none")
        self.assertEqual(balanced["control_condition"], "materialized_50_50")
        self.assertEqual(balanced["materialized_synthetic_fraction"], 0.5)

        unbalanced_records, unbalanced_runs = records_with_counts((3, 3))
        unbalanced = derive_condition_audit(unbalanced_records, unbalanced_runs, "none")
        self.assertEqual(unbalanced["control_condition"], "materialized_mixed_non_50_50")
        self.assertEqual(unbalanced["materialized_synthetic_fraction"], 0.6)

    def test_minimum_lr_stagnation_stop_matches_canonical_historical_semantics(self) -> None:
        model = SimpleNamespace(
            optimizer=SimpleNamespace(learning_rate=tf.Variable(1e-5, dtype=tf.float32)),
            stop_training=False,
        )
        callback = StopOnMinLRStagnation(
            monitor="val_loss", min_lr=1e-6, min_delta=1e-4, patience=15
        )
        callback.set_model(model)
        callback.on_train_begin()
        callback.on_epoch_end(0, {"val_loss": 1.0})
        for epoch in range(1, 20):
            callback.on_epoch_end(epoch, {"val_loss": 1.0})
        self.assertFalse(model.stop_training)
        self.assertEqual(callback.stagnant_epochs, 0)

        model.optimizer.learning_rate.assign(1e-6)
        for epoch in range(20, 34):
            callback.on_epoch_end(epoch, {"val_loss": 1.0})
            self.assertFalse(model.stop_training)
        callback.on_epoch_end(34, {"val_loss": 1.0})
        self.assertTrue(model.stop_training)

        model.stop_training = False
        callback.on_epoch_end(35, {"val_loss": 0.9998})
        self.assertEqual(callback.stagnant_epochs, 0)
        self.assertFalse(model.stop_training)


if __name__ == "__main__":
    unittest.main()
