from __future__ import annotations

import json
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from select_global_head import (
    canonical_factor_matrix,
    canonical_paired_contrasts,
    current_classifier_code_fingerprint,
    derive_generation_pool_pairing_contract,
    select_global_heads,
    validate_test_selection_gate,
    validate_gradcam_rights_predeclaration,
)
from experiment_protocol import CANONICAL_PROTOCOL
from variant_protocol import VARIANT_SPECS_BY_NAME, head_parameter_count


EXPECTED_CONFIG = {
    **CANONICAL_PROTOCOL,
    "augmentation_mode": "none",
    "partial_fold_resume_policy": "restart_fold",
    "check_real_source_hashes": True,
    "strict_generator_fold_isolation": False,
}


def canonical_counts(heads: list[str], class_count: int = 2) -> dict[str, int]:
    return {
        head: head_parameter_count(VARIANT_SPECS_BY_NAME[head]["dense_units"], class_count)
        for head in heads
    }


class GlobalHeadSelectionTests(unittest.TestCase):
    def test_nonempty_rights_manifest_requires_human_hash_bound_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            evidence_path = root / "permission.txt"
            evidence_path.write_text("manual publication permission", encoding="utf-8")
            entry = {
                "source_id": "test:one",
                "image_sha256": "1" * 64,
                "rights_basis": "written_permission",
                "rights_evidence_path": str(evidence_path),
                "rights_evidence_sha256": hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
                "human_verified_by": "reviewer-name",
                "human_verified_at_utc": "2026-08-25T12:00:00Z",
                "authorized_for_publication": True,
            }
            valid_entry = dict(entry)
            rights_path = root / "rights.json"
            rights_path.write_text(
                json.dumps({"schema_version": 1, "dataset_id": "tiny", "entries": [entry]}),
                encoding="utf-8",
            )
            declaration = {
                "path": str(rights_path),
                "sha256": hashlib.sha256(rights_path.read_bytes()).hexdigest(),
            }
            self.assertEqual(
                validate_gradcam_rights_predeclaration(root / "plan.json", "tiny", declaration),
                declaration,
            )
            fractional_entry = {
                **valid_entry,
                "human_verified_at_utc": "2026-08-25T12:00:00.123456Z",
            }
            rights_path.write_text(
                json.dumps(
                    {"schema_version": 1, "dataset_id": "tiny", "entries": [fractional_entry]}
                ),
                encoding="utf-8",
            )
            fractional_declaration = {
                "path": str(rights_path),
                "sha256": hashlib.sha256(rights_path.read_bytes()).hexdigest(),
            }
            self.assertEqual(
                validate_gradcam_rights_predeclaration(
                    root / "plan.json", "tiny", fractional_declaration
                ),
                fractional_declaration,
            )
            entry["rights_evidence_sha256"] = "0" * 64
            rights_path.write_text(
                json.dumps({"schema_version": 1, "dataset_id": "tiny", "entries": [entry]}),
                encoding="utf-8",
            )
            bad_declaration = {"path": str(rights_path), "sha256": hashlib.sha256(rights_path.read_bytes()).hexdigest()}
            with self.assertRaisesRegex(ValueError, "invalid/duplicated"):
                validate_gradcam_rights_predeclaration(root / "plan.json", "tiny", bad_declaration)
            for field, invalid_value in (
                ("authorized_for_publication", False),
                ("rights_basis", ""),
            ):
                with self.subTest(field=field):
                    invalid_entry = {**valid_entry, field: invalid_value}
                    rights_path.write_text(
                        json.dumps(
                            {"schema_version": 1, "dataset_id": "tiny", "entries": [invalid_entry]}
                        ),
                        encoding="utf-8",
                    )
                    invalid_declaration = {
                        "path": str(rights_path),
                        "sha256": hashlib.sha256(rights_path.read_bytes()).hexdigest(),
                    }
                    with self.assertRaisesRegex(ValueError, "invalid/duplicated"):
                        validate_gradcam_rights_predeclaration(
                            root / "plan.json", "tiny", invalid_declaration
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
                    invalid_entry = {
                        **valid_entry,
                        "human_verified_at_utc": invalid_timestamp,
                    }
                    rights_path.write_text(
                        json.dumps(
                            {"schema_version": 1, "dataset_id": "tiny", "entries": [invalid_entry]}
                        ),
                        encoding="utf-8",
                    )
                    invalid_declaration = {
                        "path": str(rights_path),
                        "sha256": hashlib.sha256(rights_path.read_bytes()).hexdigest(),
                    }
                    with self.assertRaisesRegex(ValueError, "invalid/duplicated"):
                        validate_gradcam_rights_predeclaration(
                            root / "plan.json", "tiny", invalid_declaration
                        )
            rights_path.write_text(
                json.dumps(
                    {"schema_version": 1, "dataset_id": "tiny", "entries": [valid_entry]}
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "missing/hash-mismatched"):
                validate_gradcam_rights_predeclaration(
                    root / "plan.json",
                    "tiny",
                    {"path": str(rights_path), "sha256": "0" * 64},
                )

    def write_artifact(
        self,
        root: Path,
        cell_id: str,
        head: str,
        accuracy: float,
        macro_f1: float | None,
        factors: dict[str, str],
        dataset_root: Path,
    ) -> str:
        artifact_path = root / f"{cell_id}_{head}.json"
        validation_csv = root / f"{cell_id}_{head}_predictions_val.csv"
        validation_npz = root / f"{cell_id}_{head}_predictions_val.npz"
        sample_count = 20
        y_true = np.array([0] * 10 + [1] * 10, dtype=np.int64)
        y_pred = y_true.copy()
        error_count = sample_count - int(round(accuracy * sample_count))
        if macro_f1 is not None and macro_f1 >= 0.8:
            class_zero_errors = error_count // 2
            class_one_errors = error_count - class_zero_errors
        else:
            class_zero_errors = min(error_count, 10)
            class_one_errors = error_count - class_zero_errors
        y_pred[:class_zero_errors] = 1
        if class_one_errors:
            y_pred[10 : 10 + class_one_errors] = 0
        probabilities = np.full((sample_count, 2), 0.1, dtype=np.float64)
        probabilities[np.arange(sample_count), y_pred] = 0.9
        paths = np.asarray([f"/external/sample_{index:03d}.jpg" for index in range(sample_count)])
        source_ids = np.asarray([f"external:{index:03d}" for index in range(sample_count)])
        pd.DataFrame(
            {
                "path": paths,
                "source_id": source_ids,
                "true_label_index": y_true,
                "predicted_label_index": y_pred,
                "true_label": ["class_a" if label == 0 else "class_b" for label in y_true],
                "predicted_label": ["class_a" if label == 0 else "class_b" for label in y_pred],
            }
        ).to_csv(validation_csv, index=False)
        np.savez_compressed(
            validation_npz,
            paths=paths,
            source_ids=source_ids,
            class_names=np.asarray(["class_a", "class_b"]),
            y_true=y_true,
            y_pred=y_pred,
            mean_probabilities=probabilities,
            fold_probabilities=np.stack([probabilities] * 5),
        )
        prediction_audit = {
            "csv_path": str(validation_csv),
            "csv_sha256": hashlib.sha256(validation_csv.read_bytes()).hexdigest(),
            "npz_path": str(validation_npz),
            "npz_sha256": hashlib.sha256(validation_npz.read_bytes()).hexdigest(),
        }
        run_fingerprint = f"{cell_id}:{head}"
        fold_summaries = []
        for fold in range(1, 6):
            fold_dir = root / f"{cell_id}_{head}_fold_{fold}"
            fold_dir.mkdir()
            checkpoint_path = fold_dir / "best_model.keras"
            checkpoint_path.write_bytes(f"checkpoint:{cell_id}:{head}:{fold}".encode())
            checkpoint_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
            fold_summary = {
                "fold": fold,
                "model_path": str(checkpoint_path),
                "checkpoint_sha256": checkpoint_sha256,
                "checkpoint_size_bytes": checkpoint_path.stat().st_size,
            }
            (fold_dir / "fold_state.json").write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "run_fingerprint": run_fingerprint,
                        "summary": fold_summary,
                    }
                ),
                encoding="utf-8",
            )
            fold_summaries.append(fold_summary)
        validation_metrics = {"accuracy": float(np.mean(y_true == y_pred))}
        if macro_f1 is not None:
            validation_metrics["macro_f1"] = float(
                f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)
            )
        artifact_path.write_text(
            json.dumps(
                {
                    "lineage_safe_cv": False,
                    "classifier_lineage_safe_cv": True,
                    "cv_interpretation": "conditional_on_fixed_generator",
                    "end_to_end_independent_cv": False,
                    "dataset_root": str(dataset_root),
                    "variant_name": head,
                    "interrupted": False,
                    "classifier_code_fingerprint": current_classifier_code_fingerprint(),
                    "backbone_call_mode": "propagated_train_eval_context",
                    "config": {
                        **EXPECTED_CONFIG,
                        "evaluate_test": False,
                        "global_head_dataset_id": "tiny",
                        "selection_campaign_id": "asoc-fast-track-v1",
                        "selection_cell_id": cell_id,
                        "dense_units": VARIANT_SPECS_BY_NAME[head]["dense_units"],
                        "dropout_rate": VARIANT_SPECS_BY_NAME[head]["dropout_rate"],
                    },
                    "class_names": ["class_a", "class_b"],
                    "real_source_counts_by_split_class": {
                        "train": {"class_a": 10, "class_b": 10},
                        "val": {"class_a": 5, "class_b": 5},
                        "test": {"class_a": 3, "class_b": 3},
                    },
                    "lineage_audit_fingerprint": "audit",
                    "run_fingerprint": run_fingerprint,
                    "fold_summaries": fold_summaries,
                    "dataset_content_fingerprint": f"content:{cell_id}",
                    "comparison_split_fingerprints": {
                        "real_train": "real-train-fixed",
                        "external_val": "external-val-fixed",
                        "external_test": "external-test-fixed",
                    },
                    "condition_audit": factors,
                    "validation_metrics": validation_metrics,
                    # Deliberately unrelated to validation ordering; must be ignored.
                    "test_metrics": {
                        "available": False,
                        "reason": "deferred_until_global_head_selection",
                    },
                    "saved_files": {
                        "validation_predictions": prediction_audit,
                        "test_predictions": None,
                    },
                }
            ),
            encoding="utf-8",
        )
        return str(artifact_path)

    def write_pairing_manifest(
        self,
        dataset_root: Path,
        semantic_key: str,
        factors: dict[str, str],
    ) -> None:
        dataset_root.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, object]] = []
        runs: list[dict[str, object]] = []
        traditional_runs: list[dict[str, object]] = []
        sources = ["train:source_0", "train:source_1"]
        for source_id in sources:
            records.append(
                {
                    "path": f"train/class_a/{source_id[-1]}_real.jpg",
                    "split": "train",
                    "class_name": "class_a",
                    "source_id": source_id,
                    "role": "real",
                    "source_path": f"train/class_a/{source_id[-1]}_real.jpg",
                    "generation_id": None,
                    "traditional_id": None,
                }
            )
        for split in ("val", "test"):
            records.append(
                {
                    "path": f"{split}/class_a/real.jpg",
                    "split": split,
                    "class_name": "class_a",
                    "source_id": f"{split}:source_0",
                    "role": "real",
                    "source_path": f"{split}/class_a/real.jpg",
                    "generation_id": None,
                    "traditional_id": None,
                }
            )
        for record in records:
            if record["role"] == "real":
                real_path = dataset_root / str(record["path"])
                real_path.parent.mkdir(parents=True, exist_ok=True)
                real_path.write_bytes(f"real:{record['source_id']}".encode())
        if factors["adapter_condition"] in {"lora", "no_lora"}:
            ratio = int(factors["ratio"].split(":", 1)[0])
            for source_index, source_id in enumerate(sources):
                synthetic_count = (
                    ratio // 2 + int(source_index == 1 and ratio % 2)
                    if semantic_key.startswith("control_50_50_")
                    else ratio
                )
                for slot in range(synthetic_count):
                    generation_id = f"{factors['adapter_condition']}:{source_id}:{slot}"
                    records.append(
                        {
                            "path": f"train/class_a/{semantic_key}_{source_index}_{slot}.png",
                            "split": "train",
                            "class_name": "class_a",
                            "source_id": source_id,
                            "role": "synthetic",
                            "source_path": f"train/class_a/{source_id[-1]}_real.jpg",
                            "generation_id": generation_id,
                            "traditional_id": None,
                        }
                    )
                    runs.append(
                        {
                            "generation_id": generation_id,
                            "pool_id": f"full-paired-pool:{factors['adapter_condition']}",
                            "pool_ratio": "10:1",
                            "generator_fit_source_ids": sources if factors["adapter_condition"] == "lora" else [],
                            "adapter_condition": factors["adapter_condition"],
                            "adapter_id": "adapter" if factors["adapter_condition"] == "lora" else None,
                            "adapter_class_name": "class_a" if factors["adapter_condition"] == "lora" else None,
                            "generation_slot_id": f"{source_id}:slot:{slot:02d}",
                            "generation_intent_sha256": hashlib.sha256(
                                f"{source_id}:{slot}".encode()
                            ).hexdigest(),
                            "generation_seed": 1000 + source_index * 100 + slot,
                            "caption_seed": 2000 + source_index * 100 + slot,
                            "guidance": 3.5,
                            "steps": 20,
                            "sampler": "euler",
                            "scheduler": "simple",
                            "workflow_sha256": (
                                "1" * 64 if factors["adapter_condition"] == "lora" else "9" * 64
                            ),
                            "entrypoint_sha256": "2" * 64,
                            "imported_core_sha256": "7" * 64,
                            "base_model_sha256": "3" * 64,
                            "text_encoder_sha256": "4" * 64,
                            "vae_sha256": "5" * 64,
                            "checkpoint_sha256": "6" * 64 if factors["adapter_condition"] == "lora" else None,
                        }
                    )
        has_materialized_traditional = factors["control_condition"] in {
            "materialized_traditional",
            "materialized_50_50",
        }
        if has_materialized_traditional:
            parameters = {
                "rotation_range_degrees": 5.0,
                "width_shift_range_fraction": 0.1,
                "height_shift_range_fraction": 0.1,
                "shear_range": 0.1,
                "zoom_range": 0.1,
                "horizontal_flip": True,
                "fill_mode": "nearest",
                "brightness_range": None,
                "contrast_range": None,
            }
            recipe_sha256 = hashlib.sha256(
                json.dumps(
                    {
                        "parameters": parameters,
                        "base_seed": 42,
                        "seed_derivation_revision": "sha256-base-source-index-v1",
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            ratio = int(factors["ratio"].split(":", 1)[0])
            for source_index, source_id in enumerate(sources):
                traditional_count = (
                    ratio - (ratio // 2 + int(source_index == 1 and ratio % 2))
                    if semantic_key.startswith("control_50_50_")
                    else ratio
                )
                for index in range(traditional_count):
                    traditional_id = f"trad:{source_id}:{index:02d}"
                    seed = int.from_bytes(
                        hashlib.sha256(f"42:{source_id}:{index}".encode()).digest()[:4],
                        "big",
                    )
                    records.append(
                        {
                            "path": f"train/class_a/{semantic_key}_{source_index}_trad_{index}.png",
                            "split": "train",
                            "class_name": "class_a",
                            "source_id": source_id,
                            "role": "traditional",
                            "source_path": f"train/class_a/{source_id[-1]}_real.jpg",
                            "generation_id": None,
                            "traditional_id": traditional_id,
                        }
                    )
                    traditional_runs.append(
                        {
                            "traditional_id": traditional_id,
                            "source_id": source_id,
                            "class_name": "class_a",
                            "transformation_index": index,
                            "seed": seed,
                            "base_seed": 42,
                            "seed_derivation_revision": "sha256-base-source-index-v1",
                            "recipe_sha256": recipe_sha256,
                            "implementation_sha256": "e" * 64,
                            "implementation_revision": "test-traditional-v1",
                            "implementation_path": "/unused/materializer.py",
                            "software_versions": {"Pillow": "12.1.1", "numpy": "2.4.3"},
                            "parameters": parameters,
                        }
                    )
        parent_manifest_sha256 = (
            "a" * 64
            if factors["adapter_condition"] == "lora" or has_materialized_traditional
            else "b" * 64
        )
        for record in records:
            image_path = dataset_root / str(record["path"])
            if not image_path.exists():
                image_path.parent.mkdir(parents=True, exist_ok=True)
                image_path.write_bytes(
                    (
                        f"{record['role']}:{record['source_id']}:"
                        f"{record.get('generation_id')}:{record.get('traditional_id')}"
                    ).encode()
                )
        dataset_build_fingerprint = hashlib.sha256(semantic_key.encode()).hexdigest()
        lineage_payload = {
                    "schema_version": 2,
                    "parent_manifest_sha256": parent_manifest_sha256,
                    "dataset_build_fingerprint": dataset_build_fingerprint,
                    "records": records,
                    "adapters": (
                        [
                            {
                                "adapter_id": "adapter",
                                "class_name": "class_a",
                                "checkpoint_sha256": "6" * 64,
                                "fit_source_ids": sources,
                                "training_config_sha256": "c" * 64,
                                "training_dataset_inventory_sha256": "d" * 64,
                                "trainer_revision": "test-trainer-v1",
                                "checkpoint_path": "/unused/adapter.safetensors",
                                "training_config_path": "/unused/config.yaml",
                                "training_dataset_inventory_path": "/unused/inventory.json",
                            }
                        ]
                        if factors["adapter_condition"] == "lora"
                        else []
                    ),
                    "generation_runs": runs,
                    "traditional_runs": traditional_runs,
                }
        lineage_path = dataset_root / "lineage_manifest.json"
        lineage_path.write_text(json.dumps(lineage_payload), encoding="utf-8")
        builder_path = Path(__import__("build_controlled_mix_dataset").__file__)
        (dataset_root / "build_manifest.json").write_text(
            json.dumps(
                {
                    "build_fingerprint": dataset_build_fingerprint,
                    "input_lineage_manifest_sha256": parent_manifest_sha256,
                    "output_lineage_manifest_sha256": hashlib.sha256(
                        lineage_path.read_bytes()
                    ).hexdigest(),
                    "builder_implementation_sha256": hashlib.sha256(
                        builder_path.read_bytes()
                    ).hexdigest(),
                    "materialization_mode": "hardlink",
                    "output_content_fingerprint": hashlib.sha256(
                        f"content:{semantic_key}".encode()
                    ).hexdigest(),
                }
            ),
            encoding="utf-8",
        )

    def write_plan(
        self,
        root: Path,
        head_order: list[str],
        counts: dict[str, int],
        cells: dict[str, dict[str, tuple[float, float | None]]],
    ) -> Path:
        cell_specs = []
        canonical_heads = list(VARIANT_SPECS_BY_NAME)
        completed_head_order = [*head_order, *[head for head in canonical_heads if head not in head_order]]
        completed_counts = dict(counts)
        if set(counts) == set(head_order):
            completed_counts.update(
                canonical_counts([head for head in canonical_heads if head not in completed_counts])
            )
        canonical_cells = list(canonical_factor_matrix().items())
        if len(cells) > len(canonical_cells):
            raise ValueError("Test fixture provided more cells than the canonical matrix.")
        completed_input_values = []
        for values_by_head in cells.values():
            completed_values = dict(values_by_head)
            for missing_head in canonical_heads:
                completed_values.setdefault(missing_head, (0.0, 0.5))
            completed_input_values.append(completed_values)
        averaged_values = {
            head: (
                sum(float(values[head][0]) for values in completed_input_values)
                / len(completed_input_values),
                (
                    sum(float(values[head][1]) for values in completed_input_values)
                    / len(completed_input_values)
                    if all(values[head][1] is not None for values in completed_input_values)
                    else completed_input_values[0][head][1]
                ),
            )
            for head in canonical_heads
        }
        provided_items = list(cells.items())
        materialized_cells = []
        for index, (semantic_key, factors) in enumerate(canonical_cells):
            if index < len(provided_items):
                cell_id, values_by_head = provided_items[index]
            else:
                cell_id, values_by_head = f"canonical_{semantic_key}", averaged_values
            materialized_cells.append((semantic_key, cell_id, values_by_head, factors))
        semantic_to_cell = {}
        for semantic_key, cell_id, values_by_head, factors in materialized_cells:
            completed_values = dict(values_by_head)
            for missing_head in canonical_heads:
                completed_values.setdefault(missing_head, (0.0, 0.5))
            dataset_root = root / "datasets" / cell_id
            self.write_pairing_manifest(dataset_root, semantic_key, factors)
            artifacts_by_head = {
                head: self.write_artifact(root, cell_id, head, accuracy, macro_f1, factors, dataset_root)
                for head, (accuracy, macro_f1) in completed_values.items()
            }
            cell_spec = {
                    "cell_id": cell_id,
                    "dataset_root": str(dataset_root),
                    "expected_config": EXPECTED_CONFIG,
                    "factors": factors,
                    "artifacts_by_head": artifacts_by_head,
                }
            cell_specs.append(cell_spec)
            semantic_to_cell[semantic_key] = cell_spec
        paired_families = []
        for family_id, contrasts in canonical_paired_contrasts().items():
            paired_path = root / f"paired_{family_id}.json"
            def endpoint(cell: dict[str, object], label: str) -> dict[str, object]:
                artifacts = cell["artifacts_by_head"]
                return {
                    "label": label,
                    "cell_id": cell["cell_id"],
                    "factors": cell["factors"],
                    "artifacts_by_head": {
                        head: str(Path(path).parent / "artifacts_summary_test.json")
                        for head, path in artifacts.items()
                    },
                }
            paired_path.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "family_id": family_id,
                        "dataset_id": "tiny",
                        "global_head_selection": str(root / "selection.json"),
                        "alpha": 0.05,
                        "comparisons": [
                            {
                                "label": f"{reference_key}_vs_{comparison_key}",
                                "reference": endpoint(
                                    semantic_to_cell[reference_key], reference_key
                                ),
                                "comparison": endpoint(
                                    semantic_to_cell[comparison_key], comparison_key
                                ),
                            }
                            for reference_key, comparison_key in sorted(contrasts)
                        ],
                    }
                ),
                encoding="utf-8",
            )
            paired_families.append(
                {
                    "family_id": family_id,
                    "plan_path": str(paired_path),
                    "plan_sha256": hashlib.sha256(paired_path.read_bytes()).hexdigest(),
                }
            )
        rights_path = root / "gradcam_rights.json"
        rights_path.write_text(
            json.dumps(
                {"schema_version": 1, "dataset_id": "tiny", "entries": []}
            ),
            encoding="utf-8",
        )
        gradcam_rights_manifest = {
            "path": str(rights_path),
            "sha256": hashlib.sha256(rights_path.read_bytes()).hexdigest(),
        }
        plan_path = root / "plan.json"
        plan_payload = {
                    "schema_version": 1,
                    "head_order": completed_head_order,
                    "datasets": [
                        {
                            "dataset_id": "tiny",
                            "campaign_id": "asoc-fast-track-v1",
                            "class_count": 2,
                            "expected_real_source_counts_by_split_class": {
                                "train": {"class_a": 10, "class_b": 10},
                                "val": {"class_a": 5, "class_b": 5},
                                "test": {"class_a": 3, "class_b": 3},
                            },
                            "head_parameter_counts": completed_counts,
                            "paired_analysis_families": paired_families,
                            "gradcam_rights_manifest": gradcam_rights_manifest,
                            "generation_pool_pairing_contract_sha256": "pending",
                            "expected_factor_cells": [
                                {"cell_id": cell["cell_id"], "factors": cell["factors"]}
                                for cell in cell_specs
                            ],
                            "cells": cell_specs,
                        }
                    ],
                }
        plan_path.write_text(json.dumps(plan_payload), encoding="utf-8")
        expected_matrix = {
            cell["cell_id"]: tuple(sorted(cell["factors"].items())) for cell in cell_specs
        }
        pairing_contract = derive_generation_pool_pairing_contract(
            plan_path,
            "tiny",
            "asoc-fast-track-v1",
            cell_specs,
            expected_matrix,
        )
        plan_payload["datasets"][0]["generation_pool_pairing_contract_sha256"] = pairing_contract[
            "contract_payload_sha256"
        ]
        plan_path.write_text(json.dumps(plan_payload), encoding="utf-8")
        plan_sha256 = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        for cell in cell_specs:
            for artifact_raw in cell["artifacts_by_head"].values():
                artifact_path = Path(artifact_raw)
                artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
                artifact["config"]["selection_plan_path"] = str(plan_path)
                artifact["selection_predeclaration"] = {
                    "bound_before_validation": True,
                    "plan_path": str(plan_path),
                    "plan_sha256": plan_sha256,
                    "campaign_id": "asoc-fast-track-v1",
                    "dataset_id": "tiny",
                    "cell_id": cell["cell_id"],
                    "factors": cell["factors"],
                    "generation_pool_pairing_contract": pairing_contract,
                    "selector_code_sha256": hashlib.sha256(
                        Path(__import__("select_global_head").__file__).read_bytes()
                    ).hexdigest(),
                }
                artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
        return plan_path

    def test_uses_all_cells_accuracy_and_ignores_test_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan_path = self.write_plan(
                root,
                ["Variant_A", "Variant_B"],
                canonical_counts(["Variant_A", "Variant_B"]),
                {
                    "cell_1": {"Variant_A": (0.8, 0.9), "Variant_B": (0.7, 0.1)},
                    "cell_2": {"Variant_A": (0.6, 0.9), "Variant_B": (0.9, 0.1)},
                },
            )
            result = select_global_heads(plan_path)
            dataset_result = result["datasets"][0]
            self.assertFalse(result["selection_uses_test_metrics"])
            self.assertEqual(dataset_result["selected_head"], "Variant_B")
            self.assertAlmostEqual(
                dataset_result["mean_external_validation_accuracy_by_head"]["Variant_B"], 0.8
            )

    def test_exact_accuracy_tie_uses_macro_f1(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan_path = self.write_plan(
                root,
                ["Variant_A", "Variant_B"],
                canonical_counts(["Variant_A", "Variant_B"]),
                {"cell": {"Variant_A": (0.8, 0.7), "Variant_B": (0.8, 0.9)}},
            )
            self.assertEqual(select_global_heads(plan_path)["datasets"][0]["selected_head"], "Variant_B")

    def test_exact_metric_tie_uses_smaller_parameter_count(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan_path = self.write_plan(
                root,
                ["Variant_A", "Variant_B"],
                canonical_counts(["Variant_A", "Variant_B"]),
                {"cell": {"Variant_A": (0.8, 0.7), "Variant_B": (0.8, 0.7)}},
            )
            self.assertEqual(select_global_heads(plan_path)["datasets"][0]["selected_head"], "Variant_B")

    def test_final_tie_uses_alphabetical_alias_not_head_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan_path = self.write_plan(
                root,
                ["Variant_H", "Variant_G"],
                canonical_counts(["Variant_H", "Variant_G"]),
                {"cell": {"Variant_G": (0.8, 0.7), "Variant_H": (0.8, 0.7)}},
            )
            self.assertEqual(select_global_heads(plan_path)["datasets"][0]["selected_head"], "Variant_G")

    def test_accuracy_precedes_macro_f1_without_metric_rounding(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan_path = self.write_plan(
                root,
                ["Variant_A", "Variant_B"],
                canonical_counts(["Variant_A", "Variant_B"]),
                {
                    "cell": {
                        "Variant_A": (0.85, 0.1),
                        "Variant_B": (0.8, 0.99),
                    }
                },
            )
            self.assertEqual(select_global_heads(plan_path)["datasets"][0]["selected_head"], "Variant_A")

    def test_missing_macro_f1_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan_path = self.write_plan(
                root,
                ["Variant_A", "Variant_B"],
                canonical_counts(["Variant_A", "Variant_B"]),
                {"cell": {"Variant_A": (0.8, None), "Variant_B": (0.8, 0.7)}},
            )
            with self.assertRaisesRegex(ValueError, "macro_f1 is absent"):
                select_global_heads(plan_path)

    def test_incomplete_parameter_count_mapping_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan_path = self.write_plan(
                root,
                ["Variant_A", "Variant_B"],
                {"Variant_A": canonical_counts(["Variant_A"])["Variant_A"]},
                {"cell": {"Variant_A": (0.8, 0.7), "Variant_B": (0.8, 0.7)}},
            )
            with self.assertRaisesRegex(ValueError, "head_parameter_counts must map exactly"):
                select_global_heads(plan_path)

    def test_reused_artifact_path_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan_path = self.write_plan(
                root,
                ["Variant_A", "Variant_B"],
                canonical_counts(["Variant_A", "Variant_B"]),
                {"cell": {"Variant_A": (0.8, 0.7), "Variant_B": (0.8, 0.7)}},
            )
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            artifacts = plan["datasets"][0]["cells"][0]["artifacts_by_head"]
            artifacts["Variant_B"] = artifacts["Variant_A"]
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Artifact path is reused"):
                select_global_heads(plan_path)

    def test_variant_name_mismatch_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan_path = self.write_plan(
                root,
                ["Variant_A", "Variant_B"],
                canonical_counts(["Variant_A", "Variant_B"]),
                {"cell": {"Variant_A": (0.8, 0.7), "Variant_B": (0.8, 0.7)}},
            )
            artifact_path = root / "cell_Variant_A.json"
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            artifact["variant_name"] = "Variant_B"
            artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "variant_name does not match"):
                select_global_heads(plan_path)

    def test_test_gate_allows_only_frozen_head_and_exact_cell(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan_path = self.write_plan(
                root,
                ["Variant_A", "Variant_B"],
                canonical_counts(["Variant_A", "Variant_B"]),
                {"cell": {"Variant_A": (0.7, 0.7), "Variant_B": (0.9, 0.9)}},
            )
            certificate_path = root / "selection.json"
            certificate_path.write_text(
                json.dumps(select_global_heads(plan_path)), encoding="utf-8"
            )
            first_cell = json.loads(plan_path.read_text(encoding="utf-8"))["datasets"][0]["cells"][0]
            factors = first_cell["factors"]
            frozen_dataset_root = Path(first_cell["dataset_root"])
            common = {
                **EXPECTED_CONFIG,
                "output_dir": str(root),
            }
            audit = validate_test_selection_gate(
                selection_path=certificate_path,
                dataset_id="tiny",
                expected_head="Variant_B",
                dataset_root=frozen_dataset_root,
                class_count=2,
                current_config=common,
                dataset_content_fingerprint="content:cell",
                comparison_split_fingerprints={
                    "real_train": "real-train-fixed",
                    "external_val": "external-val-fixed",
                    "external_test": "external-test-fixed",
                },
                condition_audit=factors,
                real_source_counts_by_split_class={
                    "train": {"class_a": 10, "class_b": 10},
                    "val": {"class_a": 5, "class_b": 5},
                    "test": {"class_a": 3, "class_b": 3},
                },
            )
            self.assertTrue(audit["authorized"])
            self.assertEqual(audit["selected_head"], "Variant_B")
            with self.assertRaisesRegex(ValueError, "not the frozen global head"):
                validate_test_selection_gate(
                    selection_path=certificate_path,
                    dataset_id="tiny",
                    expected_head="Variant_A",
                    dataset_root=frozen_dataset_root,
                    class_count=2,
                    current_config=common,
                    dataset_content_fingerprint="content:cell",
                    comparison_split_fingerprints={
                        "real_train": "real-train-fixed",
                        "external_val": "external-val-fixed",
                        "external_test": "external-test-fixed",
                    },
                    condition_audit=factors,
                    real_source_counts_by_split_class={
                        "train": {"class_a": 10, "class_b": 10},
                        "val": {"class_a": 5, "class_b": 5},
                        "test": {"class_a": 3, "class_b": 3},
                    },
                )
            sensitivity_audit = validate_test_selection_gate(
                selection_path=certificate_path,
                dataset_id="tiny",
                expected_head="Variant_A",
                dataset_root=frozen_dataset_root,
                class_count=2,
                current_config=common,
                dataset_content_fingerprint="content:cell",
                comparison_split_fingerprints={
                    "real_train": "real-train-fixed",
                    "external_val": "external-val-fixed",
                    "external_test": "external-test-fixed",
                },
                condition_audit=factors,
                real_source_counts_by_split_class={
                    "train": {"class_a": 10, "class_b": 10},
                    "val": {"class_a": 5, "class_b": 5},
                    "test": {"class_a": 3, "class_b": 3},
                },
                allow_post_selection_sensitivity=True,
            )
            self.assertEqual(
                sensitivity_audit["evaluation_role"],
                "post_selection_sensitivity_no_selection_claim",
            )
            self.assertFalse(sensitivity_audit["publication_primary"])

    def test_cell_config_mismatch_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan_path = self.write_plan(
                root,
                ["Variant_A", "Variant_B"],
                canonical_counts(["Variant_A", "Variant_B"]),
                {"cell": {"Variant_A": (0.8, 0.7), "Variant_B": (0.8, 0.7)}},
            )
            artifact_path = root / "cell_Variant_A.json"
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            artifact["config"]["augmentation_mode"] = "traditional"
            artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match planned cell"):
                select_global_heads(plan_path)

    def test_generation_pairing_contract_rejects_cross_cell_provenance_mutations(self) -> None:
        mutation_cases = (
            ("pool_id", "stable generation pool_id"),
            ("checkpoint_sha256", "mapping changes"),
            ("parent_manifest_sha256", "full-pool parent"),
            ("training_config_sha256", "mapping changes"),
            ("training_dataset_inventory_sha256", "mapping changes"),
        )
        for mutation, expected_error in mutation_cases:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary_directory:
                root = Path(temporary_directory)
                plan_path = self.write_plan(
                    root,
                    ["Variant_A", "Variant_B"],
                    canonical_counts(["Variant_A", "Variant_B"]),
                    {"cell": {"Variant_A": (0.8, 0.7), "Variant_B": (0.8, 0.7)}},
                )
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                target_cell = next(
                    cell
                    for cell in plan["datasets"][0]["cells"]
                    if cell["factors"] == canonical_factor_matrix()["generative_lora_2to1"]
                )
                dataset_root = Path(target_cell["dataset_root"])
                lineage_path = dataset_root / "lineage_manifest.json"
                lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
                if mutation == "pool_id":
                    for run in lineage["generation_runs"]:
                        run["pool_id"] = "mutated-pool"
                elif mutation == "checkpoint_sha256":
                    for run in lineage["generation_runs"]:
                        run["checkpoint_sha256"] = "8" * 64
                    lineage["adapters"][0]["checkpoint_sha256"] = "8" * 64
                elif mutation == "parent_manifest_sha256":
                    lineage["parent_manifest_sha256"] = "8" * 64
                else:
                    lineage["adapters"][0][mutation] = "8" * 64
                lineage_path.write_text(json.dumps(lineage), encoding="utf-8")
                build_path = dataset_root / "build_manifest.json"
                build = json.loads(build_path.read_text(encoding="utf-8"))
                build["output_lineage_manifest_sha256"] = hashlib.sha256(
                    lineage_path.read_bytes()
                ).hexdigest()
                if mutation == "parent_manifest_sha256":
                    build["input_lineage_manifest_sha256"] = "8" * 64
                build_path.write_text(json.dumps(build), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, expected_error):
                    select_global_heads(plan_path)

    def test_real_universe_contract_rejects_source_byte_root_and_inventory_mutations(self) -> None:
        scenarios = {
            "source_id": "exact same split/class/source/image-hash real universe",
            "duplicate_across_splits": "invalid or duplicated",
            "image_bytes": "exact same split/class/source/image-hash real universe",
            "root_escape": "escapes its frozen dataset root",
            "unmanifested_image": "does not exactly cover the on-disk image inventory",
        }
        for scenario, expected_error in scenarios.items():
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temporary_directory:
                root = Path(temporary_directory)
                plan_path = self.write_plan(
                    root,
                    ["Variant_A", "Variant_B"],
                    canonical_counts(["Variant_A", "Variant_B"]),
                    {"cell": {"Variant_A": (0.8, 0.7), "Variant_B": (0.8, 0.7)}},
                )
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                target = next(
                    cell
                    for cell in plan["datasets"][0]["cells"]
                    if cell["factors"] == canonical_factor_matrix()["real_only"]
                )
                dataset_root = Path(target["dataset_root"])
                lineage_path = dataset_root / "lineage_manifest.json"
                lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
                if scenario == "source_id":
                    next(
                        record
                        for record in lineage["records"]
                        if record["role"] == "real" and record["split"] == "test"
                    )["source_id"] = "test:mutated_source"
                    lineage_path.write_text(json.dumps(lineage), encoding="utf-8")
                elif scenario == "duplicate_across_splits":
                    next(
                        record
                        for record in lineage["records"]
                        if record["role"] == "real" and record["split"] == "val"
                    )["source_id"] = "train:source_0"
                    lineage_path.write_text(json.dumps(lineage), encoding="utf-8")
                elif scenario == "image_bytes":
                    real_record = next(
                        record
                        for record in lineage["records"]
                        if record["role"] == "real" and record["split"] == "test"
                    )
                    (dataset_root / real_record["path"]).write_bytes(b"mutated-real-image-bytes")
                elif scenario == "root_escape":
                    outside_path = root / "outside.png"
                    outside_path.write_bytes(b"outside-dataset-root")
                    next(
                        record
                        for record in lineage["records"]
                        if record["role"] == "real" and record["split"] == "test"
                    )["path"] = str(outside_path)
                    lineage_path.write_text(json.dumps(lineage), encoding="utf-8")
                else:
                    unmanifested_path = dataset_root / "train" / "class_a" / "extra.png"
                    unmanifested_path.write_bytes(b"unmanifested-image")
                with self.assertRaisesRegex(ValueError, expected_error):
                    select_global_heads(plan_path)

    def test_generation_pairing_contract_rejects_identity_nesting_and_execution_mutations(self) -> None:
        scenarios = ("identity", "nesting", "execution_identity")
        for scenario in scenarios:
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temporary_directory:
                root = Path(temporary_directory)
                plan_path = self.write_plan(
                    root,
                    ["Variant_A", "Variant_B"],
                    canonical_counts(["Variant_A", "Variant_B"]),
                    {"cell": {"Variant_A": (0.8, 0.7), "Variant_B": (0.8, 0.7)}},
                )
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                cells = plan["datasets"][0]["cells"]

                def rewrite(cell: dict[str, object], mutate) -> None:
                    dataset_root = Path(str(cell["dataset_root"]))
                    lineage_path = dataset_root / "lineage_manifest.json"
                    lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
                    mutate(lineage)
                    lineage_path.write_text(json.dumps(lineage), encoding="utf-8")
                    build_path = dataset_root / "build_manifest.json"
                    build = json.loads(build_path.read_text(encoding="utf-8"))
                    build["output_lineage_manifest_sha256"] = hashlib.sha256(
                        lineage_path.read_bytes()
                    ).hexdigest()
                    build_path.write_text(json.dumps(build), encoding="utf-8")

                if scenario == "identity":
                    target = next(
                        cell
                        for cell in cells
                        if cell["factors"] == canonical_factor_matrix()["generative_no_lora_2to1"]
                    )
                    rewrite(
                        target,
                        lambda lineage: lineage["generation_runs"][0].__setitem__(
                            "generation_intent_sha256", "f" * 64
                        ),
                    )
                    expected_error = "do not reuse the exact same synthetic subset"
                elif scenario == "nesting":
                    target_factors = {
                        tuple(sorted(canonical_factor_matrix()[semantic].items()))
                        for semantic in (
                            "generative_lora_5to1",
                            "combined_lora_5to1",
                            "generative_no_lora_5to1",
                            "combined_no_lora_5to1",
                        )
                    }

                    def replace_slot_one(lineage: dict[str, object]) -> None:
                        run = next(
                            run
                            for run in lineage["generation_runs"]
                            if run["generation_slot_id"] == "train:source_0:slot:01"
                        )
                        old_id = run["generation_id"]
                        adapter = run["adapter_condition"]
                        new_id = f"{adapter}:train:source_0:6"
                        run.update(
                            {
                                "generation_id": new_id,
                                "generation_slot_id": "train:source_0:slot:06",
                                "generation_intent_sha256": hashlib.sha256(
                                    b"train:source_0:6"
                                ).hexdigest(),
                                "generation_seed": 1006,
                                "caption_seed": 2006,
                            }
                        )
                        next(
                            record
                            for record in lineage["records"]
                            if record.get("generation_id") == old_id
                        )["generation_id"] = new_id

                    for cell in cells:
                        if tuple(sorted(cell["factors"].items())) in target_factors:
                            rewrite(cell, replace_slot_one)
                    expected_error = "not strictly nested"
                else:
                    for cell in cells:
                        if (
                            cell["factors"]["adapter_condition"] == "no_lora"
                            and cell["factors"]["strategy"] in {"generative", "combined"}
                        ):
                            rewrite(
                                cell,
                                lambda lineage: [
                                    (
                                        run.__setitem__("runtime_stack_identity_sha256", "8" * 64),
                                        run.__setitem__("imported_core_sha256", "8" * 64),
                                    )
                                    for run in lineage["generation_runs"]
                                ],
                            )
                    expected_error = "neither the execution core nor the recorded runtime stack"
                with self.assertRaisesRegex(ValueError, expected_error):
                    select_global_heads(plan_path)

    def test_traditional_cross_cell_contract_rejects_campaign_seed_and_nesting_mutations(self) -> None:
        for scenario in ("recipe", "implementation", "base_seed", "seed", "nesting"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temporary_directory:
                root = Path(temporary_directory)
                plan_path = self.write_plan(
                    root,
                    ["Variant_A", "Variant_B"],
                    canonical_counts(["Variant_A", "Variant_B"]),
                    {"cell": {"Variant_A": (0.8, 0.7), "Variant_B": (0.8, 0.7)}},
                )
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                target_semantic = "traditional_5to1" if scenario == "nesting" else "traditional_2to1"
                target = next(
                    cell
                    for cell in plan["datasets"][0]["cells"]
                    if cell["factors"] == canonical_factor_matrix()[target_semantic]
                )
                dataset_root = Path(target["dataset_root"])
                lineage_path = dataset_root / "lineage_manifest.json"
                lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
                runs = lineage["traditional_runs"]
                if scenario == "recipe":
                    for run in runs:
                        run["parameters"] = {**run["parameters"], "zoom_range": 0.2}
                        run["recipe_sha256"] = hashlib.sha256(
                            json.dumps(
                                {
                                    "parameters": run["parameters"],
                                    "base_seed": run["base_seed"],
                                    "seed_derivation_revision": run["seed_derivation_revision"],
                                },
                                sort_keys=True,
                                separators=(",", ":"),
                            ).encode()
                        ).hexdigest()
                    expected_error = "one campaign"
                elif scenario == "implementation":
                    for run in runs:
                        run["implementation_sha256"] = "8" * 64
                    expected_error = "one campaign"
                elif scenario == "base_seed":
                    for run in runs:
                        run["base_seed"] = 43
                        run["seed"] = int.from_bytes(
                            hashlib.sha256(
                                f"43:{run['source_id']}:{run['transformation_index']}".encode()
                            ).digest()[:4],
                            "big",
                        )
                        run["recipe_sha256"] = hashlib.sha256(
                            json.dumps(
                                {
                                    "parameters": run["parameters"],
                                    "base_seed": 43,
                                    "seed_derivation_revision": run["seed_derivation_revision"],
                                },
                                sort_keys=True,
                                separators=(",", ":"),
                            ).encode()
                        ).hexdigest()
                    expected_error = "one campaign"
                elif scenario == "seed":
                    runs[0]["seed"] += 1
                    expected_error = "seed derivation changed"
                else:
                    run = next(
                        run
                        for run in runs
                        if run["source_id"] == "train:source_0"
                        and run["transformation_index"] == 1
                    )
                    old_id = run["traditional_id"]
                    run["transformation_index"] = 6
                    run["traditional_id"] = "trad:train:source_0:06"
                    run["seed"] = int.from_bytes(
                        hashlib.sha256(b"42:train:source_0:6").digest()[:4], "big"
                    )
                    next(
                        record
                        for record in lineage["records"]
                        if record.get("traditional_id") == old_id
                    )["traditional_id"] = run["traditional_id"]
                    expected_error = "not strictly nested"
                lineage_path.write_text(json.dumps(lineage), encoding="utf-8")
                build_path = dataset_root / "build_manifest.json"
                build = json.loads(build_path.read_text(encoding="utf-8"))
                build["output_lineage_manifest_sha256"] = hashlib.sha256(
                    lineage_path.read_bytes()
                ).hexdigest()
                build_path.write_text(json.dumps(build), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, expected_error):
                    select_global_heads(plan_path)


if __name__ == "__main__":
    unittest.main()
