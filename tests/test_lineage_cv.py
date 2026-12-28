from __future__ import annotations

import unittest
import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from lineage_cv import (
    GenerationRun,
    attach_manifest_to_inventory,
    build_lineage_plan,
    collect_dataset_inventory,
    load_lineage_manifest,
    portable_evidence_path,
    persist_lineage_plan,
    validate_lineage,
)


def make_records(class_level_generator: bool = False) -> tuple[pd.DataFrame, dict[str, GenerationRun]]:
    rows: list[dict[str, object]] = []
    train_ids: list[str] = []
    for class_name in ("class_a", "class_b"):
        for source_index in range(5):
            source_id = f"{class_name}:source_{source_index}"
            source_path = f"/dataset/train/{class_name}/real_{source_index}.jpg"
            train_ids.append(source_id)
            rows.append(
                {
                    "path": source_path,
                    "split": "train",
                    "class_name": class_name,
                    "source_id": source_id,
                    "role": "real",
                    "source_path": source_path,
                    "generation_id": None,
                    "traditional_id": None,
                }
            )
            generation_id = "class_generator" if class_level_generator else f"generator:{source_id}"
            rows.append(
                {
                    "path": f"/dataset/train/{class_name}/synthetic_{source_index}.png",
                    "split": "train",
                    "class_name": class_name,
                    "source_id": source_id,
                    "role": "synthetic",
                    "source_path": source_path,
                    "generation_id": generation_id,
                    "traditional_id": None,
                }
            )

        for split in ("val", "test"):
            source_id = f"{class_name}:{split}"
            source_path = f"/dataset/{split}/{class_name}/real.jpg"
            rows.append(
                {
                    "path": source_path,
                    "split": split,
                    "class_name": class_name,
                    "source_id": source_id,
                    "role": "real",
                    "source_path": source_path,
                    "generation_id": None,
                    "traditional_id": None,
                }
            )

    if class_level_generator:
        generation_runs = {
            "class_generator": GenerationRun("class_generator", tuple(sorted(train_ids)))
        }
    else:
        generation_runs = {
            f"generator:{source_id}": GenerationRun(f"generator:{source_id}", (source_id,))
            for source_id in train_ids
        }
    return pd.DataFrame(rows), generation_runs


class LineagePlanTests(unittest.TestCase):
    def test_windows_evidence_paths_are_portable_to_wsl(self) -> None:
        self.assertEqual(
            portable_evidence_path(r"A:\campaign\dataset"),
            Path("/mnt/a/campaign/dataset"),
        )
        self.assertEqual(
            portable_evidence_path(
                r"\\wsl.localhost\Ubuntu\home\guga\evidence.json"
            ),
            Path("/home/guga/evidence.json"),
        )

    def write_generation_manifest(
        self,
        root: Path,
        *,
        synthetic_condition: str,
        fit_source_ids: list[str],
        nonsynthetic_generation_id: str | None = None,
        content_addressed_binding: bool = False,
    ) -> tuple[Path, Path]:
        dataset_root = root / "dataset"
        real_relative = Path("train/class_a/real.jpg")
        synthetic_relative = Path("train/class_a/synthetic.png")
        for relative, content in (
            (real_relative, b"real"),
            (synthetic_relative, b"synthetic"),
        ):
            path = dataset_root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        adapter_id = "adapter_a" if synthetic_condition == "lora" else None
        checkpoint_sha = "1" * 64 if synthetic_condition == "lora" else None
        adapter_train = root / "adapter_train"
        adapter_train.mkdir()
        adapter_image = adapter_train / "real.jpg"
        adapter_image.write_bytes(b"real")
        config_path = root / "config.yaml"
        config_path.write_text(
            f"config:\n  process:\n    - datasets:\n        - folder_path: '{adapter_train}'\n          caption_ext: txt\n",
            encoding="utf-8",
        )
        image_sha = __import__("hashlib").sha256(adapter_image.read_bytes()).hexdigest()
        inventory_path = root / "training_inventory.json"
        inventory_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "configured_folder_path": str(adapter_train),
                    "resolved_folder_path": str(adapter_train),
                    "files": [
                        {"relative_path": "real.jpg", "sha256": image_sha, "kind": "image"}
                    ],
                    "image_source_bindings": [
                        {
                            "relative_path": "real.jpg",
                            "sha256": image_sha,
                            "source_id": (
                                f"portable:class_a:sha256:{image_sha}"
                                if content_addressed_binding
                                else "train:a"
                            ),
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        checkpoint_path = root / "adapter.safetensors"
        checkpoint_path.write_bytes(b"checkpoint")
        checkpoint_sha = (
            __import__("hashlib").sha256(checkpoint_path.read_bytes()).hexdigest()
            if synthetic_condition == "lora"
            else None
        )
        payload = {
            "schema_version": 2,
            "records": [
                {
                    "path": real_relative.as_posix(),
                    "split": "train",
                    "class_name": "class_a",
                    "source_id": "train:a",
                    "role": "real",
                    "source_path": real_relative.as_posix(),
                    "generation_id": nonsynthetic_generation_id,
                    "traditional_id": None,
                },
                {
                    "path": synthetic_relative.as_posix(),
                    "split": "train",
                    "class_name": "class_a",
                    "source_id": "train:a",
                    "role": "synthetic",
                    "source_path": real_relative.as_posix(),
                    "generation_id": "generation:a",
                    "traditional_id": None,
                },
            ],
            "adapters": (
                [
                    {
                        "adapter_id": "adapter_a",
                        "class_name": "class_a",
                        "checkpoint_sha256": checkpoint_sha,
                        "fit_source_ids": ["train:a"],
                        "training_config_sha256": __import__("hashlib").sha256(config_path.read_bytes()).hexdigest(),
                        "training_dataset_inventory_sha256": __import__("hashlib").sha256(inventory_path.read_bytes()).hexdigest(),
                        "trainer_revision": "test-revision",
                        "checkpoint_path": str(checkpoint_path),
                        "training_config_path": str(config_path),
                        "training_dataset_inventory_path": str(inventory_path),
                    }
                ]
                if synthetic_condition == "lora"
                else []
            ),
            "generation_runs": [
                {
                    "generation_id": "generation:a",
                    "pool_id": "test-pool",
                    "pool_ratio": "1:1",
                    "generator_fit_source_ids": fit_source_ids,
                    "adapter_condition": synthetic_condition,
                    "adapter_id": adapter_id,
                    "adapter_class_name": "class_a" if adapter_id else None,
                    "generation_slot_id": "train:a:slot:00",
                    "generation_intent_sha256": "6" * 64,
                    "generation_seed": 42,
                    "caption_seed": 43,
                    "guidance": 3.5,
                    "steps": 20,
                    "sampler": "euler",
                    "scheduler": "simple",
                    "workflow_sha256": "0" * 64,
                    "entrypoint_sha256": "5" * 64,
                    "imported_core_sha256": None,
                    "base_model_sha256": "2" * 64,
                    "text_encoder_sha256": "3" * 64,
                    "vae_sha256": "4" * 64,
                    "checkpoint_sha256": checkpoint_sha,
                }
            ],
            "traditional_runs": [],
        }
        manifest_path = dataset_root / "lineage_manifest.json"
        manifest_path.write_text(json.dumps(payload), encoding="utf-8")
        return dataset_root, manifest_path

    def materialize_unique_records(self, records: pd.DataFrame, root: Path) -> pd.DataFrame:
        materialized = records.copy()
        path_mapping: dict[str, str] = {}
        for index, old_path in enumerate(materialized["path"].astype(str)):
            new_path = root / f"image_{index:03d}.bin"
            new_path.write_bytes(f"unique-content-{index}".encode("utf-8"))
            path_mapping[old_path] = str(new_path)
        materialized["path"] = materialized["path"].astype(str).map(path_mapping)
        materialized["source_path"] = materialized["source_path"].astype(str).map(path_mapping)
        return materialized

    def test_manifest_dry_run_persists_assignments_and_fold_records(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_root = Path(temporary_directory) / "dataset"
            manifest_records = []
            for split_dir, split in (("treinamento", "train"), ("validacao", "val"), ("teste", "test")):
                per_class = 5 if split == "train" else 1
                for class_name in ("class_a", "class_b"):
                    for index in range(per_class):
                        relative_path = Path(split_dir) / class_name / f"image_{index}.jpg"
                        absolute_path = dataset_root / relative_path
                        absolute_path.parent.mkdir(parents=True, exist_ok=True)
                        absolute_path.write_bytes(f"{split}:{class_name}:{index}".encode("utf-8"))
                        source_id = f"{split}:{class_name}:{index}"
                        manifest_records.append(
                            {
                                "path": relative_path.as_posix(),
                                "split": split,
                                "class_name": class_name,
                                "source_id": source_id,
                                "role": "real",
                                "source_path": relative_path.as_posix(),
                                "generation_id": None,
                                "traditional_id": None,
                            }
                        )
            manifest_path = dataset_root / "lineage_manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {"schema_version": 2, "records": manifest_records, "adapters": [], "generation_runs": [], "traditional_runs": []}
                ),
                encoding="utf-8",
            )
            inventory = collect_dataset_inventory(dataset_root)
            manifest, runs, metadata = load_lineage_manifest(manifest_path, dataset_root)
            records = attach_manifest_to_inventory(inventory, manifest)
            plan = build_lineage_plan(
                records,
                runs,
                n_splits=5,
                seed=42,
                manifest_metadata=metadata,
            )
            audit_dir = Path(temporary_directory) / "audit"
            persist_lineage_plan(plan, audit_dir)
            self.assertTrue((audit_dir / "lineage_audit.json").is_file())
            self.assertTrue((audit_dir / "fold_assignments.csv").is_file())
            self.assertTrue((audit_dir / "fold_1" / "fold_records.csv").is_file())

    def test_real_or_traditional_generation_id_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_root, manifest_path = self.write_generation_manifest(
                Path(temporary_directory),
                synthetic_condition="no_lora",
                fit_source_ids=[],
                nonsynthetic_generation_id="forbidden",
            )
            with self.assertRaisesRegex(ValueError, "schema violation"):
                load_lineage_manifest(manifest_path, dataset_root)

    def test_no_lora_requires_empty_fit_sources_but_keeps_generation_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_root, manifest_path = self.write_generation_manifest(
                Path(temporary_directory),
                synthetic_condition="no_lora",
                fit_source_ids=["train:a"],
            )
            with self.assertRaisesRegex(ValueError, "schema violation"):
                load_lineage_manifest(manifest_path, dataset_root)

        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_root, manifest_path = self.write_generation_manifest(
                Path(temporary_directory),
                synthetic_condition="no_lora",
                fit_source_ids=[],
            )
            records, runs, _ = load_lineage_manifest(manifest_path, dataset_root)
            self.assertEqual(records.loc[records["role"] == "synthetic", "generation_id"].iloc[0], "generation:a")
            self.assertEqual(runs["generation:a"].generator_fit_source_ids, ())

    def test_lora_requires_registry_bound_fit_sources_and_generation_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_root, manifest_path = self.write_generation_manifest(
                Path(temporary_directory),
                synthetic_condition="lora",
                fit_source_ids=["train:a"],
            )
            _, runs, _ = load_lineage_manifest(manifest_path, dataset_root)
            self.assertEqual(runs["generation:a"].adapter_class_name, "class_a")

    def test_lora_inventory_accepts_content_addressed_source_alias(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_root, manifest_path = self.write_generation_manifest(
                Path(temporary_directory),
                synthetic_condition="lora",
                fit_source_ids=["train:a"],
                content_addressed_binding=True,
            )
            _, runs, _ = load_lineage_manifest(manifest_path, dataset_root)
            self.assertEqual(runs["generation:a"].generator_fit_source_ids, ("train:a",))

    def test_lora_inventory_rejects_wrong_content_addressed_source_alias(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_root, manifest_path = self.write_generation_manifest(
                Path(temporary_directory),
                synthetic_condition="lora",
                fit_source_ids=["train:a"],
                content_addressed_binding=True,
            )
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            inventory_path = Path(payload["adapters"][0]["training_dataset_inventory_path"])
            inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
            inventory["image_source_bindings"][0]["source_id"] = "portable:class_a:sha256:" + "0" * 64
            inventory_path.write_text(json.dumps(inventory), encoding="utf-8")
            payload["adapters"][0]["training_dataset_inventory_sha256"] = (
                __import__("hashlib").sha256(inventory_path.read_bytes()).hexdigest()
            )
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inventory/image bindings"):
                load_lineage_manifest(manifest_path, dataset_root)

    def test_generation_requires_all_base_component_hashes(self) -> None:
        for missing_key in ("base_model_sha256", "text_encoder_sha256", "vae_sha256"):
            with self.subTest(missing_key=missing_key), tempfile.TemporaryDirectory() as temporary_directory:
                dataset_root, manifest_path = self.write_generation_manifest(
                    Path(temporary_directory),
                    synthetic_condition="no_lora",
                    fit_source_ids=[],
                )
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                payload["generation_runs"][0].pop(missing_key)
                manifest_path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "schema violation"):
                    load_lineage_manifest(manifest_path, dataset_root)

    def test_lora_rejects_empty_fit_source_registry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_root, manifest_path = self.write_generation_manifest(
                Path(temporary_directory),
                synthetic_condition="lora",
                fit_source_ids=["train:a"],
            )
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload["adapters"][0]["fit_source_ids"] = []
            payload["generation_runs"][0]["generator_fit_source_ids"] = []
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema violation"):
                load_lineage_manifest(manifest_path, dataset_root)

    def test_grouped_folds_use_descendants_only_for_train_and_real_only_for_validation(self) -> None:
        records, generation_runs = make_records()
        plan = build_lineage_plan(
            records,
            generation_runs,
            n_splits=5,
            seed=42,
            check_real_hashes=False,
        )
        self.assertEqual(len(plan.folds), 5)
        held_out: set[str] = set()
        for fold in plan.folds:
            train_records = records.loc[list(fold.train_positions)]
            validation_records = records.loc[list(fold.validation_positions)]
            self.assertFalse(set(fold.train_source_ids) & set(fold.validation_source_ids))
            self.assertEqual(set(validation_records["role"]), {"real"})
            self.assertTrue(set(train_records["source_id"]).issubset(set(fold.train_source_ids)))
            self.assertTrue((train_records["role"] == "synthetic").any())
            held_out.update(fold.validation_source_ids)
        expected = set(records.loc[(records["split"] == "train") & (records["role"] == "real"), "source_id"])
        self.assertEqual(held_out, expected)

    def test_fixed_generator_overlap_is_reported_as_conditional(self) -> None:
        records, generation_runs = make_records(class_level_generator=True)
        plan = build_lineage_plan(
            records,
            generation_runs,
            n_splits=5,
            seed=42,
            check_real_hashes=False,
        )
        self.assertEqual(plan.audit["cv_interpretation"], "conditional_on_fixed_generator")
        self.assertFalse(plan.audit["end_to_end_independent_cv"])
        self.assertEqual(plan.audit["conditional_generator_folds"], [1, 2, 3, 4, 5])

    def test_strict_generator_fold_isolation_rejects_overlap(self) -> None:
        records, generation_runs = make_records(class_level_generator=True)
        with self.assertRaisesRegex(ValueError, "held-out real sources"):
            build_lineage_plan(
                records,
                generation_runs,
                n_splits=5,
                seed=42,
                check_real_hashes=False,
                strict_generator_fold_isolation=True,
            )

    def test_fold_scoped_generator_runs_are_supported(self) -> None:
        records, _ = make_records()
        records = records[records["role"] == "real"].reset_index(drop=True)
        assignment_plan = build_lineage_plan(
            records,
            {},
            n_splits=5,
            seed=42,
            check_real_hashes=False,
        )
        synthetic_rows: list[dict[str, object]] = []
        generation_runs: dict[str, GenerationRun] = {}
        roots = records.set_index("source_id")
        for fold in assignment_plan.folds:
            generation_id = f"fold_generator:{fold.fold}"
            generation_runs[generation_id] = GenerationRun(
                generation_id,
                fold.train_source_ids,
                validation_fold=fold.fold,
            )
            for source_id in fold.train_source_ids:
                root = roots.loc[source_id]
                synthetic_rows.append(
                    {
                        "path": f"/dataset/train/{root['class_name']}/{generation_id}_{source_id}.png",
                        "split": "train",
                        "class_name": root["class_name"],
                        "source_id": source_id,
                        "role": "synthetic",
                        "source_path": root["path"],
                        "generation_id": generation_id,
                        "traditional_id": None,
                    }
                )
        records = pd.concat([records, pd.DataFrame(synthetic_rows)], ignore_index=True)
        plan = build_lineage_plan(
            records,
            generation_runs,
            n_splits=5,
            seed=42,
            check_real_hashes=False,
        )
        for fold in plan.folds:
            self.assertEqual(set(fold.generation_ids), {f"fold_generator:{fold.fold}"})
        self.assertEqual(plan.audit["cv_interpretation"], "end_to_end_independent")
        self.assertTrue(plan.audit["end_to_end_independent_cv"])

    def test_external_descendant_is_rejected(self) -> None:
        records, generation_runs = make_records()
        external_index = records.index[records["split"] == "val"][0]
        descendant = records.loc[external_index].copy()
        descendant["path"] = str(descendant["path"]).replace("real.jpg", "traditional.jpg")
        descendant["role"] = "traditional"
        records = pd.concat([records, descendant.to_frame().T], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "external val/test must be real-only"):
            validate_lineage(records, generation_runs, check_real_hashes=False)

    def test_external_source_in_generator_fit_is_fatal(self) -> None:
        records, generation_runs = make_records()
        generation_id = next(iter(generation_runs))
        original_run = generation_runs[generation_id]
        external_source_id = str(records.loc[records["split"] == "val", "source_id"].iloc[0])
        generation_runs[generation_id] = GenerationRun(
            generation_id,
            tuple([*original_run.generator_fit_source_ids, external_source_id]),
        )
        with self.assertRaisesRegex(ValueError, "only to real training sources"):
            validate_lineage(records, generation_runs, check_real_hashes=False)

    def test_derived_content_identical_to_external_image_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            records, generation_runs = make_records()
            records = self.materialize_unique_records(records, Path(temporary_directory))
            synthetic_path = Path(records.loc[records["role"] == "synthetic", "path"].iloc[0])
            external_path = Path(records.loc[records["split"] == "val", "path"].iloc[0])
            synthetic_path.write_bytes(external_path.read_bytes())
            with self.assertRaisesRegex(ValueError, "across fixed splits"):
                validate_lineage(records, generation_runs, check_real_hashes=True)

    def test_byte_identical_training_descendants_are_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            records, generation_runs = make_records()
            records = self.materialize_unique_records(records, Path(temporary_directory))
            synthetic_paths = [Path(path) for path in records.loc[records["role"] == "synthetic", "path"].iloc[:2]]
            synthetic_paths[1].write_bytes(synthetic_paths[0].read_bytes())
            with self.assertRaisesRegex(ValueError, "repeated within training"):
                validate_lineage(records, generation_runs, check_real_hashes=True)

    def test_content_fingerprint_changes_when_any_file_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            records, generation_runs = make_records()
            records = self.materialize_unique_records(records, Path(temporary_directory))
            first = validate_lineage(records, generation_runs, check_real_hashes=True)
            changed_path = Path(records["path"].iloc[0])
            changed_path.write_bytes(b"changed-but-still-unique")
            second = validate_lineage(records, generation_runs, check_real_hashes=True)
            self.assertNotEqual(
                first["dataset_content_fingerprint"], second["dataset_content_fingerprint"]
            )
            self.assertEqual(first["content"]["file_count"], len(records))

    def test_sha256_cache_reuses_verified_hardlink_and_invalidates_on_stat_change(self) -> None:
        from lineage_cv import sha256_file

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "source.bin"
            linked = root / "linked.bin"
            source.write_bytes(b"first")
            os.link(source, linked)
            first = sha256_file(source)
            self.assertEqual(sha256_file(linked), first)
            old_mtime = source.stat().st_mtime_ns
            linked.write_bytes(b"other")
            os.utime(source, ns=(old_mtime + 1_000_000_000, old_mtime + 1_000_000_000))
            self.assertNotEqual(sha256_file(source), first)

    def test_lora_adapter_cannot_be_bound_to_fit_sources_from_another_class(self) -> None:
        records, generation_runs = make_records()
        class_a_run_id = str(
            records.loc[
                (records["role"] == "synthetic") & (records["class_name"] == "class_a"),
                "generation_id",
            ].iloc[0]
        )
        class_b_source = str(
            records.loc[
                (records["role"] == "real")
                & (records["split"] == "train")
                & (records["class_name"] == "class_b"),
                "source_id",
            ].iloc[0]
        )
        generation_runs[class_a_run_id] = GenerationRun(
            generation_id=class_a_run_id,
            generator_fit_source_ids=(class_b_source,),
            adapter_condition="lora",
            adapter_id="class_a_adapter",
            adapter_class_name="class_a",
            pool_ratio="1:1",
            generation_seed=42,
            workflow_sha256="0" * 64,
            checkpoint_sha256="1" * 64,
        )
        with self.assertRaisesRegex(ValueError, "fit-source classes"):
            validate_lineage(records, generation_runs, check_real_hashes=False)


if __name__ == "__main__":
    unittest.main()
