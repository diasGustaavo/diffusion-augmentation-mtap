from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from lineage_cv import (
    attach_manifest_to_inventory,
    collect_dataset_inventory,
    create_all_real_manifest,
    load_lineage_manifest,
    validate_lineage,
)
from materialize_lineage_manifest import (
    materialize_manifest,
    portable_path,
    resolve_fragment_path,
)


class MaterializeManifestTests(unittest.TestCase):
    def test_windows_paths_are_resolved_to_wsl_mounts(self) -> None:
        self.assertEqual(
            portable_path(r"A:\campaign\config.yaml"),
            Path("/mnt/a/campaign/config.yaml"),
        )
        self.assertEqual(
            portable_path(r"D:/ComfyUI/output/image.png"),
            Path("/mnt/d/ComfyUI/output/image.png"),
        )
        self.assertEqual(
            portable_path(r"\\wsl.localhost\Ubuntu\home\guga\artifact.json"),
            Path("/home/guga/artifact.json"),
        )

    def test_fragment_path_resolves_a_shared_symlink_parent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            actual = root / "actual"
            actual.mkdir()
            image = actual / "image.png"
            image.write_bytes(b"image")
            linked_parent = root / "linked"
            linked_parent.symlink_to(actual, target_is_directory=True)
            self.assertEqual(
                resolve_fragment_path(root / "fragment.json", root, str(linked_parent / image.name)),
                image,
            )

    def test_hash_maps_fragment_ids_classes_and_external_output_into_target(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            real_root = root / "real"
            target_root = root / "target"
            class_name = "01 - Class A"
            for split in ("train", "val", "test"):
                real_path = real_root / split / class_name / f"{split}.jpg"
                real_path.parent.mkdir(parents=True, exist_ok=True)
                real_path.write_bytes(f"real:{split}".encode())
                target_path = target_root / split / class_name / f"{split}.jpg"
                target_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(real_path, target_path)

            real_manifest = root / "real_manifest.json"
            create_all_real_manifest(real_root, real_manifest)
            generator_output = root / "comfy" / "generated.png"
            generator_output.parent.mkdir()
            generator_output.write_bytes(b"unique-synthetic-output")
            target_synthetic = target_root / "train" / class_name / "copied_name.png"
            shutil.copy2(generator_output, target_synthetic)

            source_path = real_root / "train" / class_name / "train.jpg"
            fragment = {
                "schema_version": 2,
                "records": [
                    {
                        "path": str(source_path),
                        "split": "train",
                        "class_name": "class_a_slug",
                        "source_id": "generalist:class_a_slug:sha256:source",
                        "role": "real",
                        "source_path": str(source_path),
                        "generation_id": None,
                        "traditional_id": None,
                    },
                    {
                        "path": str(generator_output),
                        "split": "train",
                        "class_name": "class_a_slug",
                        "source_id": "generalist:class_a_slug:sha256:source",
                        "role": "synthetic",
                        "source_path": str(source_path),
                        "generation_id": "generation:one",
                        "traditional_id": None,
                    },
                ],
                "adapters": [],
                "generation_runs": [
                    {
                        "generation_id": "generation:one",
                        "pool_id": "architecture_no_lora_full",
                        "pool_ratio": "10:1",
                        "generator_fit_source_ids": [],
                        "adapter_condition": "no_lora",
                        "adapter_id": None,
                        "adapter_class_name": None,
                        "generation_slot_id": "generalist:class_a_slug:slot:00",
                        "generation_intent_sha256": "6" * 64,
                        "generation_seed": 42,
                        "caption_seed": 43,
                        "guidance": 3.5,
                        "steps": 20,
                        "sampler": "euler",
                        "scheduler": "simple",
                        "workflow_sha256": "0" * 64,
                        "entrypoint_sha256": "5" * 64,
                        "runtime_stack_identity_sha256": "7" * 64,
                        "imported_core_sha256": None,
                        "base_model_sha256": "2" * 64,
                        "text_encoder_sha256": "3" * 64,
                        "vae_sha256": "4" * 64,
                        "checkpoint_sha256": None,
                    }
                ],
                "traditional_runs": [],
            }
            fragment_path = root / "fragment.json"
            fragment_path.write_text(json.dumps(fragment), encoding="utf-8")
            output_path = target_root / "lineage_manifest.json"
            audit = materialize_manifest(
                dataset_root=target_root,
                real_root=real_root,
                real_manifest_path=real_manifest,
                fragment_paths=[fragment_path],
                output_path=output_path,
            )
            manifest, runs, _ = load_lineage_manifest(output_path, target_root)
            records = attach_manifest_to_inventory(collect_dataset_inventory(target_root), manifest)
            validate_lineage(records, runs, check_real_hashes=True)
            synthetic = records[records["role"] == "synthetic"].iloc[0]
            self.assertEqual(synthetic["class_name"], class_name)
            self.assertTrue(str(synthetic["source_id"]).startswith("train:"))
            self.assertEqual(synthetic["generation_id"], "generation:one")
            self.assertEqual(
                runs["generation:one"].runtime_stack_identity_sha256,
                "7" * 64,
            )
            self.assertEqual(audit["record_count"], 4)

            fragment["records"][1]["class_name"] = "neogothic_wrong_class"
            fragment_path.write_text(json.dumps(fragment), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "class disagrees"):
                materialize_manifest(
                    dataset_root=target_root,
                    real_root=real_root,
                    real_manifest_path=real_manifest,
                    fragment_paths=[fragment_path],
                    output_path=root / "must_not_publish.json",
                )


if __name__ == "__main__":
    unittest.main()
