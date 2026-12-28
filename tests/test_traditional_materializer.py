from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from lineage_cv import load_lineage_manifest, sha256_file
from materialize_traditional_pool import PARAMETERS, derived_seed, materialize


class TraditionalMaterializerTests(unittest.TestCase):
    def write_real_dataset(self, root: Path) -> Path:
        records = []
        for split_index, split in enumerate(("train", "val", "test")):
            relative = Path(split) / "class_a" / "real.png"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            y, x = np.indices((32, 32))
            image = np.stack(
                ((x * 7 + split_index) % 256, (y * 9 + split_index) % 256, (x * y + 11) % 256),
                axis=-1,
            ).astype(np.uint8)
            Image.fromarray(image).save(path)
            source_id = f"{split}:class_a:real"
            records.append(
                {
                    "path": relative.as_posix(),
                    "split": split,
                    "class_name": "class_a",
                    "source_id": source_id,
                    "role": "real",
                    "source_path": relative.as_posix(),
                    "generation_id": None,
                    "traditional_id": None,
                }
            )
        (root / "lineage_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "records": records,
                    "adapters": [],
                    "generation_runs": [],
                    "traditional_runs": [],
                }
            ),
            encoding="utf-8",
        )
        return root

    def test_materializes_ten_deterministic_schema_valid_descendants_per_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_root = self.write_real_dataset(root / "input")
            output_a = root / "output_a"
            output_b = root / "output_b"
            audit_a = materialize(input_root, output_a, 42)
            audit_b = materialize(input_root, output_b, 42)
            self.assertEqual(audit_a["traditional_image_count"], 10)
            self.assertEqual(audit_b["traditional_image_count"], 10)
            manifest_a = json.loads((output_a / "lineage_manifest.json").read_text(encoding="utf-8"))
            manifest_b = json.loads((output_b / "lineage_manifest.json").read_text(encoding="utf-8"))
            runs_a = sorted(manifest_a["traditional_runs"], key=lambda run: run["transformation_index"])
            runs_b = sorted(manifest_b["traditional_runs"], key=lambda run: run["transformation_index"])
            self.assertEqual(len(runs_a), 10)
            self.assertEqual(
                [run["seed"] for run in runs_a],
                [derived_seed(42, "train:class_a:real", index) for index in range(10)],
            )
            self.assertEqual(
                [run["recipe_sha256"] for run in runs_a],
                [run["recipe_sha256"] for run in runs_b],
            )
            self.assertTrue(all(run["base_seed"] == 42 for run in runs_a))
            self.assertTrue(all(run["parameters"] == PARAMETERS for run in runs_a))
            self.assertIsNone(PARAMETERS["brightness_range"])
            self.assertIsNone(PARAMETERS["contrast_range"])
            hashes_a = [
                sha256_file(output_a / record["path"])
                for record in manifest_a["records"]
                if record["role"] == "traditional"
            ]
            hashes_b = [
                sha256_file(output_b / record["path"])
                for record in manifest_b["records"]
                if record["role"] == "traditional"
            ]
            self.assertEqual(hashes_a, hashes_b)
            _, _, metadata = load_lineage_manifest(
                output_a / "lineage_manifest.json", output_a
            )
            self.assertEqual(len(metadata["traditional_runs"]), 10)


if __name__ == "__main__":
    unittest.main()
