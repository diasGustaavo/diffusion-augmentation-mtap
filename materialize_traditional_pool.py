#!/usr/bin/env python3
"""Materialize one audited 10:1 traditional pool from a strict lineage dataset."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import tensorflow as tf
from PIL import Image

from lineage_cv import (
    attach_manifest_to_inventory,
    cache_sha256_for_file,
    collect_dataset_inventory,
    load_lineage_manifest,
    sha256_file,
    validate_lineage,
)


PARAMETERS = {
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
IMPLEMENTATION_REVISION = "traditional-materializer-v1"
SEED_DERIVATION_REVISION = "sha256-base-source-index-v1"
TRANSFORMATIONS_PER_SOURCE = 10


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def derived_seed(base_seed: int, source_id: str, index: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:{source_id}:{index}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def hardlink(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    digest = sha256_file(source)
    os.link(source, destination)
    source_stat = source.stat()
    destination_stat = destination.stat()
    if (
        source_stat.st_dev != destination_stat.st_dev
        or source_stat.st_ino != destination_stat.st_ino
    ):
        raise RuntimeError(f"Not a hardlink: {destination}")
    cache_sha256_for_file(source, digest, source_stat)
    cache_sha256_for_file(destination, digest, destination_stat)


def save_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, indent=2, ensure_ascii=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def materialize(input_root: Path, output_root: Path, base_seed: int) -> dict[str, Any]:
    input_root = input_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    input_manifest_path = input_root / "lineage_manifest.json"
    if output_root.exists() and any(output_root.iterdir()):
        raise RuntimeError(f"Output must be new/empty: {output_root}")
    raw_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
    manifest_records, generation_runs, metadata = load_lineage_manifest(
        input_manifest_path, input_root
    )
    inventory = collect_dataset_inventory(input_root)
    attached = attach_manifest_to_inventory(inventory, manifest_records)
    validate_lineage(attached, generation_runs, check_real_hashes=True)
    if any(record.get("role") == "traditional" for record in raw_manifest["records"]):
        raise ValueError("Input already contains traditional descendants; use a pristine full pool.")

    implementation_path = Path(__file__).resolve()
    implementation_sha256 = sha256_file(implementation_path)
    recipe_contract = {
        "parameters": PARAMETERS,
        "base_seed": base_seed,
        "seed_derivation_revision": SEED_DERIVATION_REVISION,
    }
    recipe_sha256 = canonical_sha256(recipe_contract)
    software_versions = {
        "tensorflow": tf.__version__,
        "keras": importlib.metadata.version("keras"),
        "numpy": np.__version__,
        "Pillow": importlib.metadata.version("pillow"),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    for row in attached.sort_values("path").itertuples(index=False):
        source = Path(str(row.path))
        relative = source.relative_to(input_root)
        hardlink(source, output_root / relative)

    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=PARAMETERS["rotation_range_degrees"],
        width_shift_range=PARAMETERS["width_shift_range_fraction"],
        height_shift_range=PARAMETERS["height_shift_range_fraction"],
        shear_range=PARAMETERS["shear_range"],
        zoom_range=PARAMETERS["zoom_range"],
        horizontal_flip=PARAMETERS["horizontal_flip"],
        fill_mode=PARAMETERS["fill_mode"],
        brightness_range=None,
    )
    output_records = [dict(record) for record in raw_manifest["records"]]
    traditional_runs: list[dict[str, Any]] = []
    train_real = attached[
        (attached["split"] == "train") & (attached["role"] == "real")
    ].sort_values(["class_name", "source_id", "path"], kind="stable")
    for row in train_real.itertuples(index=False):
        input_path = Path(str(row.path))
        relative_source = input_path.relative_to(input_root).as_posix()
        with Image.open(input_path) as image:
            source_array = np.asarray(image.convert("RGB"), dtype=np.float32)
        for index in range(TRANSFORMATIONS_PER_SOURCE):
            seed = derived_seed(base_seed, str(row.source_id), index)
            transformed = datagen.random_transform(source_array, seed=seed)
            name_digest = hashlib.sha256(
                f"{row.source_id}:{index}:{seed}:{recipe_sha256}".encode()
            ).hexdigest()[:20]
            relative_target = Path("train") / str(row.class_name) / f"trad_{name_digest}.png"
            target_path = output_root / relative_target
            target_path.parent.mkdir(parents=True, exist_ok=True)
            if target_path.exists():
                raise RuntimeError(f"Traditional target collision: {target_path}")
            Image.fromarray(np.clip(np.rint(transformed), 0, 255).astype(np.uint8)).save(
                target_path, format="PNG", optimize=False, compress_level=6
            )
            traditional_id = f"trad:{row.source_id}:{index:02d}:{recipe_sha256[:12]}"
            output_records.append(
                {
                    "path": relative_target.as_posix(),
                    "split": "train",
                    "class_name": str(row.class_name),
                    "source_id": str(row.source_id),
                    "role": "traditional",
                    "source_path": relative_source,
                    "generation_id": None,
                    "traditional_id": traditional_id,
                }
            )
            traditional_runs.append(
                {
                    "traditional_id": traditional_id,
                    "source_id": str(row.source_id),
                    "class_name": str(row.class_name),
                    "transformation_index": index,
                    "seed": seed,
                    "base_seed": base_seed,
                    "seed_derivation_revision": SEED_DERIVATION_REVISION,
                    "recipe_sha256": recipe_sha256,
                    "implementation_sha256": implementation_sha256,
                    "implementation_revision": IMPLEMENTATION_REVISION,
                    "implementation_path": str(implementation_path),
                    "software_versions": software_versions,
                    "parameters": PARAMETERS,
                }
            )

    output_manifest = {
        **{
            key: value
            for key, value in raw_manifest.items()
            if key
            not in {
                "records",
                "traditional_runs",
                "dataset_condition",
                "parent_manifest_sha256",
            }
        },
        "schema_version": 2,
        "parent_manifest_sha256": metadata["manifest_sha256"],
        "records": output_records,
        "traditional_runs": traditional_runs,
    }
    output_manifest_path = output_root / "lineage_manifest.json"
    save_json_atomic(output_manifest_path, output_manifest)
    output_inventory = collect_dataset_inventory(output_root)
    output_manifest_records, output_generation_runs, output_metadata = load_lineage_manifest(
        output_manifest_path, output_root
    )
    output_attached = attach_manifest_to_inventory(output_inventory, output_manifest_records)
    output_audit = validate_lineage(
        output_attached, output_generation_runs, check_real_hashes=True
    )
    audit = {
        "schema_version": 1,
        "input_root": str(input_root),
        "input_manifest_sha256": metadata["manifest_sha256"],
        "output_root": str(output_root),
        "output_manifest_sha256": output_metadata["manifest_sha256"],
        "dataset_content_fingerprint": output_audit["dataset_content_fingerprint"],
        "real_train_source_count": len(train_real),
        "traditional_image_count": len(traditional_runs),
        "recipe_sha256": recipe_sha256,
        "implementation_sha256": implementation_sha256,
        "implementation_revision": IMPLEMENTATION_REVISION,
        "transformations_per_source": TRANSFORMATIONS_PER_SOURCE,
        "base_seed": base_seed,
        "seed_derivation_revision": SEED_DERIVATION_REVISION,
        "brightness_and_contrast_disabled": True,
        "nested_prefixes_available": [2, 5, 10],
        "software_versions": software_versions,
    }
    save_json_atomic(output_root / "traditional_pool_audit.json", audit)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(
        json.dumps(
            materialize(Path(args.input_root), Path(args.output_root), args.seed),
            indent=2,
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
