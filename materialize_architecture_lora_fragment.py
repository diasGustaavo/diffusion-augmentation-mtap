#!/usr/bin/env python3
"""Create the audited schema-v2 fragment for the 5,700 architectural LoRA PNGs.

The source allow-list and embedded workflow checks are delegated to the hardened
architecture wrapper passed with ``--wrapper``.  That wrapper accepts only the
first 1,140 baroque/modernist/neogothic items, the deduplicated first complete
eclectic sequence, and ``neoclassic_fixed_*``; legacy ``neoclassic_*`` and later
retries never enter this fragment.

No filename is used to infer a real ancestor.  The wrapper exposes the exact
reference selected by ComfyUI's loop, and both reference and PNG bytes are
hashed.  Adapter evidence must bind checkpoint, ai-toolkit config, the actual
configured-folder inventory, and trainer revision.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

from lineage_cv import IMAGE_EXTENSIONS, load_lineage_manifest, sha256_file, validate_lineage
from materialize_lineage_manifest import portable_path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("architecture_lora_source_audit", path)
    require(spec is not None and spec.loader is not None, f"Could not import wrapper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def evidence_file(raw: object, evidence_path: Path, label: str) -> Path:
    require(isinstance(raw, str) and bool(raw.strip()), f"Evidence lacks {label}.")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = evidence_path.parent / path
    path = path.resolve()
    require(path.is_file(), f"Evidence {label} is missing: {path}")
    return path


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def nested_values_for_keys(value: Any, keys: set[str]) -> list[Any]:
    values: list[Any] = []
    if isinstance(value, dict):
        for key, nested in value.items():
            if str(key) in keys:
                values.append(nested)
            values.extend(nested_values_for_keys(nested, keys))
    elif isinstance(value, list):
        for nested in value:
            values.extend(nested_values_for_keys(nested, keys))
    return values


def unique_prompt_scalar(prompt: Any, keys: set[str], label: str) -> Any:
    candidates = [
        value
        for value in nested_values_for_keys(prompt, keys)
        if isinstance(value, (str, int, float)) and not isinstance(value, bool)
    ]
    normalized = {str(value): value for value in candidates}
    require(len(normalized) == 1, f"Embedded workflow has non-unique/missing {label}: {candidates}")
    return next(iter(normalized.values()))


def validate_training_inventory(
    config_path: Path,
    inventory_path: Path,
    reference_by_source: dict[str, Path],
    class_slug: str,
) -> None:
    """Bind the adapter config and captured folder inventory to outer train bytes."""

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    try:
        datasets = config["config"]["process"][0]["datasets"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(f"{class_slug}: malformed ai-toolkit training config") from error
    require(
        isinstance(datasets, list) and len(datasets) == 1,
        f"{class_slug}: adapter config must contain exactly one dataset folder.",
    )
    configured_raw = str(datasets[0].get("folder_path", "")).strip()
    configured_root = portable_path(configured_raw).resolve()
    require(configured_root.is_dir(), f"{class_slug}: configured training folder is missing.")
    caption_ext = str(datasets[0].get("caption_ext", "")).strip().lower()
    caption_extensions = {
        caption_ext if caption_ext.startswith(".") else f".{caption_ext}"
    } if caption_ext else set()

    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    require(
        isinstance(inventory, dict)
        and set(inventory)
        == {
            "configured_folder_path",
            "files",
            "image_source_bindings",
            "resolved_folder_path",
            "schema_version",
        }
        and inventory.get("schema_version") == 1,
        f"{class_slug}: training inventory is malformed.",
    )
    require(
        inventory["configured_folder_path"] == configured_raw
        and Path(str(inventory["resolved_folder_path"])).resolve() == configured_root,
        f"{class_slug}: inventory does not identify the folder frozen in the config.",
    )

    actual_files: list[dict[str, str]] = []
    actual_bindings: list[dict[str, str]] = []
    expected_source_by_hash = {
        sha256_file(reference_path): source_id
        for source_id, reference_path in reference_by_source.items()
    }
    relevant_extensions = IMAGE_EXTENSIONS | caption_extensions
    for path in sorted(
        candidate
        for candidate in configured_root.rglob("*")
        if candidate.is_file()
        and (candidate.suffix.lower() in relevant_extensions or candidate.name == ".aitk_size.json")
    ):
        relative = path.relative_to(configured_root).as_posix()
        digest = sha256_file(path)
        suffix = path.suffix.lower()
        is_image = suffix in IMAGE_EXTENSIONS
        actual_files.append(
            {
                "kind": (
                    "image"
                    if is_image
                    else "dataset_metadata"
                    if path.name == ".aitk_size.json"
                    else "caption"
                ),
                "relative_path": relative,
                "sha256": digest,
            }
        )
        if is_image:
            require(
                digest in expected_source_by_hash,
                f"{class_slug}: configured LoRA fitting image is outside outer train.",
            )
            actual_bindings.append(
                {
                    "relative_path": relative,
                    "sha256": digest,
                    "source_id": expected_source_by_hash[digest],
                }
            )
    require(
        len(actual_bindings) == len(reference_by_source) == 114
        and {item["sha256"] for item in actual_bindings} == set(expected_source_by_hash),
        f"{class_slug}: configured LoRA fitting inventory is not exactly the outer train split.",
    )
    require(
        inventory["files"] == actual_files
        and inventory["image_source_bindings"] == actual_bindings,
        f"{class_slug}: captured training inventory differs from current folder bytes.",
    )


def validate_eclectic_retry_allow_list(source_png_names: set[str]) -> None:
    require(
        "eclectic_01023_.png" not in source_png_names
        and "eclectic_01024_.png" not in source_png_names
        and "eclectic_01141_.png" in source_png_names
        and "eclectic_01142_.png" in source_png_names,
        "Eclectic deduplication changed: retries 01023/01024 must be excluded and "
        "the completing unique prompts 01141/01142 retained.",
    )


def create_fragment(wrapper_path: Path, evidence_path: Path) -> dict[str, Any]:
    wrapper_path = wrapper_path.expanduser().resolve()
    evidence_path = evidence_path.expanduser().resolve()
    require(wrapper_path.is_file(), f"Architecture wrapper is missing: {wrapper_path}")
    require(evidence_path.is_file(), f"Evidence JSON is missing: {evidence_path}")
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    required_evidence_keys = {
        "schema_version",
        "pool_id",
        "pool_ratio",
        "base_model_path",
        "text_encoder_path",
        "vae_path",
        "entrypoint_path",
        "imported_core_path",
        "adapters",
    }
    require(
        isinstance(evidence, dict)
        and set(evidence) == required_evidence_keys
        and evidence.get("schema_version") == 1,
        "Architecture LoRA evidence has missing/unexpected fields or schema version.",
    )
    require(evidence["pool_ratio"] == "10:1", "Architecture LoRA source pool must be 10:1.")
    pool_id = str(evidence["pool_id"]).strip()
    require(bool(pool_id), "Architecture LoRA evidence requires pool_id.")

    module = load_module(wrapper_path)
    module.configure_core()
    specs = tuple(module.CLASSES)
    require(len(specs) == 5, "Architecture wrapper must expose exactly five classes.")
    require(
        {spec.source_prefix for spec in specs}
        == {"baroque", "eclectic", "modernist", "neogothic", "neoclassic_fixed"},
        "Architecture wrapper allow-list changed; legacy/retry series could enter.",
    )

    base_model_path = evidence_file(evidence["base_model_path"], evidence_path, "base_model_path")
    text_encoder_path = evidence_file(
        evidence["text_encoder_path"], evidence_path, "text_encoder_path"
    )
    vae_path = evidence_file(evidence["vae_path"], evidence_path, "vae_path")
    entrypoint_path = evidence_file(evidence["entrypoint_path"], evidence_path, "entrypoint_path")
    imported_core_path = evidence_file(
        evidence["imported_core_path"], evidence_path, "imported_core_path"
    )
    require(
        sha256_file(wrapper_path) == sha256_file(entrypoint_path),
        "Evidence entrypoint must be the exact audited architecture wrapper.",
    )
    require(
        Path(module.CORE_PATH).resolve() == imported_core_path,
        "Evidence imported_core_path disagrees with the core actually imported by the wrapper.",
    )
    component_hashes = {
        "base_model_sha256": sha256_file(base_model_path),
        "text_encoder_sha256": sha256_file(text_encoder_path),
        "vae_sha256": sha256_file(vae_path),
        "entrypoint_sha256": sha256_file(entrypoint_path),
        "imported_core_sha256": sha256_file(imported_core_path),
    }
    supplied_components = {
        "base_model": base_model_path,
        "text_encoder": text_encoder_path,
        "vae": vae_path,
    }
    for role, supplied_path in supplied_components.items():
        catalog_path = Path(module.core.BASE_COMPONENT_PATHS[role]).expanduser().resolve()
        require(catalog_path.is_file(), f"Wrapper-resolved {role} component is missing: {catalog_path}")
        require(
            supplied_path == catalog_path
            or component_hashes[f"{role}_sha256"] == sha256_file(catalog_path),
            f"Evidence {role} bytes differ from the component resolved by the embedded catalog name.",
        )

    raw_adapters = evidence["adapters"]
    require(isinstance(raw_adapters, dict), "Architecture adapter evidence must be keyed by class slug.")
    require(set(raw_adapters) == {spec.slug for spec in specs}, "Adapter evidence must cover five classes exactly.")

    records: list[dict[str, Any]] = []
    adapters: list[dict[str, Any]] = []
    generation_runs: list[dict[str, Any]] = []
    seen_source_ids: set[str] = set()
    seen_pngs: set[Path] = set()
    for spec in specs:
        entries, _notes = module.discover_architecture_source_entries(spec)
        require(len(entries) == 1_140, f"{spec.slug}: expected exactly 1,140 allow-listed PNGs.")
        if spec.source_prefix == "eclectic":
            validate_eclectic_retry_allow_list({entry.source_png for entry in entries})
        reference_by_source: dict[str, Path] = {}
        for entry in entries:
            reference_path = (spec.train25_reference_dir / entry.reference_filename).resolve()
            require(reference_path.is_file(), f"Missing current real reference: {reference_path}")
            require(
                sha256_file(reference_path) == entry.reference_sha256,
                f"Reference bytes changed after embedded-workflow source audit: {reference_path}",
            )
            source_id = module.architecture_source_id(spec, entry)
            prior = reference_by_source.get(source_id)
            if prior is not None:
                require(prior == reference_path, f"{spec.slug}: source ID maps to multiple roots.")
            reference_by_source[source_id] = reference_path
        require(len(reference_by_source) == 114, f"{spec.slug}: expected 114 real roots.")

        for source_id, reference_path in sorted(reference_by_source.items()):
            require(source_id not in seen_source_ids, f"Duplicate source_id across classes: {source_id}")
            seen_source_ids.add(source_id)
            records.append(
                {
                    "path": str(reference_path),
                    "split": "train",
                    "class_name": spec.slug,
                    "source_id": source_id,
                    "role": "real",
                    "source_path": str(reference_path),
                    "generation_id": None,
                    "traditional_id": None,
                    "target_sha256": sha256_file(reference_path),
                }
            )

        adapter_evidence = raw_adapters[spec.slug]
        required_adapter_keys = {
            "adapter_id",
            "checkpoint_path",
            "training_config_path",
            "training_dataset_inventory_path",
            "trainer_revision",
        }
        require(
            isinstance(adapter_evidence, dict) and set(adapter_evidence) == required_adapter_keys,
            f"{spec.slug}: adapter evidence has missing/unexpected keys.",
        )
        checkpoint_path = evidence_file(
            adapter_evidence["checkpoint_path"], evidence_path, f"{spec.slug}.checkpoint_path"
        )
        installed_checkpoint = (module.core.COMFY_LORA_DIR / spec.source_lora).resolve()
        require(
            checkpoint_path.name == spec.source_lora,
            f"{spec.slug}: evidence checkpoint basename is not the LoRA embedded in PNG workflows.",
        )
        require(
            installed_checkpoint.is_file()
            and sha256_file(checkpoint_path) == sha256_file(installed_checkpoint),
            f"{spec.slug}: evidence checkpoint differs from the LoRA bytes loaded by ComfyUI.",
        )
        config_path = evidence_file(
            adapter_evidence["training_config_path"],
            evidence_path,
            f"{spec.slug}.training_config_path",
        )
        inventory_path = evidence_file(
            adapter_evidence["training_dataset_inventory_path"],
            evidence_path,
            f"{spec.slug}.training_dataset_inventory_path",
        )
        validate_training_inventory(
            config_path,
            inventory_path,
            reference_by_source,
            spec.slug,
        )
        adapter_id = str(adapter_evidence["adapter_id"]).strip()
        trainer_revision = str(adapter_evidence["trainer_revision"]).strip()
        require(adapter_id and trainer_revision, f"{spec.slug}: adapter id/revision cannot be empty.")
        fit_source_ids = sorted(reference_by_source)
        checkpoint_sha256 = sha256_file(checkpoint_path)
        adapters.append(
            {
                "adapter_id": adapter_id,
                "class_name": spec.slug,
                "checkpoint_sha256": checkpoint_sha256,
                "fit_source_ids": fit_source_ids,
                "training_config_sha256": sha256_file(config_path),
                "training_dataset_inventory_sha256": sha256_file(inventory_path),
                "trainer_revision": trainer_revision,
                "checkpoint_path": str(checkpoint_path),
                "training_config_path": str(config_path),
                "training_dataset_inventory_path": str(inventory_path),
            }
        )

        slot_count_by_source: dict[str, int] = {source_id: 0 for source_id in reference_by_source}
        for entry in entries:
            png_path = (module.core.OUTPUT_DIR / entry.source_png).resolve()
            require(png_path.is_file(), f"Allow-listed source PNG vanished: {png_path}")
            size, prompt = module.core.read_png_prompt(png_path)
            math_a, noise_seed, caption_seed = module.core.validate_common_graph(
                spec,
                prompt,
                expected_lora=spec.source_lora,
                expected_reference_dir=spec.old_reference_prompt_dir,
                expected_prefix=spec.source_prefix,
            )
            require(size == (1024, 1024), f"Allow-listed PNG dimensions changed: {png_path}")
            require(
                module.core.prompt_sha256(prompt) == entry.source_prompt_sha256
                and math_a == entry.math_a
                and noise_seed == entry.noise_seed
                and caption_seed == entry.caption_seed,
                f"Embedded workflow/seeds changed after source discovery: {png_path}",
            )
            require(png_path not in seen_pngs, f"PNG reused by multiple records: {png_path}")
            seen_pngs.add(png_path)
            source_id = module.architecture_source_id(spec, entry)
            slot_index = int(entry.variant_index)
            require(
                slot_index == slot_count_by_source[source_id],
                f"{spec.slug}: noncanonical per-source slot order for {png_path}.",
            )
            slot_count_by_source[source_id] += 1
            generation_slot_id = f"{source_id}:slot:{slot_index:02d}"
            guidance = float(unique_prompt_scalar(prompt, {"guidance"}, "guidance"))
            steps = int(unique_prompt_scalar(prompt, {"steps"}, "steps"))
            sampler = str(
                unique_prompt_scalar(prompt, {"sampler_name", "sampler"}, "sampler")
            )
            scheduler = "Flux2Scheduler"
            intent_payload = {
                "source_id": source_id,
                "reference_sha256": sha256_file(reference_by_source[source_id]),
                "generation_slot_id": generation_slot_id,
                "noise_seed": int(entry.noise_seed),
                "caption_seed": int(entry.caption_seed),
                "guidance": guidance,
                "steps": steps,
                "sampler": sampler,
                "scheduler": scheduler,
                "source_workflow_sha256": entry.source_prompt_sha256,
            }
            generation_intent_sha256 = hashlib.sha256(
                canonical_json(intent_payload).encode("utf-8")
            ).hexdigest()
            generation_id = f"{pool_id}:{spec.slug}:{entry.ordinal:04d}"
            records.append(
                {
                    "path": str(png_path),
                    "split": "train",
                    "class_name": spec.slug,
                    "source_id": source_id,
                    "role": "synthetic",
                    "source_path": str(reference_by_source[source_id]),
                    "generation_id": generation_id,
                    "traditional_id": None,
                    "target_sha256": sha256_file(png_path),
                }
            )
            generation_runs.append(
                {
                    "generation_id": generation_id,
                    "pool_id": pool_id,
                    "pool_ratio": "10:1",
                    "generator_fit_source_ids": fit_source_ids,
                    "adapter_condition": "lora",
                    "adapter_id": adapter_id,
                    "adapter_class_name": spec.slug,
                    "generation_slot_id": generation_slot_id,
                    "generation_intent_sha256": generation_intent_sha256,
                    "generation_seed": int(entry.noise_seed),
                    "caption_seed": int(entry.caption_seed),
                    "guidance": guidance,
                    "steps": steps,
                    "sampler": sampler,
                    "scheduler": scheduler,
                    "workflow_sha256": entry.source_prompt_sha256,
                    **component_hashes,
                    "checkpoint_sha256": checkpoint_sha256,
                }
            )
        require(
            set(slot_count_by_source.values()) == {10},
            f"{spec.slug}: each historical source must contribute exactly ten generation slots.",
        )

    require(len(records) == 6_270, "Fragment must contain 570 roots + 5,700 descendants.")
    require(len(generation_runs) == 5_700 and len(seen_pngs) == 5_700, "Synthetic inventory is incomplete.")
    payload = {
        "schema_version": 2,
        "records": records,
        "adapters": adapters,
        "generation_runs": generation_runs,
        "traditional_runs": [],
    }

    # Validate the exact contract before publishing.  target_sha256 is a
    # fragment-only assertion, so remove it in the in-memory schema check.
    schema_payload = json.loads(canonical_json(payload))
    for record in schema_payload["records"]:
        record.pop("target_sha256", None)
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as handle:
        validation_path = Path(handle.name)
        json.dump(schema_payload, handle)
    try:
        parsed_records, parsed_runs, _ = load_lineage_manifest(validation_path, Path("/"))
        validate_lineage(parsed_records, parsed_runs, check_real_hashes=True)
    finally:
        validation_path.unlink(missing_ok=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrapper", required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output_path = Path(args.output).expanduser().resolve()
    payload = create_fragment(Path(args.wrapper), Path(args.evidence))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, indent=2, ensure_ascii=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output_path)
    print(
        json.dumps(
            {
                "output": str(output_path),
                "sha256": sha256_file(output_path),
                "record_count": len(payload["records"]),
                "generation_run_count": len(payload["generation_runs"]),
                "adapter_count": len(payload["adapters"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
