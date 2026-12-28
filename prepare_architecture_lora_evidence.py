#!/usr/bin/env python3
"""Freeze and verify adapter evidence for the corrected architecture LoRA pool."""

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

from lineage_cv import IMAGE_EXTENSIONS, sha256_file
from materialize_lineage_manifest import portable_path


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def load_wrapper(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("architecture_evidence_wrapper", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import wrapper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.configure_core()
    return module


def write_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != rendered:
            raise RuntimeError(f"Refusing to replace different frozen evidence: {path}")
        return
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.write(rendered)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def configured_dataset_folder(config_path: Path) -> tuple[str, Path, set[str]]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    try:
        datasets = config["config"]["process"][0]["datasets"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(f"Malformed ai-toolkit dataset configuration: {config_path}") from error
    if not isinstance(datasets, list) or len(datasets) != 1:
        raise ValueError(f"Expected exactly one configured dataset folder: {config_path}")
    raw = str(datasets[0].get("folder_path", "")).strip()
    resolved = portable_path(raw).resolve()
    if not raw or not resolved.is_dir():
        raise FileNotFoundError(f"Configured adapter dataset folder is missing: {raw} -> {resolved}")
    caption_ext = str(datasets[0].get("caption_ext", "")).strip().lower()
    caption_extensions = {
        caption_ext if caption_ext.startswith(".") else f".{caption_ext}"
    } if caption_ext else set()
    return raw, resolved, caption_extensions


def build_inventory(module: Any, spec: Any, config_path: Path) -> dict[str, Any]:
    configured_raw, configured_root, caption_extensions = configured_dataset_folder(config_path)
    configured_images = sorted(
        path for path in configured_root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    authoritative_images = sorted(
        path for path in spec.train25_reference_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(configured_images) != 114 or len(authoritative_images) != 114:
        raise ValueError(
            f"{spec.slug}: expected 114 configured and authoritative training images; "
            f"found {len(configured_images)} and {len(authoritative_images)}"
        )
    configured_hashes = {sha256_file(path) for path in configured_images}
    authoritative_hashes = {sha256_file(path) for path in authoritative_images}
    if len(configured_hashes) != 114 or configured_hashes != authoritative_hashes:
        raise ValueError(
            f"{spec.slug}: configured LoRA fitting bytes differ from the authoritative outer train split"
        )

    files: list[dict[str, str]] = []
    bindings: list[dict[str, str]] = []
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
        files.append(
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
            bindings.append(
                {
                    "relative_path": relative,
                    "sha256": digest,
                    "source_id": f"architecture:{spec.slug}:sha256:{digest}",
                }
            )
    return {
        "configured_folder_path": configured_raw,
        "files": files,
        "image_source_bindings": bindings,
        "resolved_folder_path": str(configured_root),
        "schema_version": 1,
    }


def prepare(wrapper_path: Path, ai_toolkit_output: Path, output_dir: Path) -> dict[str, Any]:
    wrapper_path = wrapper_path.expanduser().resolve()
    ai_toolkit_output = ai_toolkit_output.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    module = load_wrapper(wrapper_path)
    adapters: dict[str, dict[str, str]] = {}
    pool_identity_adapters: dict[str, Any] = {}
    for spec in module.CLASSES:
        artifact_name = Path(spec.source_lora).stem
        artifact_root = ai_toolkit_output / artifact_name
        checkpoint_path = artifact_root / spec.source_lora
        config_path = artifact_root / "config.yaml"
        installed_path = module.core.COMFY_LORA_DIR / spec.source_lora
        for required in (checkpoint_path, config_path, installed_path):
            if not required.is_file():
                raise FileNotFoundError(required)
        checkpoint_sha256 = sha256_file(checkpoint_path)
        if checkpoint_sha256 != sha256_file(installed_path):
            raise ValueError(f"{spec.slug}: installed ComfyUI LoRA differs from the trained checkpoint")
        inventory = build_inventory(module, spec, config_path)
        inventory_path = output_dir / f"{spec.slug}_adapter_training_inventory.json"
        write_atomic(inventory_path, inventory)
        adapter_id = f"adapter:sha256:{checkpoint_sha256}"
        adapters[spec.slug] = {
            "adapter_id": adapter_id,
            "checkpoint_path": str(checkpoint_path),
            "training_config_path": str(config_path),
            "training_dataset_inventory_path": str(inventory_path),
            "trainer_revision": module.core.TRAINER_REVISION,
        }
        pool_identity_adapters[spec.slug] = {
            "adapter_id": adapter_id,
            "checkpoint_sha256": checkpoint_sha256,
            "fit_source_ids": sorted(item["source_id"] for item in inventory["image_source_bindings"]),
        }

    component_paths = {
        role: Path(path).expanduser().resolve()
        for role, path in module.core.BASE_COMPONENT_PATHS.items()
    }
    for path in component_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    pool_payload = {
        "domain": "architecture",
        "adapter_condition": "lora",
        "pool_ratio": "10:1",
        "components": {role: sha256_file(path) for role, path in component_paths.items()},
        "adapters": pool_identity_adapters,
    }
    pool_id = f"generation-pool:sha256:{hashlib.sha256(canonical(pool_payload)).hexdigest()}"
    evidence = {
        "schema_version": 1,
        "pool_id": pool_id,
        "pool_ratio": "10:1",
        "base_model_path": str(component_paths["base_model"]),
        "text_encoder_path": str(component_paths["text_encoder"]),
        "vae_path": str(component_paths["vae"]),
        "entrypoint_path": str(wrapper_path),
        "imported_core_path": str(Path(module.CORE_PATH).resolve()),
        "adapters": adapters,
    }
    evidence_path = output_dir / "architecture_lora_evidence.json"
    write_atomic(evidence_path, evidence)
    return {
        "evidence_path": str(evidence_path),
        "evidence_sha256": sha256_file(evidence_path),
        "pool_id": pool_id,
        "adapter_count": len(adapters),
        "verified_training_images": sum(
            len(value["fit_source_ids"]) for value in pool_identity_adapters.values()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrapper", required=True)
    parser.add_argument("--ai-toolkit-output", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(Path(args.wrapper), Path(args.ai_toolkit_output), Path(args.output_dir)),
            indent=2,
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
