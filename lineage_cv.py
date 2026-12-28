"""Leakage-safe lineage manifests and grouped cross-validation plans.

The manifest deliberately does not guess ancestry from filenames.  Relative paths
are resolved against ``dataset_root`` and every image in train/val/test must have
exactly one record.

Schema (JSON)::

    {
      "schema_version": 2,
      "records": [
        {
          "path": "train/class/image.jpg",
          "split": "train",
          "class_name": "class",
          "source_id": "class:image",
          "role": "real",
          "source_path": "train/class/image.jpg",
          "generation_id": null
        }
      ],
      "adapters": [
        {
          "adapter_id": "lora-class-v1",
          "class_name": "class",
          "checkpoint_sha256": "<64 hexadecimal characters>",
          "fit_source_ids": ["class:image"]
        }
      ],
      "generation_runs": [
        {
          "generation_id": "fold-1-class",
          "generator_fit_source_ids": ["class:image"],
          "adapter_condition": "lora",
          "adapter_id": "lora-class-v1",
          "adapter_class_name": "class",
          "ratio": "5:1",
          "generation_seed": 42,
          "workflow_sha256": "<64 hexadecimal characters>",
          "checkpoint_sha256": "<64 hexadecimal characters>",
          "validation_fold": 1
        }
      ]
    }

``role`` is one of ``real``, ``synthetic`` or ``traditional``.  A descendant
shares the ``source_id`` of exactly one real source.  Synthetic records also
name a generation run.  ``generator_fit_source_ids`` is the complete set of real images
used to fit/condition any data-adapted generator component (for example a
LoRA).  An empty list is valid for a frozen, non-data-adapted generator.  A
``validation_fold`` scopes fold-specific generator outputs to that fold.  Omit
it only when the run is safe for every fold in which its source is in training.
Schema v2 binds every LoRA run to an adapter registry entry, class, checkpoint
hash and exact fit-source set; a cross-class adapter/reference mismatch is fatal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from typing import Any, Iterable

import pandas as pd
import yaml
from jsonschema import Draft202012Validator
from sklearn.model_selection import StratifiedGroupKFold


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_WINDOWS_DRIVE_PATH = re.compile(r"^([A-Za-z]):[\\\\/](.*)$")
_WSL_UNC_PATH = re.compile(
    r"^\\\\wsl(?:\.localhost|\$)\\[^\\]+\\(.*)$", re.IGNORECASE
)
SPLIT_ALIASES = {
    "train": ("train", "treinamento"),
    "val": ("val", "validation", "validacao"),
    "test": ("test", "teste"),
}
SPLIT_NORMALIZATION = {
    alias: canonical
    for canonical, aliases in SPLIT_ALIASES.items()
    for alias in aliases
}
ALLOWED_ROLES = {"real", "synthetic", "traditional"}
DERIVED_ROLES = {"synthetic", "traditional"}
REQUIRED_RECORD_FIELDS = {"path", "split", "class_name", "source_id", "role"}


def portable_evidence_path(raw_path: object) -> Path:
    """Map Windows evidence paths to their native WSL locations."""

    raw = str(raw_path).strip()
    drive_match = _WINDOWS_DRIVE_PATH.fullmatch(raw)
    if os.name != "nt" and drive_match is not None:
        drive, remainder = drive_match.groups()
        return Path("/mnt") / drive.lower() / Path(*PureWindowsPath(remainder).parts)
    unc_match = _WSL_UNC_PATH.fullmatch(raw)
    if os.name != "nt" and unc_match is not None:
        return Path("/") / Path(*PureWindowsPath(unc_match.group(1)).parts)
    return Path(raw).expanduser()


@dataclass(frozen=True)
class FoldPlan:
    fold: int
    train_source_ids: tuple[str, ...]
    validation_source_ids: tuple[str, ...]
    train_positions: tuple[int, ...]
    validation_positions: tuple[int, ...]
    generation_ids: tuple[str, ...]
    audit: dict[str, Any]


@dataclass(frozen=True)
class LineagePlan:
    records: pd.DataFrame
    folds: tuple[FoldPlan, ...]
    assignment: pd.DataFrame
    audit: dict[str, Any]
    fingerprint: str


@dataclass(frozen=True)
class GenerationRun:
    generation_id: str
    generator_fit_source_ids: tuple[str, ...]
    pool_id: str = ""
    pool_ratio: str = ""
    validation_fold: int | None = None
    adapter_condition: str | None = None
    adapter_id: str | None = None
    adapter_class_name: str | None = None
    generation_slot_id: str | None = None
    generation_intent_sha256: str | None = None
    generation_seed: int | None = None
    caption_seed: int | None = None
    guidance: float | None = None
    steps: int | None = None
    sampler: str | None = None
    scheduler: str | None = None
    workflow_sha256: str | None = None
    entrypoint_sha256: str | None = None
    runtime_stack_identity_sha256: str | None = None
    imported_core_sha256: str | None = None
    base_model_sha256: str | None = None
    text_encoder_sha256: str | None = None
    vae_sha256: str | None = None
    checkpoint_sha256: str | None = None


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def expected_traditional_seed(base_seed: int, source_id: str, transformation_index: int) -> int:
    digest = hashlib.sha256(
        f"{base_seed}:{source_id}:{transformation_index}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big")


def _nested_values_for_key(value: Any, target_key: str) -> list[Any]:
    found: list[Any] = []
    if isinstance(value, dict):
        for key, nested in value.items():
            if str(key) == target_key:
                found.append(nested)
            found.extend(_nested_values_for_key(nested, target_key))
    elif isinstance(value, list):
        for nested in value:
            found.extend(_nested_values_for_key(nested, target_key))
    return found


def _nested_key_values(value: Any) -> list[tuple[str, Any]]:
    found: list[tuple[str, Any]] = []
    if isinstance(value, dict):
        for key, nested in value.items():
            found.append((str(key), nested))
            found.extend(_nested_key_values(nested))
    elif isinstance(value, list):
        for nested in value:
            found.extend(_nested_key_values(nested))
    return found


def _validate_adapter_training_inventory(
    adapter: dict[str, Any], records: pd.DataFrame
) -> None:
    """Bind ai-toolkit config, actual consumed files, and fit source roots."""

    config_path = Path(str(adapter["training_config_path"]))
    inventory_path = Path(str(adapter["training_dataset_inventory_path"]))
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    required_inventory_keys = {
        "schema_version",
        "configured_folder_path",
        "resolved_folder_path",
        "files",
        "image_source_bindings",
    }
    if not isinstance(inventory, dict) or set(inventory) != required_inventory_keys:
        raise ValueError(
            f"Adapter {adapter['adapter_id']} training inventory has an unsupported contract."
        )
    if inventory.get("schema_version") != 1:
        raise ValueError(f"Adapter {adapter['adapter_id']} training inventory must use schema_version=1.")
    configured_folder = str(inventory.get("configured_folder_path", ""))
    configured_folder_values = [
        str(value) for value in _nested_values_for_key(config, "folder_path")
    ]
    if (
        not configured_folder
        or len(configured_folder_values) != 1
        or configured_folder_values[0] != configured_folder
    ):
        raise ValueError(
            f"Adapter {adapter['adapter_id']} requires exactly one config folder_path, equal to inventory."
        )
    # Current ai-toolkit configurations declare null masks/controls.  Reject an
    # unhandled auxiliary input instead of silently omitting it from evidence.
    for key, value in _nested_key_values(config):
        normalized_key = key.lower()
        is_auxiliary_input = (
            normalized_key.startswith("control_path")
            or normalized_key.startswith("mask_path")
            or normalized_key in {"controls", "masks", "control_folder", "mask_folder"}
        )
        if is_auxiliary_input and value not in (None, "", False, [], {}):
            raise ValueError(
                f"Adapter {adapter['adapter_id']} uses {key}, which is absent from this inventory contract."
            )
    resolved_root = portable_evidence_path(
        inventory.get("resolved_folder_path", "")
    ).resolve()
    configured_path = portable_evidence_path(configured_folder)
    configured_resolved = (
        configured_path
        if configured_path.is_absolute()
        else config_path.parent / configured_path
    ).resolve()
    if configured_resolved != resolved_root:
        raise ValueError(
            f"Adapter {adapter['adapter_id']} resolved inventory root is not config folder_path: "
            f"{configured_resolved} != {resolved_root}."
        )
    if not resolved_root.is_dir():
        raise ValueError(
            f"Adapter {adapter['adapter_id']} resolved training folder is missing: {resolved_root}"
        )
    raw_caption_extensions = _nested_values_for_key(config, "caption_ext")
    caption_extensions = {
        str(value).lower() if str(value).startswith(".") else f".{str(value).lower()}"
        for value in raw_caption_extensions
        if value not in (None, "")
    }
    relevant_extensions = IMAGE_EXTENSIONS | caption_extensions
    actual_files: list[dict[str, str]] = []
    for path in sorted(
        (
            candidate
            for candidate in resolved_root.rglob("*")
            if candidate.is_file()
            and (
                candidate.suffix.lower() in relevant_extensions
                or candidate.name == ".aitk_size.json"
            )
        ),
        key=lambda candidate: candidate.as_posix(),
    ):
        suffix = path.suffix.lower()
        kind = (
            "image"
            if suffix in IMAGE_EXTENSIONS
            else "dataset_metadata"
            if path.name == ".aitk_size.json"
            else "caption"
        )
        actual_files.append(
            {
                "relative_path": path.relative_to(resolved_root).as_posix(),
                "sha256": sha256_file(path),
                "kind": kind,
            }
        )
    declared_files = inventory.get("files")
    if (
        not isinstance(declared_files, list)
        or any(
            not isinstance(item, dict)
            or set(item) != {"relative_path", "sha256", "kind"}
            or item.get("kind") not in {"image", "caption", "dataset_metadata"}
            for item in declared_files
        )
        or sorted(declared_files, key=lambda item: str(item["relative_path"])) != actual_files
    ):
        raise ValueError(
            f"Adapter {adapter['adapter_id']} inventory does not exactly hash consumed image/caption files."
        )

    roots = records[records["role"] == "real"].set_index("source_id", drop=False)
    expected_bindings: list[dict[str, str]] = []
    declared_image_by_sha = {
        str(item["sha256"]): str(item["relative_path"])
        for item in actual_files
        if item["kind"] == "image"
    }
    if len(declared_image_by_sha) != sum(item["kind"] == "image" for item in actual_files):
        raise ValueError(f"Adapter {adapter['adapter_id']} training images contain duplicate bytes.")
    for source_id in adapter["fit_source_ids"]:
        if source_id not in roots.index:
            raise ValueError(
                f"Adapter {adapter['adapter_id']} fit source is not a real manifest root: {source_id}"
            )
        digest = sha256_file(Path(str(roots.loc[source_id]["path"])))
        if digest not in declared_image_by_sha:
            raise ValueError(
                f"Adapter {adapter['adapter_id']} config folder bytes disagree with fit source {source_id}."
            )
        expected_bindings.append(
            {
                "relative_path": declared_image_by_sha[digest],
                "sha256": digest,
                "source_id": str(source_id),
            }
        )
    expected_bindings.sort(key=lambda item: item["source_id"])
    expected_binding_by_sha = {
        str(item["sha256"]): item for item in expected_bindings
    }
    bindings = inventory.get("image_source_bindings")
    binding_rows_are_exact = isinstance(bindings, list) and all(
        isinstance(item, dict)
        and set(item) == {"relative_path", "sha256", "source_id"}
        for item in bindings
    )
    binding_rows_match_sources = binding_rows_are_exact and len(bindings) == len(
        expected_bindings
    ) and all(
        str(item["sha256"]) in expected_binding_by_sha
        and str(item["relative_path"])
        == str(expected_binding_by_sha[str(item["sha256"])]["relative_path"])
        and (
            str(item["source_id"])
            == str(expected_binding_by_sha[str(item["sha256"])]["source_id"])
            or str(item["source_id"]).endswith(
                f":sha256:{str(item['sha256']).lower()}"
            )
        )
        for item in bindings
    )
    if (
        not binding_rows_match_sources
        or len(expected_bindings)
        != sum(item["kind"] == "image" for item in actual_files)
    ):
        raise ValueError(
            f"Adapter {adapter['adapter_id']} inventory/image bindings are not exactly its fit sources."
        )


def normalize_split(raw_split: str) -> str:
    normalized = str(raw_split).strip().lower()
    if normalized not in SPLIT_NORMALIZATION:
        allowed = ", ".join(sorted(SPLIT_NORMALIZATION))
        raise ValueError(f"Unknown split '{raw_split}'. Allowed values: {allowed}")
    return SPLIT_NORMALIZATION[normalized]


def resolve_split_directories(dataset_root: Path) -> dict[str, Path]:
    """Resolve English or legacy Portuguese split directories, never both."""

    resolved: dict[str, Path] = {}
    for canonical, aliases in SPLIT_ALIASES.items():
        matches = [dataset_root / alias for alias in aliases if (dataset_root / alias).is_dir()]
        if not matches:
            expected = ", ".join(str(dataset_root / alias) for alias in aliases)
            raise FileNotFoundError(f"Missing {canonical} split. Expected one of: {expected}")
        if len(matches) > 1:
            rendered = ", ".join(str(path) for path in matches)
            raise ValueError(f"Ambiguous {canonical} split: more than one alias exists ({rendered}).")
        resolved[canonical] = matches[0].resolve()
    return resolved


@lru_cache(maxsize=None)
def _resolved_directory(raw_directory: str) -> Path:
    return Path(raw_directory).resolve()


def _resolve_file_from_parent(path: Path) -> Path:
    return _resolved_directory(str(path.parent)) / path.name


def collect_dataset_inventory(dataset_root: Path) -> pd.DataFrame:
    dataset_root = dataset_root.expanduser().resolve()
    split_dirs = resolve_split_directories(dataset_root)
    rows: list[dict[str, str]] = []
    for split, split_dir in split_dirs.items():
        class_dirs = sorted((path for path in split_dir.iterdir() if path.is_dir()), key=lambda path: path.name)
        for class_dir in class_dirs:
            files = sorted(
                (
                    path
                    for path in class_dir.rglob("*")
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                ),
                key=lambda path: path.as_posix(),
            )
            for path in files:
                rows.append(
                    {
                        "path": str(_resolve_file_from_parent(path)),
                        "split": split,
                        "class_name": class_dir.name,
                    }
                )
    return pd.DataFrame(rows, columns=["path", "split", "class_name"])


def _resolve_manifest_path(dataset_root: Path, raw_path: str) -> str:
    path_text = str(raw_path).strip()
    if not path_text:
        raise ValueError("Manifest record has an empty path.")
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = dataset_root / path
    return str(_resolve_file_from_parent(path))


def load_lineage_manifest(
    manifest_path: Path,
    dataset_root: Path,
) -> tuple[pd.DataFrame, dict[str, GenerationRun], dict[str, Any]]:
    manifest_path = manifest_path.expanduser().resolve()
    dataset_root = dataset_root.expanduser().resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Lineage manifest must be a JSON object.")
    schema_path = Path(__file__).with_name("lineage_manifest.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema_errors = sorted(
        Draft202012Validator(schema).iter_errors(payload),
        key=lambda error: tuple(str(part) for part in error.absolute_path),
    )
    if schema_errors:
        first = schema_errors[0]
        location = "/".join(str(part) for part in first.absolute_path) or "<root>"
        raise ValueError(f"Lineage manifest schema violation at {location}: {first.message}")
    if payload.get("schema_version") != 2:
        raise ValueError(
            "Unsupported lineage manifest schema_version; expected integer 2 with adapter registry."
        )

    raw_records = payload.get("records")
    if not isinstance(raw_records, list) or not raw_records:
        raise ValueError("Lineage manifest must contain a non-empty 'records' list.")

    normalized_records: list[dict[str, Any]] = []
    for index, raw_record in enumerate(raw_records, start=1):
        if not isinstance(raw_record, dict):
            raise ValueError(f"Manifest record {index} is not an object.")
        missing = REQUIRED_RECORD_FIELDS - set(raw_record)
        if missing:
            raise ValueError(f"Manifest record {index} lacks fields: {', '.join(sorted(missing))}")
        role = str(raw_record["role"]).strip().lower()
        if role not in ALLOWED_ROLES:
            raise ValueError(f"Manifest record {index} has invalid role '{raw_record['role']}'.")
        path = _resolve_manifest_path(dataset_root, str(raw_record["path"]))
        source_path_raw = raw_record.get("source_path", raw_record["path"] if role == "real" else None)
        if source_path_raw is None:
            raise ValueError(f"Derived manifest record {index} must provide source_path.")
        source_path = _resolve_manifest_path(dataset_root, str(source_path_raw))
        source_id = str(raw_record["source_id"]).strip()
        class_name = str(raw_record["class_name"]).strip()
        generation_id_raw = raw_record.get("generation_id")
        generation_id = None if generation_id_raw in (None, "") else str(generation_id_raw).strip()
        traditional_id_raw = raw_record.get("traditional_id")
        traditional_id = (
            None if traditional_id_raw in (None, "") else str(traditional_id_raw).strip()
        )
        if not source_id or not class_name:
            raise ValueError(f"Manifest record {index} has an empty source_id or class_name.")
        if role == "synthetic" and generation_id is None:
            raise ValueError(f"Synthetic manifest record {index} must provide generation_id.")
        if role != "synthetic" and generation_id is not None:
            raise ValueError(
                f"Non-synthetic manifest record {index} must set generation_id to null."
            )
        if role == "traditional" and traditional_id is None:
            raise ValueError(f"Traditional manifest record {index} must provide traditional_id.")
        if role != "traditional" and traditional_id is not None:
            raise ValueError(
                f"Non-traditional manifest record {index} must set traditional_id to null."
            )
        normalized_records.append(
            {
                "path": path,
                "split": normalize_split(str(raw_record["split"])),
                "class_name": class_name,
                "source_id": source_id,
                "role": role,
                "source_path": source_path,
                "generation_id": generation_id,
                "traditional_id": traditional_id,
            }
        )

    records = pd.DataFrame(normalized_records)
    if records["path"].duplicated().any():
        duplicates = records.loc[records["path"].duplicated(keep=False), "path"].tolist()
        raise ValueError(f"Manifest contains duplicate paths: {duplicates[:5]}")

    adapters: dict[str, dict[str, Any]] = {}
    for raw_adapter in payload.get("adapters", []):
        adapter_id = str(raw_adapter["adapter_id"])
        if adapter_id in adapters:
            raise ValueError(f"Duplicate adapter_id '{adapter_id}'.")
        adapter = {
            "adapter_id": adapter_id,
            "class_name": str(raw_adapter["class_name"]),
            "checkpoint_sha256": str(raw_adapter["checkpoint_sha256"]).lower(),
            "fit_source_ids": tuple(sorted(str(value) for value in raw_adapter["fit_source_ids"])),
            "training_config_sha256": str(raw_adapter["training_config_sha256"]).lower(),
            "training_dataset_inventory_sha256": str(
                raw_adapter["training_dataset_inventory_sha256"]
            ).lower(),
            "trainer_revision": str(raw_adapter["trainer_revision"]),
            "checkpoint_path": raw_adapter.get("checkpoint_path"),
            "training_config_path": raw_adapter.get("training_config_path"),
            "training_dataset_inventory_path": raw_adapter.get(
                "training_dataset_inventory_path"
            ),
        }
        for path_key, hash_key in (
            ("checkpoint_path", "checkpoint_sha256"),
            ("training_config_path", "training_config_sha256"),
            ("training_dataset_inventory_path", "training_dataset_inventory_sha256"),
        ):
            evidence_path = raw_adapter.get(path_key)
            if evidence_path:
                resolved_evidence = Path(str(evidence_path)).expanduser()
                if not resolved_evidence.is_absolute():
                    resolved_evidence = (manifest_path.parent / resolved_evidence).resolve()
                if not resolved_evidence.is_file():
                    raise ValueError(
                        f"Adapter {adapter_id} {path_key} does not exist: {resolved_evidence}"
                    )
                if sha256_file(resolved_evidence) != adapter[hash_key]:
                    raise ValueError(
                        f"Adapter {adapter_id} {path_key} bytes do not match {hash_key}."
                    )
                adapter[path_key] = str(resolved_evidence)
        adapters[adapter_id] = adapter

    for adapter in adapters.values():
        _validate_adapter_training_inventory(adapter, records)

    generation_runs: dict[str, GenerationRun] = {}
    raw_runs = payload.get("generation_runs", [])
    if not isinstance(raw_runs, list):
        raise ValueError("'generation_runs' must be a list.")
    for index, raw_run in enumerate(raw_runs, start=1):
        if not isinstance(raw_run, dict) or "generation_id" not in raw_run:
            raise ValueError(
                f"Generation run {index} must be an object with generation_id."
            )
        generation_id = str(raw_run["generation_id"]).strip()
        fit_source_ids = raw_run.get("generator_fit_source_ids")
        if not generation_id or not isinstance(fit_source_ids, list):
            raise ValueError(
                f"Generation run {index} has invalid generation_id or generator_fit_source_ids."
            )
        if generation_id in generation_runs:
            raise ValueError(f"Duplicate generation_id '{generation_id}'.")
        normalized_ids = {str(source_id).strip() for source_id in fit_source_ids}
        if "" in normalized_ids:
            raise ValueError(f"Generation run '{generation_id}' contains an empty fit_source_id.")
        validation_fold_raw = raw_run.get("validation_fold")
        validation_fold = None if validation_fold_raw in (None, "") else int(validation_fold_raw)
        if validation_fold is not None and validation_fold < 1:
            raise ValueError(f"Generation run '{generation_id}' has invalid validation_fold={validation_fold}.")
        adapter_condition = str(raw_run["adapter_condition"])
        adapter_id = raw_run.get("adapter_id")
        adapter_id = None if adapter_id is None else str(adapter_id)
        adapter_class_name = raw_run.get("adapter_class_name")
        adapter_class_name = None if adapter_class_name is None else str(adapter_class_name)
        checkpoint_sha256 = raw_run.get("checkpoint_sha256")
        checkpoint_sha256 = None if checkpoint_sha256 is None else str(checkpoint_sha256).lower()
        if adapter_condition == "lora":
            if not normalized_ids:
                raise ValueError(f"LoRA generation run {generation_id} must declare non-empty fit sources.")
            if adapter_id not in adapters:
                raise ValueError(f"Generation run {generation_id} references unknown adapter_id {adapter_id!r}.")
            adapter = adapters[adapter_id]
            if (
                adapter_class_name != adapter["class_name"]
                or checkpoint_sha256 != adapter["checkpoint_sha256"]
                or tuple(sorted(normalized_ids)) != adapter["fit_source_ids"]
            ):
                raise ValueError(
                    f"Generation run {generation_id} disagrees with adapter registry class/hash/fit sources."
                )
        elif (
            adapter_id is not None
            or adapter_class_name is not None
            or checkpoint_sha256 is not None
            or normalized_ids
        ):
            raise ValueError(
                f"no_lora generation run {generation_id} must not reference an adapter/checkpoint "
                "or declare generator fit sources."
            )

        generation_runs[generation_id] = GenerationRun(
            generation_id=generation_id,
            pool_id=str(raw_run["pool_id"]),
            pool_ratio=str(raw_run["pool_ratio"]),
            generator_fit_source_ids=tuple(sorted(normalized_ids)),
            validation_fold=validation_fold,
            adapter_condition=adapter_condition,
            adapter_id=adapter_id,
            adapter_class_name=adapter_class_name,
            generation_slot_id=str(raw_run["generation_slot_id"]),
            generation_intent_sha256=str(raw_run["generation_intent_sha256"]).lower(),
            generation_seed=int(raw_run["generation_seed"]),
            caption_seed=int(raw_run["caption_seed"]),
            guidance=float(raw_run["guidance"]),
            steps=int(raw_run["steps"]),
            sampler=str(raw_run["sampler"]),
            scheduler=str(raw_run["scheduler"]),
            workflow_sha256=str(raw_run["workflow_sha256"]),
            entrypoint_sha256=str(raw_run["entrypoint_sha256"]).lower(),
            runtime_stack_identity_sha256=(
                None
                if raw_run.get("runtime_stack_identity_sha256") is None
                else str(raw_run["runtime_stack_identity_sha256"]).lower()
            ),
            imported_core_sha256=(
                None
                if raw_run["imported_core_sha256"] is None
                else str(raw_run["imported_core_sha256"]).lower()
            ),
            base_model_sha256=str(raw_run["base_model_sha256"]).lower(),
            text_encoder_sha256=str(raw_run["text_encoder_sha256"]).lower(),
            vae_sha256=str(raw_run["vae_sha256"]).lower(),
            checkpoint_sha256=checkpoint_sha256,
        )

    referenced_generation_ids = set(records.loc[records["role"] == "synthetic", "generation_id"].dropna())
    missing_runs = referenced_generation_ids - set(generation_runs)
    if missing_runs:
        raise ValueError(f"Synthetic records reference unknown generation runs: {sorted(missing_runs)}")

    traditional_runs: dict[str, dict[str, Any]] = {}
    for raw_run in payload.get("traditional_runs", []):
        traditional_id = str(raw_run["traditional_id"])
        if traditional_id in traditional_runs:
            raise ValueError(f"Duplicate traditional_id '{traditional_id}'.")
        parameters = raw_run["parameters"]
        recipe_contract = {
            "parameters": parameters,
            "base_seed": raw_run["base_seed"],
            "seed_derivation_revision": raw_run["seed_derivation_revision"],
        }
        recipe_sha256 = _sha256_text(_canonical_json(recipe_contract))
        if recipe_sha256 != str(raw_run["recipe_sha256"]).lower():
            raise ValueError(
                f"Traditional run {traditional_id} recipe_sha256 does not bind its parameters."
            )
        if raw_run["seed"] != expected_traditional_seed(
            raw_run["base_seed"], str(raw_run["source_id"]), raw_run["transformation_index"]
        ):
            raise ValueError(
                f"Traditional run {traditional_id} seed does not match its frozen derivation contract."
            )
        implementation_path = raw_run.get("implementation_path")
        if implementation_path:
            resolved_implementation = Path(str(implementation_path)).expanduser()
            if not resolved_implementation.is_absolute():
                resolved_implementation = (manifest_path.parent / resolved_implementation).resolve()
            if not resolved_implementation.is_file():
                raise ValueError(
                    f"Traditional run {traditional_id} implementation_path does not exist: "
                    f"{resolved_implementation}"
                )
            if sha256_file(resolved_implementation) != str(
                raw_run["implementation_sha256"]
            ).lower():
                raise ValueError(
                    f"Traditional run {traditional_id} implementation bytes/hash disagree."
                )
            raw_run = dict(raw_run)
            raw_run["implementation_path"] = str(resolved_implementation)
        traditional_runs[traditional_id] = dict(raw_run)

    referenced_traditional_ids = set(
        records.loc[records["role"] == "traditional", "traditional_id"].dropna().astype(str)
    )
    if referenced_traditional_ids != set(traditional_runs):
        raise ValueError(
            "Traditional registry must exactly cover traditional records; "
            f"missing={sorted(referenced_traditional_ids - set(traditional_runs))}, "
            f"unused={sorted(set(traditional_runs) - referenced_traditional_ids)}."
        )
    for row in records.loc[records["role"] == "traditional"].itertuples(index=False):
        traditional_run = traditional_runs[str(row.traditional_id)]
        if (
            str(traditional_run["source_id"]) != str(row.source_id)
            or str(traditional_run["class_name"]) != str(row.class_name)
        ):
            raise ValueError(
                f"Traditional run {row.traditional_id} is not source/class-bound to {row.path}."
            )

    metadata = {
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "schema_version": 2,
        "adapters": [
            {
                **{key: value for key, value in adapter.items() if key != "checkpoint_path" or value is not None},
                "fit_source_ids": list(adapter["fit_source_ids"]),
            }
            for adapter in adapters.values()
        ],
        "traditional_runs": [traditional_runs[key] for key in sorted(traditional_runs)],
        "dataset_condition": payload.get("dataset_condition"),
    }
    return records, generation_runs, metadata


def attach_manifest_to_inventory(inventory: pd.DataFrame, manifest_records: pd.DataFrame) -> pd.DataFrame:
    """Require an exact one-to-one match between files on disk and manifest rows."""

    inventory_paths = set(inventory["path"].astype(str))
    manifest_paths = set(manifest_records["path"].astype(str))
    missing = sorted(inventory_paths - manifest_paths)
    extra = sorted(manifest_paths - inventory_paths)
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"{len(missing)} dataset files absent from manifest (e.g. {missing[:3]})")
        if extra:
            details.append(f"{len(extra)} manifest paths absent from dataset (e.g. {extra[:3]})")
        raise ValueError("Lineage manifest does not exactly cover the dataset: " + "; ".join(details))

    merged = inventory.merge(
        manifest_records,
        on="path",
        how="left",
        validate="one_to_one",
        suffixes=("_disk", ""),
    )
    split_mismatch = merged[merged["split_disk"] != merged["split"]]
    if not split_mismatch.empty:
        raise ValueError(f"Manifest split disagrees with directory for: {split_mismatch['path'].head(5).tolist()}")
    class_mismatch = merged[merged["class_name_disk"] != merged["class_name"]]
    if not class_mismatch.empty:
        raise ValueError(
            f"Manifest class_name disagrees with directory for: {class_mismatch['path'].head(5).tolist()}"
        )
    return merged.drop(columns=["split_disk", "class_name_disk"]).reset_index(drop=True)


def _real_source_table(records: pd.DataFrame) -> pd.DataFrame:
    real_records = records[records["role"] == "real"].copy()
    source_counts = real_records.groupby("source_id").size()
    duplicate_roots = source_counts[source_counts != 1]
    if not duplicate_roots.empty:
        raise ValueError(
            "Every source_id must have exactly one real root; invalid IDs: "
            + ", ".join(duplicate_roots.index.astype(str).tolist()[:10])
        )
    return real_records.set_index("source_id", drop=False)


_SHA256_CACHE: dict[tuple[int, int, int, int, int, str], str] = {}
_SHA256_CACHE_KEY_BY_INODE: dict[tuple[int, int], tuple[int, int, int, int, int, str]] = {}


def _sha256_cache_key(path: Path, stat_result: os.stat_result) -> tuple[int, int, int, int, int, str]:
    return (
        int(stat_result.st_dev),
        int(stat_result.st_ino),
        int(stat_result.st_size),
        int(stat_result.st_mtime_ns),
        int(stat_result.st_ctime_ns),
        "" if stat_result.st_ino else str(path),
    )


def cache_sha256_for_file(
    path: str | Path,
    digest: str,
    stat_result: os.stat_result | None = None,
) -> None:
    """Register a known digest after a verified metadata-only hardlink change."""

    resolved = Path(path).expanduser()
    stat_result = stat_result or resolved.stat()
    cache_key = _sha256_cache_key(resolved, stat_result)
    normalized_digest = str(digest).lower()
    if re.fullmatch(r"[0-9a-f]{64}", normalized_digest) is None:
        raise ValueError("A cached file digest must be a lowercase-compatible SHA-256 value.")
    if stat_result.st_ino:
        inode_key = (int(stat_result.st_dev), int(stat_result.st_ino))
        previous_key = _SHA256_CACHE_KEY_BY_INODE.get(inode_key)
        if previous_key is not None and previous_key != cache_key:
            _SHA256_CACHE.pop(previous_key, None)
        _SHA256_CACHE_KEY_BY_INODE[inode_key] = cache_key
    prior = _SHA256_CACHE.get(cache_key)
    if prior is not None and prior != normalized_digest:
        raise RuntimeError(f"Conflicting cached SHA-256 values for stable file: {resolved}")
    _SHA256_CACHE[cache_key] = normalized_digest


def sha256_file(path: str | Path) -> str:
    """Hash a stable file once per process, reusing the digest for hardlinks.

    Publication cells are assembled exclusively with verified hardlinks.  A
    device/inode/size/mtime key therefore avoids rereading the same immutable
    image dozens of times while retaining byte hashing on the first encounter.
    Filesystems that do not expose a usable inode also include the resolved
    path and safely lose only the hardlink optimization.
    """

    resolved = Path(path).expanduser()
    before = resolved.stat()
    cache_key = _sha256_cache_key(resolved, before)
    cached = _SHA256_CACHE.get(cache_key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    after = resolved.stat()
    after_key = _sha256_cache_key(resolved, after)
    if after_key != cache_key:
        raise RuntimeError(f"File changed while its SHA-256 was being computed: {resolved}")
    rendered = digest.hexdigest()
    cache_sha256_for_file(resolved, rendered, after)
    return rendered


def compute_dataset_content_audit(records: pd.DataFrame) -> dict[str, Any]:
    """Hash every image and reject any byte-identical repeated observation.

    A duplicate is scientifically unsafe even when the manifest assigns two
    different ``source_id`` values: it can otherwise cross a fixed split or
    inflate the training sample count.  The returned fingerprint binds the
    cache to both the dataset inventory and every image byte.
    """

    required = {"path", "split", "class_name", "source_id", "role"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Records lack content-audit columns: {', '.join(sorted(missing))}")

    hash_rows = records[["path", "split", "class_name", "source_id", "role"]].copy()
    hash_rows["sha256"] = hash_rows["path"].map(sha256_file)
    hash_rows = hash_rows.sort_values(
        ["path", "split", "class_name", "source_id", "role"], kind="stable"
    ).reset_index(drop=True)

    duplicate_groups: list[dict[str, Any]] = []
    for digest, group in hash_rows.groupby("sha256", sort=True):
        if len(group) < 2:
            continue
        duplicate_groups.append(
            {
                "sha256": str(digest),
                "source_ids": sorted(group["source_id"].astype(str).unique().tolist()),
                "splits": sorted(group["split"].astype(str).unique().tolist()),
                "roles": sorted(group["role"].astype(str).unique().tolist()),
                "paths": sorted(group["path"].astype(str).tolist()),
            }
        )

    if duplicate_groups:
        cross_split = [group for group in duplicate_groups if len(group["splits"]) > 1]
        train_duplicates = [group for group in duplicate_groups if "train" in group["splits"]]
        if cross_split:
            raise ValueError(
                "Byte-identical image content occurs across fixed splits (including possible "
                f"derived-to-external leakage): {cross_split[:3]}"
            )
        if train_duplicates:
            raise ValueError(
                "Byte-identical image content is repeated within training and would inflate or "
                f"duplicate an observation: {train_duplicates[:3]}"
            )
        raise ValueError(
            "Byte-identical image content is repeated within an external evaluation split: "
            f"{duplicate_groups[:3]}"
        )

    fingerprint_rows = hash_rows.to_dict(orient="records")
    comparison_fingerprints: dict[str, str] = {}
    comparison_masks = {
        "real_train": (hash_rows["split"] == "train") & (hash_rows["role"] == "real"),
        "external_val": hash_rows["split"] == "val",
        "external_test": hash_rows["split"] == "test",
    }
    for name, mask in comparison_masks.items():
        comparable = hash_rows.loc[mask, ["source_id", "class_name", "role", "sha256"]].copy()
        comparable = comparable.sort_values(
            ["source_id", "class_name", "role", "sha256"], kind="stable"
        )
        comparison_fingerprints[name] = _sha256_text(
            _canonical_json(comparable.to_dict(orient="records"))
        )
    return {
        "algorithm": "sha256",
        "all_files_hashed": True,
        "file_count": len(fingerprint_rows),
        "duplicate_content_groups": [],
        "dataset_content_fingerprint": _sha256_text(_canonical_json(fingerprint_rows)),
        "comparison_split_fingerprints": comparison_fingerprints,
    }


def validate_lineage(
    records: pd.DataFrame,
    generation_runs: dict[str, GenerationRun],
    check_real_hashes: bool = True,
) -> dict[str, Any]:
    required = {
        "path",
        "split",
        "class_name",
        "source_id",
        "role",
        "source_path",
        "generation_id",
        "traditional_id",
    }
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Records lack lineage columns: {', '.join(sorted(missing))}")

    roots = _real_source_table(records)
    for row in records.itertuples(index=False):
        if row.source_id not in roots.index:
            raise ValueError(f"Record {row.path} points to unknown real source_id '{row.source_id}'.")
        root = roots.loc[row.source_id]
        if row.class_name != root["class_name"]:
            raise ValueError(f"Record {row.path} and its real source have different classes.")
        if os.path.normpath(str(row.source_path)) != os.path.normpath(str(root["path"])):
            raise ValueError(f"Record {row.path} has source_path inconsistent with source_id '{row.source_id}'.")
        if row.role == "real" and row.path != row.source_path:
            raise ValueError(f"Real record {row.path} must point source_path to itself.")
        if row.role in DERIVED_ROLES and row.split != "train":
            raise ValueError(f"Derived record {row.path} is outside train; external val/test must be real-only.")

    train_ids = set(records.loc[records["split"] == "train", "source_id"])
    val_ids = set(records.loc[records["split"] == "val", "source_id"])
    test_ids = set(records.loc[records["split"] == "test", "source_id"])
    overlaps = {
        "train_val": sorted(train_ids & val_ids),
        "train_test": sorted(train_ids & test_ids),
        "val_test": sorted(val_ids & test_ids),
    }
    if any(overlaps.values()):
        raise ValueError(f"Source IDs overlap fixed splits: {overlaps}")

    external_ids = val_ids | test_ids
    all_fit_ids = (
        set().union(
            *(set(generation_run.generator_fit_source_ids) for generation_run in generation_runs.values())
        )
        if generation_runs
        else set()
    )
    unknown_fit_ids = all_fit_ids - train_ids
    if unknown_fit_ids:
        raise ValueError(
            "generator_fit_source_ids must refer only to real training sources; found: "
            + ", ".join(sorted(unknown_fit_ids)[:10])
        )
    leaked_external_ids = all_fit_ids & external_ids
    if leaked_external_ids:
        raise ValueError(f"External val/test sources appear in generator fitting: {sorted(leaked_external_ids)}")

    synthetic_records = records[records["role"] == "synthetic"]
    for generation_id, group in synthetic_records.groupby("generation_id"):
        generation_run = generation_runs[str(generation_id)]
        synthetic_classes = set(group["class_name"].astype(str))
        if generation_run.adapter_condition == "lora" and len(synthetic_classes) != 1:
            raise ValueError(
                f"Generation run {generation_id} is referenced by synthetic images from multiple classes: "
                f"{sorted(synthetic_classes)}"
            )
        if (
            generation_run.adapter_condition == "lora"
            and synthetic_classes != {generation_run.adapter_class_name}
        ):
            raise ValueError(
                f"Generation run {generation_id} adapter class {generation_run.adapter_class_name!r} "
                f"does not match synthetic class {sorted(synthetic_classes)}."
            )
        if generation_run.adapter_condition == "lora":
            fit_classes = {
                str(roots.loc[source_id]["class_name"])
                for source_id in generation_run.generator_fit_source_ids
            }
            if fit_classes != {generation_run.adapter_class_name}:
                raise ValueError(
                    f"Generation run {generation_id} adapter class {generation_run.adapter_class_name!r} "
                    f"does not match fit-source classes {sorted(fit_classes)}."
                )

    content_audit: dict[str, Any] | None = None
    if check_real_hashes:
        content_audit = compute_dataset_content_audit(records)

    role_counts = records.groupby(["split", "role"]).size().to_dict()
    return {
        "source_counts": {split: len(ids) for split, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids))},
        "record_counts": {
            f"{split}:{role}": int(count)
            for (split, role), count in sorted(role_counts.items())
        },
        "fixed_split_source_overlap": overlaps,
        "generator_fit_source_count": len(all_fit_ids),
        "external_sources_in_generator_fit": [],
        "cross_split_duplicate_real_hashes": [],
        "real_content_hash_check": bool(check_real_hashes),
        "all_file_content_hash_check": bool(check_real_hashes),
        "content": content_audit,
        "dataset_content_fingerprint": (
            content_audit["dataset_content_fingerprint"] if content_audit is not None else None
        ),
        "comparison_split_fingerprints": (
            content_audit["comparison_split_fingerprints"] if content_audit is not None else None
        ),
    }


def build_lineage_plan(
    records: pd.DataFrame,
    generation_runs: dict[str, GenerationRun],
    n_splits: int,
    seed: int,
    manifest_metadata: dict[str, Any] | None = None,
    check_real_hashes: bool = True,
    strict_generator_fold_isolation: bool = False,
) -> LineagePlan:
    validation_audit = validate_lineage(records, generation_runs, check_real_hashes=check_real_hashes)
    invalid_scopes = {
        generation_id: generation_run.validation_fold
        for generation_id, generation_run in generation_runs.items()
        if generation_run.validation_fold is not None and generation_run.validation_fold > n_splits
    }
    if invalid_scopes:
        raise ValueError(f"Generation runs name validation folds outside 1..{n_splits}: {invalid_scopes}")
    train_records = records[records["split"] == "train"].copy()
    real_train = train_records[train_records["role"] == "real"].copy().reset_index()
    per_class_sources = real_train.groupby("class_name")["source_id"].nunique()
    insufficient = per_class_sources[per_class_sources < n_splits]
    if not insufficient.empty:
        raise ValueError(
            f"Each class needs at least {n_splits} real source groups; insufficient: {insufficient.to_dict()}"
        )

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_plans: list[FoldPlan] = []
    assignment_rows: list[dict[str, Any]] = []
    seen_validation_ids: set[str] = set()

    for fold, (train_root_idx, val_root_idx) in enumerate(
        splitter.split(
            real_train["path"],
            real_train["class_name"],
            groups=real_train["source_id"],
        ),
        start=1,
    ):
        train_ids = set(real_train.iloc[train_root_idx]["source_id"].astype(str))
        validation_ids = set(real_train.iloc[val_root_idx]["source_id"].astype(str))
        overlap = train_ids & validation_ids
        if overlap:
            raise AssertionError(f"Fold {fold} has train/validation source overlap: {sorted(overlap)}")
        seen_validation_ids.update(validation_ids)

        generation_scope = records["generation_id"].map(
            lambda generation_id: (
                generation_runs[str(generation_id)].validation_fold
                if pd.notna(generation_id) and str(generation_id) in generation_runs
                else None
            )
        )
        scoped_to_fold = generation_scope.isna() | (generation_scope == fold)
        scoped_synthetic = (
            (records["split"] == "train")
            & (records["role"] == "synthetic")
            & (generation_scope == fold)
        )
        invalid_scoped_sources = set(records.loc[scoped_synthetic, "source_id"].astype(str)) - train_ids
        if invalid_scoped_sources:
            raise ValueError(
                f"Generation runs scoped to fold {fold} contain descendants of held-out sources: "
                f"{sorted(invalid_scoped_sources)}"
            )
        fold_train_mask = (
            (records["split"] == "train")
            & records["source_id"].isin(train_ids)
            & ((records["role"] != "synthetic") | scoped_to_fold)
        )
        fold_val_mask = (
            (records["split"] == "train")
            & records["source_id"].isin(validation_ids)
            & (records["role"] == "real")
        )
        train_positions = tuple(records.index[fold_train_mask].astype(int).tolist())
        validation_positions = tuple(records.index[fold_val_mask].astype(int).tolist())
        if not train_positions or not validation_positions:
            raise AssertionError(f"Fold {fold} has an empty train or real-only validation partition.")

        fold_train_records = records.loc[list(train_positions)]
        fold_val_records = records.loc[list(validation_positions)]
        if set(fold_val_records["role"]) != {"real"}:
            raise AssertionError(f"Fold {fold} validation contains descendants.")
        actual_train_ids = set(fold_train_records["source_id"].astype(str))
        actual_val_ids = set(fold_val_records["source_id"].astype(str))
        if actual_train_ids & actual_val_ids:
            raise AssertionError(f"Fold {fold} record partitions overlap by source lineage.")

        generation_ids = set(fold_train_records["generation_id"].dropna().astype(str))
        fit_ids = (
            set().union(
                *(
                    set(generation_runs[generation_id].generator_fit_source_ids)
                    for generation_id in generation_ids
                )
            )
            if generation_ids
            else set()
        )
        heldout_generator_overlap = fit_ids & validation_ids
        if heldout_generator_overlap and strict_generator_fold_isolation:
            raise ValueError(
                f"Fold {fold} training descendants use generator runs fitted on held-out real sources: "
                f"{sorted(heldout_generator_overlap)}. Regenerate fold-specific synthetic data/LoRAs."
            )

        class_train_sources = {
            str(key): int(value)
            for key, value in real_train[real_train["source_id"].isin(train_ids)].groupby("class_name")["source_id"].nunique().items()
        }
        class_validation_sources = {
            str(key): int(value)
            for key, value in real_train[real_train["source_id"].isin(validation_ids)].groupby("class_name")["source_id"].nunique().items()
        }
        fold_audit = {
            "fold": fold,
            "train_source_count": len(train_ids),
            "validation_source_count": len(validation_ids),
            "train_record_count": len(train_positions),
            "validation_real_record_count": len(validation_positions),
            "validation_role_counts": {
                str(key): int(value) for key, value in fold_val_records["role"].value_counts().items()
            },
            "train_validation_source_overlap": [],
            "generator_fit_validation_overlap": sorted(heldout_generator_overlap),
            "generator_fit_validation_overlap_count": len(heldout_generator_overlap),
            "cv_interpretation": (
                "conditional_on_fixed_generator"
                if heldout_generator_overlap
                else "end_to_end_independent"
            ),
            "generation_ids": sorted(generation_ids),
            "generator_fit_source_count": len(fit_ids),
            "train_sources_per_class": class_train_sources,
            "validation_sources_per_class": class_validation_sources,
        }
        fold_plans.append(
            FoldPlan(
                fold=fold,
                train_source_ids=tuple(sorted(train_ids)),
                validation_source_ids=tuple(sorted(validation_ids)),
                train_positions=train_positions,
                validation_positions=validation_positions,
                generation_ids=tuple(sorted(generation_ids)),
                audit=fold_audit,
            )
        )
        for source_id in sorted(validation_ids):
            root = real_train.loc[real_train["source_id"] == source_id].iloc[0]
            assignment_rows.append(
                {
                    "source_id": source_id,
                    "class_name": root["class_name"],
                    "source_path": root["path"],
                    "validation_fold": fold,
                }
            )

    expected_train_ids = set(real_train["source_id"].astype(str))
    if seen_validation_ids != expected_train_ids:
        missing = expected_train_ids - seen_validation_ids
        extra = seen_validation_ids - expected_train_ids
        raise AssertionError(f"Fold assignment is incomplete (missing={sorted(missing)}, extra={sorted(extra)}).")

    assignment = pd.DataFrame(assignment_rows).sort_values(["class_name", "source_id"]).reset_index(drop=True)
    fold_audits = [fold_plan.audit for fold_plan in fold_plans]
    conditional_folds = [
        int(fold_audit["fold"])
        for fold_audit in fold_audits
        if fold_audit["generator_fit_validation_overlap_count"] > 0
    ]
    cv_interpretation = (
        "conditional_on_fixed_generator" if conditional_folds else "end_to_end_independent"
    )
    fingerprint_payload = {
        "schema_version": 1,
        "manifest": manifest_metadata or {},
        "n_splits": n_splits,
        "seed": seed,
        "strict_generator_fold_isolation": strict_generator_fold_isolation,
        "dataset_content_fingerprint": validation_audit.get("dataset_content_fingerprint"),
        "assignments": assignment.to_dict(orient="records"),
        "folds": fold_audits,
    }
    fingerprint = _sha256_text(_canonical_json(fingerprint_payload))
    audit = {
        "schema_version": 1,
        "classifier_lineage_safe": True,
        "end_to_end_independent_cv": not conditional_folds,
        "cv_interpretation": cv_interpretation,
        "conditional_generator_folds": conditional_folds,
        "strict_generator_fold_isolation": strict_generator_fold_isolation,
        "splitter": "StratifiedGroupKFold",
        "split_basis": "one real root per source_id",
        "fold_validation_policy": "held-out real roots only; descendants excluded",
        "n_splits": n_splits,
        "seed": seed,
        "manifest": manifest_metadata or {},
        "validation": validation_audit,
        "folds": fold_audits,
        "fingerprint": fingerprint,
    }
    return LineagePlan(
        records=records,
        folds=tuple(fold_plans),
        assignment=assignment,
        audit=audit,
        fingerprint=fingerprint,
    )


def persist_lineage_plan(plan: LineagePlan, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "lineage_audit.json").write_text(
        json.dumps(plan.audit, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    plan.assignment.to_csv(output_dir / "fold_assignments.csv", index=False)
    for fold_plan in plan.folds:
        fold_dir = output_dir / f"fold_{fold_plan.fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            **fold_plan.audit,
            "train_source_ids": list(fold_plan.train_source_ids),
            "validation_source_ids": list(fold_plan.validation_source_ids),
        }
        (fold_dir / "lineage_audit.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8"
        )
        train_records = plan.records.loc[list(fold_plan.train_positions), [
            "path",
            "split",
            "class_name",
            "source_id",
            "role",
            "source_path",
            "generation_id",
            "traditional_id",
        ]].copy()
        train_records.insert(0, "partition", "train")
        validation_records = plan.records.loc[list(fold_plan.validation_positions), [
            "path",
            "split",
            "class_name",
            "source_id",
            "role",
            "source_path",
            "generation_id",
            "traditional_id",
        ]].copy()
        validation_records.insert(0, "partition", "validation_real_only")
        pd.concat([train_records, validation_records], ignore_index=True).to_csv(
            fold_dir / "fold_records.csv",
            index=False,
        )


def create_all_real_manifest(dataset_root: Path, output_path: Path) -> None:
    """Create a manifest only after an operator explicitly declares all files real."""

    dataset_root = dataset_root.expanduser().resolve()
    inventory = collect_dataset_inventory(dataset_root)
    records: list[dict[str, Any]] = []
    for row in inventory.itertuples(index=False):
        relative_path = Path(row.path).relative_to(dataset_root).as_posix()
        source_id = f"{row.split}:{row.class_name}:{relative_path}"
        records.append(
            {
                "path": relative_path,
                "split": row.split,
                "class_name": row.class_name,
                "source_id": source_id,
                "role": "real",
                "source_path": relative_path,
                "generation_id": None,
                "traditional_id": None,
            }
        )
    payload = {
        "schema_version": 2,
        "records": records,
        "adapters": [],
        "generation_runs": [],
        "traditional_runs": [],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit a lineage manifest without importing TensorFlow or training.")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--manifest", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-real-hash-check", action="store_true")
    parser.add_argument("--strict-generator-fold-isolation", action="store_true")
    parser.add_argument(
        "--create-all-real-manifest",
        default="",
        help="Explicitly declare every current dataset image real and write a manifest; never use for augmented data.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    if args.create_all_real_manifest:
        target = Path(args.create_all_real_manifest).expanduser().resolve()
        create_all_real_manifest(dataset_root, target)
        print(f"All-real manifest written to {target}")
        return
    if not args.manifest:
        raise SystemExit("--manifest is required unless --create-all-real-manifest is used.")
    inventory = collect_dataset_inventory(dataset_root)
    manifest_records, generation_runs, metadata = load_lineage_manifest(Path(args.manifest), dataset_root)
    records = attach_manifest_to_inventory(inventory, manifest_records)
    plan = build_lineage_plan(
        records,
        generation_runs,
        n_splits=args.n_splits,
        seed=args.seed,
        manifest_metadata=metadata,
        check_real_hashes=not args.skip_real_hash_check,
        strict_generator_fold_isolation=args.strict_generator_fold_isolation,
    )
    if args.output_dir:
        persist_lineage_plan(plan, Path(args.output_dir).expanduser().resolve())
    print(json.dumps(plan.audit, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
