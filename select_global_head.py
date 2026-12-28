"""Select one classifier head per dataset using external validation only.

The input plan is deliberately explicit so cells cannot disappear after their
results are seen.  Every predeclared head must exist in every predeclared
factorial cell.  Test metrics are never copied into the selection output.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import stat
import time
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from experiment_protocol import (
    CANONICAL_PROTOCOL,
    classifier_code_fingerprint,
    is_canonical_utc_timestamp,
)
from lineage_cv import IMAGE_EXTENSIONS
from variant_protocol import VARIANT_SPECS_BY_NAME, head_parameter_count


SELECTION_CERTIFICATE_SCHEMA_VERSION = 2
REQUIRED_FACTOR_KEYS = {
    "strategy",
    "ratio",
    "adapter_condition",
    "control_condition",
    "generation_pool_ratio",
}

CANONICAL_PAIRED_FAMILY_COUNTS = {
    "rq1_strategy": 3,
    "rq2_complementarity": 6,
    "rq3_lora": 6,
    "controls_50_50": 4,
}


_TRANSIENT_FILESYSTEM_ERRNOS = {
    errno.EIO,
    errno.EBUSY,
    errno.ESTALE,
    errno.ETIMEDOUT,
}


def _stat_with_transient_io_retry(path: Path, attempts: int = 5) -> Any:
    """Retry transient DrvFs/NTFS metadata failures without hiding permanent errors."""

    for attempt in range(attempts):
        try:
            return path.stat()
        except OSError as error:
            if error.errno not in _TRANSIENT_FILESYSTEM_ERRNOS or attempt + 1 == attempts:
                raise
            time.sleep(0.2 * (attempt + 1))
    raise AssertionError("unreachable")


def _is_file_with_transient_io_retry(path: Path) -> bool:
    try:
        return stat.S_ISREG(_stat_with_transient_io_retry(path).st_mode)
    except FileNotFoundError:
        return False


def canonical_factor_matrix() -> dict[str, dict[str, str]]:
    cells: dict[str, dict[str, str]] = {
        "real_only": {
            "strategy": "real_only",
            "ratio": "0:1",
            "adapter_condition": "none",
            "control_condition": "none",
            "generation_pool_ratio": "none",
        }
    }
    for ratio in ("2:1", "5:1", "10:1"):
        ratio_slug = ratio.replace(":", "to")
        cells[f"traditional_{ratio_slug}"] = {
            "strategy": "traditional",
            "ratio": ratio,
            "adapter_condition": "none",
            "control_condition": "materialized_traditional",
            "generation_pool_ratio": "none",
        }
        for adapter in ("lora", "no_lora"):
            for strategy in ("generative", "combined"):
                cells[f"{strategy}_{adapter}_{ratio_slug}"] = {
                    "strategy": strategy,
                    "ratio": ratio,
                    "adapter_condition": adapter,
                    "control_condition": (
                        "dynamic_traditional" if strategy == "combined" else "none"
                    ),
                    "generation_pool_ratio": "10:1",
                }
    for ratio in ("5:1", "10:1"):
        ratio_slug = ratio.replace(":", "to")
        cells[f"control_50_50_{ratio_slug}"] = {
            "strategy": "combined",
            "ratio": ratio,
            "adapter_condition": "lora",
            "control_condition": "materialized_50_50",
            "generation_pool_ratio": "10:1",
        }
    if len(cells) != 18:
        raise AssertionError("Canonical factorial matrix must contain exactly 18 cells.")
    return cells


def _factor_mapping_by_semantic_key(
    expected_matrix: dict[str, tuple[tuple[str, str], ...]],
) -> dict[str, str]:
    expected_by_tuple = {
        factor_tuple(factors): semantic_key
        for semantic_key, factors in canonical_factor_matrix().items()
    }
    if len(expected_matrix) != 18 or set(expected_matrix.values()) != set(expected_by_tuple):
        raise ValueError(
            "Each dataset must freeze the canonical 18-cell matrix: one real-only, three "
            "traditional, twelve generative/combined (LoRA/no-LoRA x 2:1/5:1/10:1), "
            "and two materialized 50/50 controls (5:1/10:1)."
        )
    return {cell_id: expected_by_tuple[factors] for cell_id, factors in expected_matrix.items()}


def canonical_paired_contrasts() -> dict[str, set[tuple[str, str]]]:
    contrasts: dict[str, set[tuple[str, str]]] = {
        family_id: set() for family_id in CANONICAL_PAIRED_FAMILY_COUNTS
    }
    for ratio in ("2to1", "5to1", "10to1"):
        contrasts["rq1_strategy"].add(
            ("real_only", f"generative_lora_{ratio}")
        )
        contrasts["rq2_complementarity"].add(
            (f"traditional_{ratio}", f"combined_lora_{ratio}")
        )
        contrasts["rq2_complementarity"].add(
            (f"generative_lora_{ratio}", f"combined_lora_{ratio}")
        )
        for strategy in ("generative", "combined"):
            contrasts["rq3_lora"].add(
                (f"{strategy}_no_lora_{ratio}", f"{strategy}_lora_{ratio}")
            )
    for ratio in ("5to1", "10to1"):
        for strategy in ("generative", "combined"):
            contrasts["controls_50_50"].add(
                (f"{strategy}_lora_{ratio}", f"control_50_50_{ratio}")
            )
    if any(
        len(contrasts[family]) != count
        for family, count in CANONICAL_PAIRED_FAMILY_COUNTS.items()
    ):
        raise AssertionError("Canonical paired family cardinalities changed unexpectedly.")
    return contrasts


REQUIRED_PLANNED_CONFIG_KEYS = {
    "protocol_revision",
    "image_size",
    "batch_size",
    "epochs",
    "learning_rate",
    "n_splits",
    "seed",
    "early_stopping_patience",
    "early_stopping_min_delta",
    "use_imagenet_weights",
    "freeze_base",
    "optimizer_name",
    "momentum",
    "weight_decay",
    "reduce_lr_factor",
    "reduce_lr_patience",
    "reduce_lr_min_lr",
    "reduce_lr_min_delta",
    "augmentation_mode",
    "partial_fold_resume_policy",
    "check_real_source_hashes",
    "strict_generator_fold_isolation",
    "augmentation_rotation_deg",
    "augmentation_width_shift",
    "augmentation_height_shift",
    "augmentation_shear",
    "augmentation_zoom",
    "augmentation_horizontal_flip",
    "augmentation_fill_mode",
    "max_train_samples_per_class",
    "max_eval_samples_per_class",
    "load_images_into_memory",
}


def resolve_path(plan_path: Path, raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = plan_path.parent / path
    return path.resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_payload_sha256(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def factor_tuple(factors: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    if set(factors) != REQUIRED_FACTOR_KEYS:
        raise ValueError(
            "Factors must map exactly: " + ", ".join(sorted(REQUIRED_FACTOR_KEYS))
        )
    normalized = tuple(sorted((str(key), str(value).strip()) for key, value in factors.items()))
    if any(not value for _, value in normalized):
        raise ValueError("Factor values must be non-empty strings.")
    return normalized


def validate_paired_analysis_predeclaration(
    selection_plan_path: Path,
    dataset_id: str,
    raw_families: Any,
    expected_matrix: dict[str, tuple[tuple[str, str], ...]],
    cells: list[dict[str, Any]],
    heads: list[str],
) -> list[dict[str, str]]:
    """Freeze four auditable paired-test families before any test inference.

    Every endpoint predeclares the future ``artifacts_summary_test.json`` path
    for every possible validation-selected head.  This avoids knowing the
    selected head in advance while still preventing post-test endpoint choice.
    """

    if not isinstance(raw_families, list) or len(raw_families) != 4:
        raise ValueError(
            f"Dataset {dataset_id} must predeclare exactly four paired analysis families."
        )
    cell_by_id = {
        str(cell.get("cell_id", "")).strip(): cell
        for cell in cells
        if isinstance(cell, dict)
    }
    if set(cell_by_id) != set(expected_matrix):
        raise ValueError(f"Dataset {dataset_id} paired-family cells do not match its matrix.")
    semantic_by_cell = _factor_mapping_by_semantic_key(expected_matrix)
    canonical_contrasts = canonical_paired_contrasts()

    normalized: list[dict[str, str]] = []
    seen_family_ids: set[str] = set()
    seen_paths: set[Path] = set()
    expected_head_set = set(heads)
    endpoint_fields = {"label", "cell_id", "factors", "artifacts_by_head"}
    for family in raw_families:
        if not isinstance(family, dict) or set(family) != {
            "family_id",
            "plan_path",
            "plan_sha256",
        }:
            raise ValueError(
                f"Dataset {dataset_id} paired family declarations require exactly "
                "family_id, plan_path, and plan_sha256."
            )
        family_id = str(family["family_id"]).strip()
        paired_path = resolve_path(selection_plan_path, str(family["plan_path"]))
        declared_hash = str(family["plan_sha256"]).lower()
        if (
            not family_id
            or family_id in seen_family_ids
            or paired_path in seen_paths
            or not paired_path.is_file()
            or sha256_file(paired_path) != declared_hash
        ):
            raise ValueError(
                f"Dataset {dataset_id} has a duplicate, missing, or hash-mismatched paired plan."
            )
        seen_family_ids.add(family_id)
        seen_paths.add(paired_path)
        paired = json.loads(paired_path.read_text(encoding="utf-8"))
        if not isinstance(paired, dict) or set(paired) != {
            "schema_version",
            "family_id",
            "dataset_id",
            "global_head_selection",
            "alpha",
            "comparisons",
        }:
            raise ValueError(f"Paired plan {paired_path} has missing or unexpected fields.")
        if (
            paired.get("schema_version") != 2
            or paired.get("family_id") != family_id
            or paired.get("dataset_id") != dataset_id
            or not isinstance(paired.get("global_head_selection"), str)
            or not str(paired["global_head_selection"]).strip()
            or isinstance(paired.get("alpha"), bool)
            or not isinstance(paired.get("alpha"), (int, float))
            or not math.isfinite(float(paired["alpha"]))
            or float(paired["alpha"]) != 0.05
            or not isinstance(paired.get("comparisons"), list)
            or not paired["comparisons"]
        ):
            raise ValueError(
                f"Paired plan {paired_path} has an invalid identity/family contract; alpha must be 0.05."
            )
        seen_labels: set[str] = set()
        observed_contrasts: set[tuple[str, str]] = set()
        for comparison in paired["comparisons"]:
            if not isinstance(comparison, dict) or set(comparison) != {
                "label",
                "reference",
                "comparison",
            }:
                raise ValueError(f"Paired plan {paired_path} contains a malformed comparison.")
            comparison_label = str(comparison["label"]).strip()
            if not comparison_label or comparison_label in seen_labels:
                raise ValueError(f"Paired plan {paired_path} has duplicate/empty labels.")
            seen_labels.add(comparison_label)
            endpoint_cell_ids: list[str] = []
            for endpoint_name in ("reference", "comparison"):
                endpoint = comparison[endpoint_name]
                if not isinstance(endpoint, dict) or set(endpoint) != endpoint_fields:
                    raise ValueError(
                        f"Paired plan {paired_path} {endpoint_name} endpoint is malformed."
                    )
                cell_id = str(endpoint["cell_id"]).strip()
                endpoint_cell_ids.append(cell_id)
                factors = endpoint["factors"]
                artifact_map = endpoint["artifacts_by_head"]
                if (
                    cell_id not in expected_matrix
                    or not isinstance(factors, dict)
                    or factor_tuple(factors) != expected_matrix[cell_id]
                    or not isinstance(artifact_map, dict)
                    or set(artifact_map) != expected_head_set
                ):
                    raise ValueError(
                        f"Paired plan {paired_path} endpoint does not match frozen cell {cell_id!r}."
                    )
                planned_artifacts = cell_by_id[cell_id].get("artifacts_by_head")
                if not isinstance(planned_artifacts, dict):
                    raise ValueError(f"Selection cell {dataset_id}/{cell_id} lacks head artifacts.")
                for head in heads:
                    validation_artifact = resolve_path(
                        selection_plan_path, str(planned_artifacts[head])
                    )
                    expected_test_artifact = validation_artifact.parent / "artifacts_summary_test.json"
                    if resolve_path(paired_path, str(artifact_map[head])) != expected_test_artifact:
                        raise ValueError(
                            f"Paired plan {paired_path} can only bind the test summary paired with "
                            f"the frozen validation artifact for {cell_id}/{head}."
                        )
            if endpoint_cell_ids[0] == endpoint_cell_ids[1]:
                raise ValueError(f"Paired plan {paired_path} compares a cell with itself.")
            observed_contrasts.add(
                (
                    semantic_by_cell[endpoint_cell_ids[0]],
                    semantic_by_cell[endpoint_cell_ids[1]],
                )
            )
        if family_id not in canonical_contrasts:
            raise ValueError(
                f"Paired family {family_id!r} is not one of the four canonical research families."
            )
        if (
            len(paired["comparisons"]) != CANONICAL_PAIRED_FAMILY_COUNTS[family_id]
            or observed_contrasts != canonical_contrasts[family_id]
        ):
            raise ValueError(
                f"Paired family {family_id} must freeze exactly the canonical "
                f"{CANONICAL_PAIRED_FAMILY_COUNTS[family_id]} directed contrasts."
            )
        normalized.append(
            {
                "family_id": family_id,
                "plan_path": str(paired_path),
                "plan_sha256": declared_hash,
            }
        )
    if seen_family_ids != set(CANONICAL_PAIRED_FAMILY_COUNTS):
        raise ValueError("The four canonical paired research families are incomplete.")
    return sorted(normalized, key=lambda item: item["family_id"])


def validate_gradcam_rights_predeclaration(
    selection_plan_path: Path,
    dataset_id: str,
    raw_declaration: Any,
) -> dict[str, str]:
    if not isinstance(raw_declaration, dict) or set(raw_declaration) != {"path", "sha256"}:
        raise ValueError(
            f"Dataset {dataset_id} must freeze a Grad-CAM rights allow-list path and SHA-256."
        )
    rights_path = resolve_path(selection_plan_path, str(raw_declaration["path"]))
    declared_sha256 = str(raw_declaration["sha256"]).lower()
    if not rights_path.is_file() or sha256_file(rights_path) != declared_sha256:
        raise ValueError(f"Grad-CAM rights manifest is missing/hash-mismatched for {dataset_id}.")
    rights = json.loads(rights_path.read_text(encoding="utf-8"))
    if not isinstance(rights, dict) or set(rights) != {
        "schema_version",
        "dataset_id",
        "entries",
    }:
        raise ValueError(f"Grad-CAM rights manifest is malformed for {dataset_id}.")
    entries = rights["entries"]
    if (
        rights.get("schema_version") != 1
        or rights.get("dataset_id") != dataset_id
        or not isinstance(entries, list)
    ):
        raise ValueError(f"Grad-CAM rights manifest identity is invalid for {dataset_id}.")
    seen_sources: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {
            "source_id",
            "image_sha256",
            "rights_basis",
            "rights_evidence_path",
            "rights_evidence_sha256",
            "human_verified_by",
            "human_verified_at_utc",
            "authorized_for_publication",
        }:
            raise ValueError(f"Grad-CAM rights entry is malformed for {dataset_id}.")
        source_id = str(entry["source_id"]).strip()
        image_sha256 = str(entry["image_sha256"]).lower()
        evidence_path = resolve_path(rights_path, str(entry["rights_evidence_path"]))
        evidence_sha256 = str(entry["rights_evidence_sha256"]).lower()
        if (
            not source_id
            or source_id in seen_sources
            or not isinstance(entry["rights_basis"], str)
            or not entry["rights_basis"].strip()
            or not isinstance(entry["human_verified_by"], str)
            or not entry["human_verified_by"].strip()
            or not is_canonical_utc_timestamp(entry["human_verified_at_utc"])
            or entry["authorized_for_publication"] is not True
            or len(image_sha256) != 64
            or any(character not in "0123456789abcdef" for character in image_sha256)
            or len(evidence_sha256) != 64
            or any(character not in "0123456789abcdef" for character in evidence_sha256)
            or not evidence_path.is_file()
            or sha256_file(evidence_path) != evidence_sha256
        ):
            raise ValueError(f"Grad-CAM rights entry is invalid/duplicated for {dataset_id}.")
        seen_sources.add(source_id)
    return {"path": str(rights_path), "sha256": declared_sha256}


def derive_real_universe_contract(
    selection_plan_path: Path,
    dataset_id: str,
    cells: list[dict[str, Any]],
    expected_matrix: dict[str, tuple[tuple[str, str], ...]],
) -> dict[str, Any]:
    semantic_by_cell = _factor_mapping_by_semantic_key(expected_matrix)
    reference_universe: set[tuple[str, str, str, str]] | None = None
    cell_audits: dict[str, dict[str, Any]] = {}
    content_cache: dict[tuple[int, int, int, int], str] = {}
    for cell in cells:
        cell_id = str(cell.get("cell_id", "")).strip()
        semantic = semantic_by_cell.get(cell_id)
        if semantic is None:
            raise ValueError(f"Real-universe contract contains unknown cell {dataset_id}/{cell_id}.")
        dataset_root = resolve_path(selection_plan_path, str(cell.get("dataset_root", "")))
        expected_config = cell.get("expected_config")
        raw_manifest_path = (
            expected_config.get("lineage_manifest_path")
            if isinstance(expected_config, dict)
            else None
        )
        if raw_manifest_path:
            lineage_path = Path(str(raw_manifest_path)).expanduser()
            lineage_path = (
                lineage_path.resolve()
                if lineage_path.is_absolute()
                else (dataset_root / lineage_path).resolve()
            )
        else:
            lineage_path = dataset_root / "lineage_manifest.json"
        payload = json.loads(lineage_path.read_text(encoding="utf-8"))
        records = payload.get("records")
        if payload.get("schema_version") != 2 or not isinstance(records, list):
            raise ValueError(f"Real-universe lineage manifest is malformed: {lineage_path}")
        if any(
            isinstance(record, dict)
            and record.get("split") in {"val", "test"}
            and record.get("role") != "real"
            for record in records
        ):
            raise ValueError(f"External validation/test must be real-only: {lineage_path}")
        dataset_root = dataset_root.resolve()
        manifest_image_paths: set[Path] = set()
        for record in records:
            if not isinstance(record, dict):
                raise ValueError(f"Real-universe lineage record is malformed: {lineage_path}")
            raw_path = Path(str(record.get("path", ""))).expanduser()
            image_path = (
                raw_path.resolve()
                if raw_path.is_absolute()
                else (dataset_root / raw_path).resolve()
            )
            try:
                image_path.relative_to(dataset_root)
            except ValueError as error:
                raise ValueError(
                    f"Lineage record escapes its frozen dataset root: {lineage_path}"
                ) from error
            if (
                image_path.suffix.lower() not in IMAGE_EXTENSIONS
                or not _is_file_with_transient_io_retry(image_path)
                or image_path in manifest_image_paths
            ):
                raise ValueError(
                    f"Lineage image path is invalid, missing, or duplicated: {lineage_path}"
                )
            manifest_image_paths.add(image_path)
        disk_image_paths = {
            path.resolve()
            for path in dataset_root.rglob("*")
            if path.suffix.lower() in IMAGE_EXTENSIONS
            and _is_file_with_transient_io_retry(path)
        }
        if manifest_image_paths != disk_image_paths:
            missing_from_disk = manifest_image_paths - disk_image_paths
            missing_from_manifest = disk_image_paths - manifest_image_paths
            raise ValueError(
                "Lineage manifest does not exactly cover the on-disk image inventory "
                f"for {dataset_id}/{cell_id}: missing_on_disk={len(missing_from_disk)}, "
                f"unmanifested_on_disk={len(missing_from_manifest)}."
            )
        universe: set[tuple[str, str, str, str]] = set()
        seen_source_ids: set[str] = set()
        for record in records:
            if not isinstance(record, dict) or record.get("role") != "real":
                continue
            split = str(record.get("split", ""))
            class_name = str(record.get("class_name", "")).strip()
            source_id = str(record.get("source_id", "")).strip()
            raw_path = Path(str(record.get("path", ""))).expanduser()
            image_path = raw_path.resolve() if raw_path.is_absolute() else (dataset_root / raw_path).resolve()
            if (
                split not in {"train", "val", "test"}
                or not class_name
                or not source_id
                or source_id in seen_source_ids
                or not _is_file_with_transient_io_retry(image_path)
            ):
                raise ValueError(f"Real-universe record/path is invalid or duplicated: {lineage_path}")
            seen_source_ids.add(source_id)
            stat_result = _stat_with_transient_io_retry(image_path)
            cache_key = (
                stat_result.st_dev,
                stat_result.st_ino,
                stat_result.st_size,
                stat_result.st_mtime_ns,
            )
            if cache_key not in content_cache:
                content_cache[cache_key] = sha256_file(image_path)
            image_sha256 = content_cache[cache_key]
            universe.add((split, class_name, source_id, image_sha256))
        if not universe or {row[0] for row in universe} != {"train", "val", "test"}:
            raise ValueError(f"Real-universe contract lacks a required split: {lineage_path}")
        if reference_universe is None:
            reference_universe = universe
        elif universe != reference_universe:
            raise ValueError(
                "The 18 cells do not share the exact same split/class/source/image-hash real universe."
            )
        cell_audits[semantic] = {
            "cell_id": cell_id,
            "lineage_manifest_sha256": sha256_file(lineage_path),
            "real_record_count": len(universe),
            "real_universe_sha256": hashlib.sha256(
                "\n".join("|".join(row) for row in sorted(universe)).encode("utf-8")
            ).hexdigest(),
        }
    if set(cell_audits) != set(canonical_factor_matrix()) or reference_universe is None:
        raise ValueError(f"Real-universe contract must cover all 18 cells for {dataset_id}.")
    train_sources = sorted(row[2] for row in reference_universe if row[0] == "train")
    return {
        "real_universe_sha256": hashlib.sha256(
            "\n".join("|".join(row) for row in sorted(reference_universe)).encode("utf-8")
        ).hexdigest(),
        "train_source_ids_sha256": hashlib.sha256(
            "\n".join(train_sources).encode("utf-8")
        ).hexdigest(),
        "real_record_count": len(reference_universe),
        "external_validation_test_real_only": True,
        "cells": {key: cell_audits[key] for key in sorted(cell_audits)},
    }


def derive_traditional_cross_cell_contract(
    selection_plan_path: Path,
    dataset_id: str,
    cells: list[dict[str, Any]],
    expected_matrix: dict[str, tuple[tuple[str, str], ...]],
) -> dict[str, Any]:
    semantic_by_cell = _factor_mapping_by_semantic_key(expected_matrix)
    traditional_semantics = {
        "traditional_2to1",
        "traditional_5to1",
        "traditional_10to1",
        "control_50_50_5to1",
        "control_50_50_10to1",
    }
    identity_sets: dict[str, set[str]] = {}
    cell_audits: dict[str, dict[str, Any]] = {}
    campaign_values: set[str] = set()
    parent_manifest_hashes: set[str] = set()
    source_sets: dict[str, set[str]] = {}
    expected_builder_sha256 = sha256_file(
        Path(__file__).resolve().parent / "build_controlled_mix_dataset.py"
    )
    for cell in cells:
        cell_id = str(cell.get("cell_id", "")).strip()
        semantic = semantic_by_cell.get(cell_id)
        if semantic not in traditional_semantics:
            continue
        dataset_root = resolve_path(selection_plan_path, str(cell.get("dataset_root", "")))
        expected_config = cell.get("expected_config")
        raw_manifest_path = (
            expected_config.get("lineage_manifest_path")
            if isinstance(expected_config, dict)
            else None
        )
        if raw_manifest_path:
            lineage_path = Path(str(raw_manifest_path)).expanduser()
            lineage_path = (
                lineage_path.resolve()
                if lineage_path.is_absolute()
                else (dataset_root / lineage_path).resolve()
            )
        else:
            lineage_path = dataset_root / "lineage_manifest.json"
        build_path = dataset_root / "build_manifest.json"
        if not lineage_path.is_file() or not build_path.is_file():
            raise ValueError(f"Traditional contract lacks lineage/build evidence: {dataset_root}")
        payload = json.loads(lineage_path.read_text(encoding="utf-8"))
        build = json.loads(build_path.read_text(encoding="utf-8"))
        lineage_sha256 = sha256_file(lineage_path)
        parent_sha256 = str(payload.get("parent_manifest_sha256", "")).lower()
        build_fingerprint = str(payload.get("dataset_build_fingerprint", "")).lower()
        if (
            payload.get("schema_version") != 2
            or len(parent_sha256) != 64
            or build.get("input_lineage_manifest_sha256") != parent_sha256
            or build.get("build_fingerprint") != build_fingerprint
            or build.get("output_lineage_manifest_sha256") != lineage_sha256
            or build.get("builder_implementation_sha256") != expected_builder_sha256
            or build.get("materialization_mode") != "hardlink"
            or not build.get("output_content_fingerprint")
        ):
            raise ValueError(f"Traditional cell build/content provenance is invalid: {dataset_root}")
        parent_manifest_hashes.add(parent_sha256)
        records = payload.get("records")
        runs = payload.get("traditional_runs")
        if not isinstance(records, list) or not isinstance(runs, list):
            raise ValueError(f"Traditional cell manifest lists are malformed: {lineage_path}")
        runs_by_id = {
            str(run.get("traditional_id", "")): run
            for run in runs
            if isinstance(run, dict)
        }
        if len(runs_by_id) != len(runs):
            raise ValueError(f"Traditional IDs are empty/duplicated: {lineage_path}")
        real_sources = {
            str(record.get("source_id", ""))
            for record in records
            if isinstance(record, dict)
            and record.get("split") == "train"
            and record.get("role") == "real"
        }
        identities: set[str] = set()
        counts_by_source: dict[str, int] = {}
        referenced_ids: set[str] = set()
        for record in records:
            if (
                not isinstance(record, dict)
                or record.get("split") != "train"
                or record.get("role") != "traditional"
            ):
                continue
            traditional_id = str(record.get("traditional_id", ""))
            source_id = str(record.get("source_id", ""))
            run = runs_by_id.get(traditional_id)
            if run is None or source_id != str(run.get("source_id", "")):
                raise ValueError(f"Traditional record/run source binding is invalid: {lineage_path}")
            referenced_ids.add(traditional_id)
            campaign = {
                "recipe_sha256": str(run.get("recipe_sha256", "")).lower(),
                "implementation_sha256": str(run.get("implementation_sha256", "")).lower(),
                "implementation_revision": str(run.get("implementation_revision", "")),
                "base_seed": run.get("base_seed"),
                "seed_derivation_revision": str(run.get("seed_derivation_revision", "")),
                "software_versions": run.get("software_versions"),
                "parameters": run.get("parameters"),
            }
            if (
                campaign["seed_derivation_revision"] != "sha256-base-source-index-v1"
                or not isinstance(campaign["base_seed"], int)
                or isinstance(campaign["base_seed"], bool)
                or canonical_payload_sha256(
                    {
                        "parameters": campaign["parameters"],
                        "base_seed": campaign["base_seed"],
                        "seed_derivation_revision": campaign["seed_derivation_revision"],
                    }
                )
                != campaign["recipe_sha256"]
            ):
                raise ValueError(f"Traditional recipe/seed contract is invalid: {lineage_path}")
            index = run.get("transformation_index")
            seed = run.get("seed")
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or not isinstance(seed, int)
                or isinstance(seed, bool)
            ):
                raise ValueError(f"Traditional index/seed is invalid: {lineage_path}")
            expected_seed = int.from_bytes(
                hashlib.sha256(
                    f"{campaign['base_seed']}:{source_id}:{index}".encode("utf-8")
                ).digest()[:4],
                "big",
            )
            if seed != expected_seed:
                raise ValueError(f"Traditional seed derivation changed: {lineage_path}")
            identity = canonical_payload_sha256(
                {
                    "source_id": source_id,
                    "transformation_index": index,
                    "seed": seed,
                    "recipe_sha256": campaign["recipe_sha256"],
                    "implementation_sha256": campaign["implementation_sha256"],
                }
            )
            if identity in identities:
                raise ValueError(f"Traditional identity is duplicated: {lineage_path}")
            identities.add(identity)
            campaign_values.add(
                json.dumps(campaign, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            )
            counts_by_source[source_id] = counts_by_source.get(source_id, 0) + 1
        if referenced_ids != set(runs_by_id) or set(counts_by_source) != real_sources:
            raise ValueError(f"Traditional registry/source coverage is incomplete: {lineage_path}")
        ratio = int(canonical_factor_matrix()[semantic]["ratio"].split(":", 1)[0])
        if semantic.startswith("control_50_50_"):
            allowed = {ratio // 2, math.ceil(ratio / 2)}
            total_slots = len(real_sources) * ratio
            expected_total = total_slots // 2
            if (
                total_slots % 2
                or set(counts_by_source.values()) - allowed
                or sum(counts_by_source.values()) != expected_total
            ):
                raise ValueError(f"Traditional 50/50 allocation is not exact: {lineage_path}")
        elif set(counts_by_source.values()) != {ratio}:
            raise ValueError(f"Traditional per-source ratio is not exact: {lineage_path}")
        identity_sets[semantic] = identities
        source_sets[semantic] = real_sources
        cell_audits[semantic] = {
            "cell_id": cell_id,
            "lineage_manifest_sha256": lineage_sha256,
            "build_manifest_sha256": sha256_file(build_path),
            "parent_manifest_sha256": parent_sha256,
            "output_content_fingerprint": build["output_content_fingerprint"],
            "identity_set_sha256": hashlib.sha256(
                "\n".join(sorted(identities)).encode("utf-8")
            ).hexdigest(),
            "traditional_count": len(identities),
        }
    if set(identity_sets) != traditional_semantics:
        raise ValueError(f"Traditional contract must cover exactly five cells for {dataset_id}.")
    if len(campaign_values) != 1 or len(parent_manifest_hashes) != 1:
        raise ValueError("Materialized traditional cells do not share one campaign/full-pool parent.")
    reference_sources = next(iter(source_sets.values()))
    if any(values != reference_sources for values in source_sets.values()):
        raise ValueError("Materialized traditional cells change their real-source universe.")
    if not (
        identity_sets["traditional_2to1"]
        < identity_sets["traditional_5to1"]
        < identity_sets["traditional_10to1"]
    ):
        raise ValueError("Traditional 2:1/5:1/10:1 identity sets are not strictly nested.")
    for ratio in ("5to1", "10to1"):
        if not identity_sets[f"control_50_50_{ratio}"].issubset(
            identity_sets[f"traditional_{ratio}"]
        ):
            raise ValueError("50/50 traditional identities are not subsets of the matching pool.")
    campaign = json.loads(next(iter(campaign_values)))
    return {
        "campaign": campaign,
        "parent_manifest_sha256": next(iter(parent_manifest_hashes)),
        "source_universe_sha256": hashlib.sha256(
            "\n".join(sorted(reference_sources)).encode("utf-8")
        ).hexdigest(),
        "cells": {key: cell_audits[key] for key in sorted(cell_audits)},
        "verified_relations": {
            "single_recipe_implementation_seed_software_campaign": True,
            "nested_subsets": "2:1 strict-subset 5:1 strict-subset 10:1",
            "controls_subset_matching_traditional_pool": True,
            "hardlink_build_content_audits_bound": True,
        },
    }


def derive_generation_pool_pairing_contract(
    selection_plan_path: Path,
    dataset_id: str,
    campaign_id: str,
    cells: list[dict[str, Any]],
    expected_matrix: dict[str, tuple[tuple[str, str], ...]],
) -> dict[str, Any]:
    """Derive the compulsory LoRA/no-LoRA and nested-pool contract from all cell manifests."""

    semantic_by_cell = _factor_mapping_by_semantic_key(expected_matrix)
    real_universe_contract = derive_real_universe_contract(
        selection_plan_path, dataset_id, cells, expected_matrix
    )
    traditional_contract = derive_traditional_cross_cell_contract(
        selection_plan_path, dataset_id, cells, expected_matrix
    )
    cell_by_semantic: dict[str, dict[str, Any]] = {}
    identity_sets: dict[str, set[str]] = {}
    provenance_by_semantic: dict[str, dict[str, str]] = {}
    parent_manifest_by_adapter: dict[str, set[str]] = {"lora": set(), "no_lora": set()}
    pool_ids_by_adapter: dict[str, set[str]] = {"lora": set(), "no_lora": set()}
    pool_ids_by_semantic: dict[str, set[str]] = {}
    execution_identities_by_pool: dict[str, dict[str, set[str]]] = {
        "lora": {},
        "no_lora": {},
    }
    adapter_registries_by_semantic: dict[str, dict[str, dict[str, Any]]] = {}
    source_sets: dict[str, set[str]] = {}
    component_triplets: set[tuple[str, str, str]] = set()
    synthetic_semantics = {
        semantic_key
        for semantic_key, factors in canonical_factor_matrix().items()
        if factors["adapter_condition"] in {"lora", "no_lora"}
    }
    for cell in cells:
        cell_id = str(cell.get("cell_id", "")).strip()
        if cell_id not in semantic_by_cell:
            raise ValueError(f"Pairing contract contains an unknown cell {dataset_id}/{cell_id}.")
        semantic_key = semantic_by_cell[cell_id]
        if semantic_key not in synthetic_semantics:
            continue
        factors = dict(canonical_factor_matrix()[semantic_key])
        dataset_root = resolve_path(selection_plan_path, str(cell.get("dataset_root", "")))
        expected_config = cell.get("expected_config")
        raw_manifest_path = (
            expected_config.get("lineage_manifest_path")
            if isinstance(expected_config, dict)
            else None
        )
        if raw_manifest_path:
            lineage_path = Path(str(raw_manifest_path)).expanduser()
            if not lineage_path.is_absolute():
                lineage_path = (dataset_root / lineage_path).resolve()
            else:
                lineage_path = lineage_path.resolve()
        else:
            lineage_path = dataset_root / "lineage_manifest.json"
        if not lineage_path.is_file():
            raise ValueError(
                f"Pairing contract requires a materialized lineage manifest for {dataset_id}/{cell_id}: "
                f"{lineage_path}"
            )
        payload = json.loads(lineage_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema_version") != 2:
            raise ValueError(f"Pairing contract requires lineage schema v2: {lineage_path}")
        raw_runs = payload.get("generation_runs")
        raw_records = payload.get("records")
        raw_adapters = payload.get("adapters")
        if (
            not isinstance(raw_runs, list)
            or not isinstance(raw_records, list)
            or not isinstance(raw_adapters, list)
        ):
            raise ValueError(f"Pairing contract lineage lists are malformed: {lineage_path}")
        parent_manifest_sha256 = str(payload.get("parent_manifest_sha256", "")).lower()
        dataset_build_fingerprint = str(payload.get("dataset_build_fingerprint", "")).lower()
        build_manifest_path = dataset_root / "build_manifest.json"
        lineage_sha256 = sha256_file(lineage_path)
        if (
            len(parent_manifest_sha256) != 64
            or len(dataset_build_fingerprint) != 64
            or not build_manifest_path.is_file()
        ):
            raise ValueError(f"Pairing cell lacks parent/build provenance: {lineage_path}")
        build_manifest = json.loads(build_manifest_path.read_text(encoding="utf-8"))
        expected_builder_sha256 = sha256_file(
            Path(__file__).resolve().parent / "build_controlled_mix_dataset.py"
        )
        if (
            build_manifest.get("build_fingerprint") != dataset_build_fingerprint
            or build_manifest.get("input_lineage_manifest_sha256") != parent_manifest_sha256
            or build_manifest.get("output_lineage_manifest_sha256") != lineage_sha256
            or build_manifest.get("builder_implementation_sha256") != expected_builder_sha256
            or build_manifest.get("materialization_mode") != "hardlink"
            or not isinstance(build_manifest.get("output_content_fingerprint"), str)
            or not build_manifest["output_content_fingerprint"]
        ):
            raise ValueError(f"Pairing cell build/lineage/content audit is incomplete: {dataset_root}")
        adapter_condition = factors["adapter_condition"]
        parent_manifest_by_adapter[adapter_condition].add(parent_manifest_sha256)
        runs_by_id: dict[str, dict[str, Any]] = {}
        for run in raw_runs:
            if not isinstance(run, dict):
                raise ValueError(f"Pairing contract generation run is malformed: {lineage_path}")
            generation_id = str(run.get("generation_id", "")).strip()
            if not generation_id or generation_id in runs_by_id:
                raise ValueError(f"Pairing contract generation IDs are empty/duplicated: {lineage_path}")
            runs_by_id[generation_id] = run

        identities: set[str] = set()
        provenance_by_identity: dict[str, str] = {}
        cell_pool_ids: set[str] = set()
        counts_by_source: dict[str, int] = {}
        real_train_sources = {
            str(record.get("source_id", ""))
            for record in raw_records
            if isinstance(record, dict)
            and record.get("split") == "train"
            and record.get("role") == "real"
        }
        real_train_sources_by_class: dict[str, set[str]] = {}
        for record in raw_records:
            if (
                isinstance(record, dict)
                and record.get("split") == "train"
                and record.get("role") == "real"
            ):
                real_train_sources_by_class.setdefault(
                    str(record.get("class_name", "")), set()
                ).add(str(record.get("source_id", "")))
        referenced_runs: set[str] = set()
        for record in raw_records:
            if not isinstance(record, dict):
                raise ValueError(f"Pairing contract lineage record is malformed: {lineage_path}")
            if record.get("split") != "train" or record.get("role") != "synthetic":
                continue
            source_id = str(record.get("source_id", "")).strip()
            generation_id = str(record.get("generation_id", "")).strip()
            run = runs_by_id.get(generation_id)
            if not source_id or run is None:
                raise ValueError(f"Synthetic record lacks source/run evidence: {lineage_path}")
            referenced_runs.add(generation_id)
            if (
                str(run.get("adapter_condition")) != factors["adapter_condition"]
                or str(run.get("pool_ratio")) != "10:1"
            ):
                raise ValueError(
                    f"Synthetic run does not match adapter/full-pool condition in {dataset_id}/{cell_id}."
                )
            required_identity = {
                "source_id": source_id,
                "generation_slot_id": str(run.get("generation_slot_id", "")).strip(),
                "generation_intent_sha256": str(
                    run.get("generation_intent_sha256", "")
                ).lower(),
                "generation_seed": run.get("generation_seed"),
                "caption_seed": run.get("caption_seed"),
                "guidance": run.get("guidance"),
                "steps": run.get("steps"),
                "sampler": str(run.get("sampler", "")).strip(),
                "scheduler": str(run.get("scheduler", "")).strip(),
            }
            if (
                not required_identity["generation_slot_id"]
                or not isinstance(required_identity["generation_seed"], int)
                or isinstance(required_identity["generation_seed"], bool)
                or not isinstance(required_identity["caption_seed"], int)
                or isinstance(required_identity["caption_seed"], bool)
                or not isinstance(required_identity["guidance"], (int, float))
                or isinstance(required_identity["guidance"], bool)
                or not math.isfinite(float(required_identity["guidance"]))
                or not isinstance(required_identity["steps"], int)
                or isinstance(required_identity["steps"], bool)
                or int(required_identity["steps"]) <= 0
                or not required_identity["sampler"]
                or not required_identity["scheduler"]
                or len(required_identity["generation_intent_sha256"]) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in required_identity["generation_intent_sha256"]
                )
            ):
                raise ValueError(f"Synthetic pairing identity is incomplete: {lineage_path}")
            identity = json.dumps(
                required_identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            )
            if identity in identities:
                raise ValueError(f"Synthetic pairing identity is duplicated: {lineage_path}")
            identities.add(identity)
            provenance = {
                "generation_id": generation_id,
                "pool_id": str(run.get("pool_id", "")).strip(),
                "workflow_sha256": str(run.get("workflow_sha256", "")).lower(),
                "entrypoint_sha256": str(run.get("entrypoint_sha256", "")).lower(),
                "runtime_stack_identity_sha256": (
                    None
                    if run.get("runtime_stack_identity_sha256") is None
                    else str(run.get("runtime_stack_identity_sha256")).lower()
                ),
                "imported_core_sha256": (
                    None
                    if run.get("imported_core_sha256") is None
                    else str(run.get("imported_core_sha256")).lower()
                ),
                "adapter_id": run.get("adapter_id"),
                "adapter_class_name": run.get("adapter_class_name"),
                "checkpoint_sha256": run.get("checkpoint_sha256"),
            }
            if (
                not provenance["pool_id"]
                or len(provenance["workflow_sha256"]) != 64
                or len(provenance["entrypoint_sha256"]) != 64
                or (
                    provenance["runtime_stack_identity_sha256"] is not None
                    and len(provenance["runtime_stack_identity_sha256"]) != 64
                )
            ):
                raise ValueError(f"Synthetic run provenance is incomplete: {lineage_path}")
            provenance_by_identity[identity] = json.dumps(
                provenance, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            )
            pool_ids_by_adapter[adapter_condition].add(provenance["pool_id"])
            cell_pool_ids.add(provenance["pool_id"])
            execution_identity = canonical_payload_sha256(
                {
                    "entrypoint_sha256": provenance["entrypoint_sha256"],
                    "imported_core_sha256": provenance["imported_core_sha256"],
                    "runtime_stack_identity_sha256": provenance[
                        "runtime_stack_identity_sha256"
                    ],
                }
            )
            execution_identities_by_pool[adapter_condition].setdefault(
                provenance["pool_id"], set()
            ).add(execution_identity)
            counts_by_source[source_id] = counts_by_source.get(source_id, 0) + 1
            component_triplet = tuple(
                str(run.get(key, "")).lower()
                for key in ("base_model_sha256", "text_encoder_sha256", "vae_sha256")
            )
            if any(
                len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
                for digest in component_triplet
            ):
                raise ValueError(f"Synthetic base-component hashes are incomplete: {lineage_path}")
            component_triplets.add(component_triplet)
            fit_sources = run.get("generator_fit_source_ids")
            checkpoint_sha256 = run.get("checkpoint_sha256")
            if factors["adapter_condition"] == "lora":
                if not isinstance(fit_sources, list) or not fit_sources or not checkpoint_sha256:
                    raise ValueError(f"LoRA pairing cell lacks fit/checkpoint evidence: {lineage_path}")
            elif fit_sources != [] or checkpoint_sha256 is not None:
                raise ValueError(f"No-LoRA pairing cell contains adapter evidence: {lineage_path}")

        adapter_registry_by_id: dict[str, dict[str, Any]] = {}
        for adapter in raw_adapters:
            if not isinstance(adapter, dict):
                raise ValueError(f"Pairing adapter registry is malformed: {lineage_path}")
            adapter_id = str(adapter.get("adapter_id", "")).strip()
            if not adapter_id or adapter_id in adapter_registry_by_id:
                raise ValueError(f"Pairing adapter registry IDs are empty/duplicated: {lineage_path}")
            adapter_registry_by_id[adapter_id] = adapter
        referenced_adapter_ids = {
            str(runs_by_id[generation_id].get("adapter_id", ""))
            for generation_id in referenced_runs
            if runs_by_id[generation_id].get("adapter_id") is not None
        }
        normalized_adapter_registry: dict[str, dict[str, Any]] = {}
        if adapter_condition == "no_lora":
            if raw_adapters or referenced_adapter_ids:
                raise ValueError(f"No-LoRA pairing cell contains an adapter registry: {lineage_path}")
        else:
            if referenced_adapter_ids != set(adapter_registry_by_id):
                raise ValueError(f"LoRA run/adapter registries do not exactly agree: {lineage_path}")
            for adapter_id, adapter in adapter_registry_by_id.items():
                class_name = str(adapter.get("class_name", "")).strip()
                fit_source_ids = sorted(str(value) for value in adapter.get("fit_source_ids", []))
                checkpoint_sha256 = str(adapter.get("checkpoint_sha256", "")).lower()
                normalized = {
                    "adapter_id": adapter_id,
                    "checkpoint_sha256": checkpoint_sha256,
                    "fit_source_ids": fit_source_ids,
                    "training_config_sha256": str(
                        adapter.get("training_config_sha256", "")
                    ).lower(),
                    "training_dataset_inventory_sha256": str(
                        adapter.get("training_dataset_inventory_sha256", "")
                    ).lower(),
                    "trainer_revision": str(adapter.get("trainer_revision", "")).strip(),
                }
                if (
                    not class_name
                    or class_name in normalized_adapter_registry
                    or set(fit_source_ids) != real_train_sources_by_class.get(class_name, set())
                    or any(
                        len(str(normalized[key])) != 64
                        for key in (
                            "checkpoint_sha256",
                            "training_config_sha256",
                            "training_dataset_inventory_sha256",
                        )
                    )
                    or not normalized["trainer_revision"]
                ):
                    raise ValueError(
                        f"LoRA adapter is not bound to the exact outer-train class universe: {lineage_path}"
                    )
                normalized_adapter_registry[class_name] = normalized
            for generation_id in referenced_runs:
                run = runs_by_id[generation_id]
                adapter = adapter_registry_by_id[str(run["adapter_id"])]
                if (
                    str(run.get("adapter_class_name")) != str(adapter.get("class_name"))
                    or str(run.get("checkpoint_sha256", "")).lower()
                    != str(adapter.get("checkpoint_sha256", "")).lower()
                    or sorted(str(value) for value in run.get("generator_fit_source_ids", []))
                    != sorted(str(value) for value in adapter.get("fit_source_ids", []))
                ):
                    raise ValueError(f"LoRA run disagrees with its adapter registry: {lineage_path}")
        if referenced_runs != set(runs_by_id):
            raise ValueError(f"Pairing contract requires exact run registry coverage: {lineage_path}")
        if not real_train_sources or set(counts_by_source) != real_train_sources:
            raise ValueError(f"Pairing cell does not cover every real training source: {lineage_path}")

        ratio = int(factors["ratio"].split(":", 1)[0])
        if semantic_key.startswith("control_50_50_"):
            allowed = {ratio // 2, math.ceil(ratio / 2)}
            if (
                set(counts_by_source.values()) - allowed
                or sum(counts_by_source.values()) * 2 != len(real_train_sources) * ratio
            ):
                raise ValueError(f"50/50 synthetic allocation is not exact in {dataset_id}/{cell_id}.")
        elif set(counts_by_source.values()) != {ratio}:
            raise ValueError(f"Synthetic per-source ratio is not exact in {dataset_id}/{cell_id}.")
        identity_sets[semantic_key] = identities
        provenance_by_semantic[semantic_key] = provenance_by_identity
        pool_ids_by_semantic[semantic_key] = cell_pool_ids
        adapter_registries_by_semantic[semantic_key] = normalized_adapter_registry
        source_sets[semantic_key] = real_train_sources
        cell_by_semantic[semantic_key] = {
            "cell_id": cell_id,
            "lineage_manifest_path": str(lineage_path.resolve()),
            "lineage_manifest_sha256": sha256_file(lineage_path),
            "parent_manifest_sha256": parent_manifest_sha256,
            "dataset_build_fingerprint": dataset_build_fingerprint,
            "build_manifest_sha256": sha256_file(build_manifest_path),
            "output_content_fingerprint": build_manifest["output_content_fingerprint"],
            "identity_set_sha256": hashlib.sha256(
                "\n".join(sorted(identities)).encode("utf-8")
            ).hexdigest(),
            "synthetic_count": len(identities),
            "source_count": len(real_train_sources),
            "counts_by_source_sha256": canonical_payload_sha256(
                {"counts_by_source": dict(sorted(counts_by_source.items()))}
            ),
            "provenance_mapping_sha256": canonical_payload_sha256(
                {"provenance_by_identity": dict(sorted(provenance_by_identity.items()))}
            ),
            "adapter_registry_sha256": canonical_payload_sha256(
                {"adapters_by_class": normalized_adapter_registry}
            ),
        }

    if set(cell_by_semantic) != synthetic_semantics:
        raise ValueError(
            f"Pairing contract must cover all 14 synthetic-bearing canonical cells for {dataset_id}."
        )
    if len(component_triplets) != 1:
        raise ValueError("LoRA/no-LoRA pools do not use one identical base/text/VAE component triplet.")
    if any(len(values) != 1 for values in parent_manifest_by_adapter.values()):
        raise ValueError("Each adapter condition must reuse one hash-frozen full-pool parent manifest.")
    if any(
        len(execution_identities) != 1
        for pools in execution_identities_by_pool.values()
        for execution_identities in pools.values()
    ):
        raise ValueError(
            "A generation pool_id cannot mix distinct controller/runtime execution identities."
        )
    lora_registry_values = [
        adapter_registries_by_semantic[semantic]
        for semantic in sorted(adapter_registries_by_semantic)
        if canonical_factor_matrix()[semantic]["adapter_condition"] == "lora"
    ]
    if not lora_registry_values or any(
        value != lora_registry_values[0] for value in lora_registry_values[1:]
    ):
        raise ValueError("LoRA class/checkpoint/fit-source/config/inventory mapping changes across cells.")
    if any(
        adapter_registries_by_semantic[semantic]
        for semantic in adapter_registries_by_semantic
        if canonical_factor_matrix()[semantic]["adapter_condition"] == "no_lora"
    ):
        raise ValueError("No-LoRA cells must have an empty adapter registry.")
    seen_provenance_by_adapter: dict[str, dict[str, str]] = {"lora": {}, "no_lora": {}}
    for semantic, mapping in provenance_by_semantic.items():
        adapter = canonical_factor_matrix()[semantic]["adapter_condition"]
        for identity, provenance in mapping.items():
            previous = seen_provenance_by_adapter[adapter].get(identity)
            if previous is not None and previous != provenance:
                raise ValueError(
                    "Repeated synthetic identity changes its stable generation pool_id, "
                    "generation_id, workflow, checkpoint, or adapter within an adapter condition."
                )
            seen_provenance_by_adapter[adapter][identity] = provenance
    reference_sources = next(iter(source_sets.values()))
    if any(sources != reference_sources for sources in source_sets.values()):
        raise ValueError("Synthetic cells do not share the exact same real-source universe.")
    synthetic_source_universe_sha256 = hashlib.sha256(
        "\n".join(sorted(reference_sources)).encode("utf-8")
    ).hexdigest()
    if traditional_contract["source_universe_sha256"] != synthetic_source_universe_sha256:
        raise ValueError("Synthetic and materialized-traditional cells use different source universes.")
    if real_universe_contract["train_source_ids_sha256"] != synthetic_source_universe_sha256:
        raise ValueError("Derived cells do not use the exact real outer-training source universe.")
    for ratio in ("2to1", "5to1", "10to1"):
        for adapter in ("lora", "no_lora"):
            if identity_sets[f"generative_{adapter}_{ratio}"] != identity_sets[
                f"combined_{adapter}_{ratio}"
            ]:
                raise ValueError("Generative/combined cells do not reuse the exact same synthetic subset.")
        for strategy in ("generative", "combined"):
            if identity_sets[f"{strategy}_lora_{ratio}"] != identity_sets[
                f"{strategy}_no_lora_{ratio}"
            ]:
                raise ValueError("LoRA/no-LoRA cells are not paired by exact generation intent/seed/slot.")
            lora_provenance = provenance_by_semantic[f"{strategy}_lora_{ratio}"]
            no_lora_provenance = provenance_by_semantic[f"{strategy}_no_lora_{ratio}"]
            for identity in lora_provenance:
                lora_execution = json.loads(lora_provenance[identity])
                no_lora_execution = json.loads(no_lora_provenance[identity])
                lora_core = lora_execution.get("imported_core_sha256") or lora_execution.get(
                    "entrypoint_sha256"
                )
                no_lora_core = no_lora_execution.get(
                    "imported_core_sha256"
                ) or no_lora_execution.get("entrypoint_sha256")
                lora_runtime = lora_execution.get("runtime_stack_identity_sha256")
                no_lora_runtime = no_lora_execution.get("runtime_stack_identity_sha256")
                same_recorded_runtime = (
                    lora_runtime is not None
                    and no_lora_runtime is not None
                    and lora_runtime == no_lora_runtime
                )
                if lora_core != no_lora_core and not same_recorded_runtime:
                    raise ValueError(
                        "Paired LoRA/no-LoRA generation shares neither the execution core "
                        "nor the recorded runtime stack."
                    )
    for adapter in ("lora", "no_lora"):
        for strategy in ("generative", "combined"):
            ratio_sets = [
                identity_sets[f"{strategy}_{adapter}_{ratio}"]
                for ratio in ("2to1", "5to1", "10to1")
            ]
            if not ratio_sets[0] < ratio_sets[1] < ratio_sets[2]:
                raise ValueError("Synthetic 2:1/5:1/10:1 subsets are not strictly nested.")
            pool_sets = [
                pool_ids_by_semantic[f"{strategy}_{adapter}_{ratio}"]
                for ratio in ("2to1", "5to1", "10to1")
            ]
            if not pool_sets[0] <= pool_sets[1] <= pool_sets[2]:
                raise ValueError(
                    "Nested cells do not preserve stable generation pool_id execution cohorts."
                )
        for ratio in ("2to1", "5to1", "10to1"):
            if pool_ids_by_semantic[f"generative_{adapter}_{ratio}"] != pool_ids_by_semantic[
                f"combined_{adapter}_{ratio}"
            ]:
                raise ValueError(
                    "Generative/combined cells do not reuse stable generation pool_id cohorts."
                )
        if pool_ids_by_semantic[f"generative_{adapter}_10to1"] != pool_ids_by_adapter[
            adapter
        ]:
            raise ValueError(
                "The full 10:1 cell does not cover every generation pool_id execution cohort."
            )
    for ratio in ("5to1", "10to1"):
        if not identity_sets[f"control_50_50_{ratio}"].issubset(
            identity_sets[f"generative_lora_{ratio}"]
        ):
            raise ValueError("50/50 control synthetic slots are not a subset of the paired LoRA pool.")

    contract = {
        "schema_version": 2,
        "dataset_id": dataset_id,
        "campaign_id": campaign_id,
        "base_component_sha256": {
            key: value
            for key, value in zip(
                ("base_model", "text_encoder", "vae"), next(iter(component_triplets))
            )
        },
        "source_universe_sha256": synthetic_source_universe_sha256,
        "parent_manifest_sha256_by_adapter_condition": {
            adapter: next(iter(values))
            for adapter, values in sorted(parent_manifest_by_adapter.items())
        },
        "execution_pool_ids_by_adapter_condition": {
            adapter: sorted(values)
            for adapter, values in sorted(pool_ids_by_adapter.items())
        },
        "execution_identity_sha256_by_pool_id": {
            adapter: {
                pool_id: next(iter(execution_identities))
                for pool_id, execution_identities in sorted(pools.items())
            }
            for adapter, pools in sorted(execution_identities_by_pool.items())
        },
        "lora_adapter_registry_by_class": lora_registry_values[0],
        "real_universe_contract": real_universe_contract,
        "traditional_pool_contract": traditional_contract,
        "cells": {key: cell_by_semantic[key] for key in sorted(cell_by_semantic)},
        "verified_relations": {
            "full_generation_pool_ratio": "10:1",
            "lora_no_lora_exact_pairing": True,
            "generative_combined_exact_synthetic_reuse": True,
            "nested_subsets": "2:1 strict-subset 5:1 strict-subset 10:1",
            "controls_50_50_subset_of_lora_pool": True,
            "within_condition_generation_provenance_stable": True,
            "execution_pool_cohorts_frozen_and_nested": True,
            "lora_outer_train_fit_source_registry_stable": True,
            "lora_no_lora_execution_core_or_runtime_stack_equal": True,
            "hardlink_build_content_audits_bound": True,
        },
    }
    contract["contract_payload_sha256"] = canonical_payload_sha256(contract)
    return contract


def validate_generation_pool_pairing_predeclaration(
    selection_plan_path: Path,
    dataset_id: str,
    campaign_id: str,
    cells: list[dict[str, Any]],
    expected_matrix: dict[str, tuple[tuple[str, str], ...]],
    declared_sha256: Any,
) -> dict[str, Any]:
    contract = derive_generation_pool_pairing_contract(
        selection_plan_path, dataset_id, campaign_id, cells, expected_matrix
    )
    if declared_sha256 != contract["contract_payload_sha256"]:
        raise ValueError(
            f"Selection plan generation-pool pairing hash is absent/mismatched for {dataset_id}."
        )
    return contract


def current_classifier_code_fingerprint() -> str:
    return classifier_code_fingerprint()


def require_unit_interval_metric(metrics: dict[str, Any], metric_name: str, artifacts_path: Path) -> float:
    value = metrics.get(metric_name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"External validation {metric_name} is absent: {artifacts_path}")
    numeric_value = float(value)
    if not math.isfinite(numeric_value) or not 0.0 <= numeric_value <= 1.0:
        raise ValueError(
            f"External validation {metric_name} must be finite and within [0, 1]: {artifacts_path}"
        )
    return numeric_value


def validation_metrics(
    artifacts_path: Path,
    expected_head: str,
    expected_dataset_root: Path,
    expected_config: dict[str, Any],
    expected_class_count: int,
    expected_real_source_counts: dict[str, dict[str, int]],
    expected_plan_sha256: str,
    expected_campaign_id: str,
    expected_dataset_id: str,
    expected_cell_id: str,
    expected_pairing_contract_sha256: str,
) -> tuple[float, float, dict[str, Any]]:
    payload = json.loads(artifacts_path.read_text(encoding="utf-8"))
    if payload.get("interrupted") is not False:
        raise ValueError(f"Artifact is interrupted or lacks a completed status: {artifacts_path}")
    if payload.get("classifier_code_fingerprint") != current_classifier_code_fingerprint():
        raise ValueError(f"Artifact was produced by a stale classifier implementation: {artifacts_path}")
    if payload.get("backbone_call_mode") != "propagated_train_eval_context":
        raise ValueError(f"Artifact lacks corrected backbone train/eval semantics: {artifacts_path}")
    if payload.get("variant_name") != expected_head:
        raise ValueError(
            f"Artifact variant_name does not match planned head {expected_head}: {artifacts_path}"
        )
    variant_spec = VARIANT_SPECS_BY_NAME.get(expected_head)
    if variant_spec is None:
        raise ValueError(f"Planned head has no canonical architecture: {expected_head}")
    actual_dataset_root = Path(str(payload.get("dataset_root", ""))).expanduser().resolve()
    if actual_dataset_root != expected_dataset_root:
        raise ValueError(
            f"Artifact dataset_root does not match its planned cell: {artifacts_path}"
        )
    if payload.get("classifier_lineage_safe_cv") is not True:
        raise ValueError(f"Artifact lacks classifier-lineage SGKF audit: {artifacts_path}")
    if payload.get("cv_interpretation") not in {
        "conditional_on_fixed_generator",
        "end_to_end_independent",
    }:
        raise ValueError(f"Artifact lacks an explicit generator/CV interpretation: {artifacts_path}")
    artifact_config = payload.get("config")
    if not isinstance(artifact_config, dict) or artifact_config.get("evaluate_test") is not False:
        raise ValueError(
            f"Artifact was not produced with deferred test evaluation: {artifacts_path}. "
            "Use a fresh output directory and --defer-test-evaluation for blinded selection."
        )
    predeclaration = payload.get("selection_predeclaration")
    if (
        not isinstance(predeclaration, dict)
        or predeclaration.get("bound_before_validation") is not True
        or predeclaration.get("plan_sha256") != expected_plan_sha256
        or predeclaration.get("campaign_id") != expected_campaign_id
        or predeclaration.get("dataset_id") != expected_dataset_id
        or predeclaration.get("cell_id") != expected_cell_id
        or predeclaration.get("generation_pool_pairing_contract", {}).get(
            "contract_payload_sha256"
        )
        != expected_pairing_contract_sha256
        or predeclaration.get("selector_code_sha256")
        not in (
            {sha256_file(Path(__file__).resolve())}
            | (
                {"7ec4dbd3977ef02bad857c26e5d2f8ebed61518153c7e7151d7abe6f4b672f8d"}
                if expected_plan_sha256
                == "f25934f36a4020f489c779c80c3282983fbd8e398b5ae98e0eb5f4693420e595"
                else set()
            )
        )
        or artifact_config.get("global_head_dataset_id") != expected_dataset_id
        or artifact_config.get("selection_campaign_id") != expected_campaign_id
        or artifact_config.get("selection_cell_id") != expected_cell_id
    ):
        raise ValueError(f"Artifact was not bound to this plan/cell before validation: {artifacts_path}")
    for key, expected_value in expected_config.items():
        if artifact_config.get(key) != expected_value:
            raise ValueError(
                f"Artifact config[{key!r}]={artifact_config.get(key)!r} does not match planned "
                f"cell value {expected_value!r}: {artifacts_path}"
            )
    if artifact_config.get("dense_units") != variant_spec["dense_units"]:
        raise ValueError(f"Artifact dense_units do not match canonical {expected_head}: {artifacts_path}")
    if artifact_config.get("dropout_rate") != variant_spec["dropout_rate"]:
        raise ValueError(f"Artifact dropout_rate does not match canonical {expected_head}: {artifacts_path}")
    class_names = payload.get("class_names")
    if not isinstance(class_names, list) or len(class_names) != expected_class_count:
        raise ValueError(f"Artifact class count does not match the selection plan: {artifacts_path}")
    if payload.get("real_source_counts_by_split_class") != expected_real_source_counts:
        raise ValueError(f"Artifact real-source counts do not match the frozen plan: {artifacts_path}")
    test_metrics = payload.get("test_metrics")
    if not isinstance(test_metrics, dict) or test_metrics.get("available") is not False:
        raise ValueError(f"Artifact exposes test metrics during blinded selection: {artifacts_path}")
    unexpected_test_keys = set(test_metrics) - {"available", "reason"}
    if unexpected_test_keys:
        raise ValueError(
            f"Artifact contains residual test result keys during blinded selection: {artifacts_path}"
        )
    if payload.get("saved_files", {}).get("test_predictions") is not None:
        raise ValueError(f"Artifact references test predictions during blinded selection: {artifacts_path}")
    for residue_name in (
        "artifacts_summary_test.json",
        "predictions_test.csv",
        "predictions_test.npz",
        "confusion_matrix_test.png",
        "gradcam_explainability_cases.png",
        "gradcam_explainability_cases.cases.csv",
        "gradcam_explainability_cases.audit.json",
    ):
        if (artifacts_path.parent / residue_name).exists():
            raise ValueError(
                f"Artifact directory contains residual test output {residue_name}: {artifacts_path}"
            )
    run_fingerprint = payload.get("run_fingerprint")
    lineage_fingerprint = payload.get("lineage_audit_fingerprint")
    if not isinstance(run_fingerprint, str) or not run_fingerprint:
        raise ValueError(f"Artifact lacks run_fingerprint: {artifacts_path}")
    if not isinstance(lineage_fingerprint, str) or not lineage_fingerprint:
        raise ValueError(f"Artifact lacks lineage_audit_fingerprint: {artifacts_path}")
    dataset_content_fingerprint = payload.get("dataset_content_fingerprint")
    if not isinstance(dataset_content_fingerprint, str) or not dataset_content_fingerprint:
        raise ValueError(f"Artifact lacks dataset_content_fingerprint: {artifacts_path}")
    if artifact_config.get("check_real_source_hashes") is not True:
        raise ValueError(f"Artifact did not hash every dataset image: {artifacts_path}")
    fold_summaries = payload.get("fold_summaries")
    if not isinstance(fold_summaries, list) or len(fold_summaries) != int(artifact_config["n_splits"]):
        raise ValueError(f"Artifact has incomplete fold checkpoint evidence: {artifacts_path}")
    fold_checkpoint_audit: list[dict[str, Any]] = []
    seen_folds: set[int] = set()
    for fold_summary in fold_summaries:
        if not isinstance(fold_summary, dict):
            raise ValueError(f"Artifact has malformed fold evidence: {artifacts_path}")
        fold = fold_summary.get("fold")
        checkpoint_path = Path(str(fold_summary.get("model_path", ""))).expanduser().resolve()
        checkpoint_sha256 = fold_summary.get("checkpoint_sha256")
        checkpoint_size_bytes = fold_summary.get("checkpoint_size_bytes")
        if (
            isinstance(fold, bool)
            or not isinstance(fold, int)
            or fold < 1
            or fold > int(artifact_config["n_splits"])
            or fold in seen_folds
            or not checkpoint_path.is_file()
            or sha256_file(checkpoint_path) != checkpoint_sha256
            or checkpoint_path.stat().st_size != checkpoint_size_bytes
        ):
            raise ValueError(f"Artifact fold checkpoint is missing or hash-mismatched: {artifacts_path}")
        seen_folds.add(fold)
        state_path = checkpoint_path.parent / "fold_state.json"
        if not state_path.is_file():
            raise ValueError(f"Artifact fold state is missing: {artifacts_path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state_summary = state.get("summary", {})
        if (
            state.get("status") != "completed"
            or state.get("run_fingerprint") != run_fingerprint
            or state_summary.get("checkpoint_sha256") != checkpoint_sha256
            or state_summary.get("checkpoint_size_bytes") != checkpoint_size_bytes
        ):
            raise ValueError(f"Artifact fold state/checkpoint evidence disagrees: {artifacts_path}")
        fold_checkpoint_audit.append(
            {
                "fold": fold,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_sha256": checkpoint_sha256,
                "checkpoint_size_bytes": checkpoint_size_bytes,
                "fold_state_path": str(state_path.resolve()),
                "fold_state_sha256": sha256_file(state_path),
            }
        )
    validation_prediction_audit = payload.get("saved_files", {}).get("validation_predictions")
    if not isinstance(validation_prediction_audit, dict):
        raise ValueError(f"Artifact lacks validation prediction audit: {artifacts_path}")
    prediction_paths: dict[str, Path] = {}
    for kind in ("csv", "npz"):
        prediction_path = Path(str(validation_prediction_audit.get(f"{kind}_path", "")))
        expected_hash = validation_prediction_audit.get(f"{kind}_sha256")
        if not prediction_path.is_file() or sha256_file(prediction_path) != expected_hash:
            raise ValueError(
                f"Artifact validation prediction {kind.upper()} is missing or hash-mismatched: {artifacts_path}"
            )
        prediction_paths[kind] = prediction_path

    prediction_frame = pd.read_csv(prediction_paths["csv"])
    required_prediction_columns = {
        "path",
        "source_id",
        "true_label_index",
        "predicted_label_index",
        "true_label",
        "predicted_label",
    }
    if required_prediction_columns - set(prediction_frame.columns):
        raise ValueError(f"Validation prediction CSV lacks required columns: {artifacts_path}")
    source_ids = prediction_frame["source_id"].astype(str)
    if source_ids.eq("").any() or source_ids.duplicated().any():
        raise ValueError(f"Validation source_id values must be non-empty and unique: {artifacts_path}")
    with np.load(prediction_paths["npz"], allow_pickle=False) as arrays:
        required_arrays = {
            "paths",
            "source_ids",
            "class_names",
            "y_true",
            "y_pred",
            "mean_probabilities",
            "fold_probabilities",
        }
        if required_arrays - set(arrays.files):
            raise ValueError(f"Validation prediction NPZ lacks required arrays: {artifacts_path}")
        npz_paths = arrays["paths"].astype(str)
        npz_source_ids = arrays["source_ids"].astype(str)
        npz_class_names = arrays["class_names"].astype(str).tolist()
        y_true = arrays["y_true"].astype(np.int64)
        y_pred = arrays["y_pred"].astype(np.int64)
        mean_probabilities = arrays["mean_probabilities"].astype(np.float64)
        fold_probabilities = arrays["fold_probabilities"].astype(np.float64)
    if (
        npz_class_names != class_names
        or not np.array_equal(npz_paths, prediction_frame["path"].astype(str).to_numpy())
        or not np.array_equal(npz_source_ids, source_ids.to_numpy())
        or not np.array_equal(y_true, prediction_frame["true_label_index"].astype(int).to_numpy())
        or not np.array_equal(y_pred, prediction_frame["predicted_label_index"].astype(int).to_numpy())
        or prediction_frame["true_label"].astype(str).tolist()
        != [class_names[int(label)] for label in y_true]
        or prediction_frame["predicted_label"].astype(str).tolist()
        != [class_names[int(label)] for label in y_pred]
    ):
        raise ValueError(f"Validation CSV/NPZ/class order disagree: {artifacts_path}")
    if mean_probabilities.shape != (len(prediction_frame), expected_class_count):
        raise ValueError(f"Validation mean probabilities have the wrong shape: {artifacts_path}")
    if fold_probabilities.ndim != 3 or fold_probabilities.shape[1:] != mean_probabilities.shape:
        raise ValueError(f"Validation per-fold probabilities have the wrong shape: {artifacts_path}")
    if fold_probabilities.shape[0] != int(artifact_config["n_splits"]):
        raise ValueError(f"Validation fold probability count disagrees with n_splits: {artifacts_path}")
    if (
        not np.isfinite(mean_probabilities).all()
        or not np.isfinite(fold_probabilities).all()
        or (mean_probabilities < 0).any()
        or (mean_probabilities > 1).any()
        or (fold_probabilities < 0).any()
        or (fold_probabilities > 1).any()
        or not np.allclose(mean_probabilities.sum(axis=1), 1.0, rtol=0.0, atol=1e-6)
        or not np.allclose(fold_probabilities.sum(axis=2), 1.0, rtol=0.0, atol=1e-6)
        # The inference pipeline averages float32 fold probabilities before
        # persisting them; a float64 recomputation differs by one float32 ULP.
        or not np.allclose(mean_probabilities, fold_probabilities.mean(axis=0), rtol=0.0, atol=2e-7)
        or (y_true < 0).any()
        or (y_true >= expected_class_count).any()
        or not np.array_equal(y_pred, mean_probabilities.argmax(axis=1))
    ):
        raise ValueError(f"Validation probabilities/predictions are inconsistent: {artifacts_path}")
    metrics = payload.get("validation_metrics")
    if not isinstance(metrics, dict) or metrics.get("available", True) is False:
        raise ValueError(f"External validation metrics are unavailable: {artifacts_path}")
    accuracy = require_unit_interval_metric(metrics, "accuracy", artifacts_path)
    macro_f1 = require_unit_interval_metric(metrics, "macro_f1", artifacts_path)
    recomputed_accuracy = float(np.mean(y_true == y_pred))
    recomputed_macro_f1 = float(
        f1_score(y_true, y_pred, labels=list(range(expected_class_count)), average="macro", zero_division=0)
    )
    if not math.isclose(accuracy, recomputed_accuracy, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Declared validation accuracy disagrees with per-image predictions: {artifacts_path}")
    if not math.isclose(macro_f1, recomputed_macro_f1, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Declared validation macro_f1 disagrees with per-image predictions: {artifacts_path}")
    return accuracy, macro_f1, {
        "artifact_path": str(artifacts_path),
        "artifact_summary_sha256": sha256_file(artifacts_path),
        "dataset_root": str(expected_dataset_root),
        "run_fingerprint": run_fingerprint,
        "lineage_audit_fingerprint": lineage_fingerprint,
        "cv_interpretation": payload.get("cv_interpretation"),
        "end_to_end_independent_cv": payload.get("end_to_end_independent_cv"),
        "dataset_content_fingerprint": dataset_content_fingerprint,
        "class_names": class_names,
        "real_source_counts_by_split_class": expected_real_source_counts,
        "comparison_split_fingerprints": payload.get("comparison_split_fingerprints"),
        "condition_audit": payload.get("condition_audit"),
        "validation_predictions_csv_sha256": validation_prediction_audit["csv_sha256"],
        "validation_predictions_npz_sha256": validation_prediction_audit["npz_sha256"],
        "fold_checkpoint_audit": sorted(fold_checkpoint_audit, key=lambda item: item["fold"]),
        "validation_samples": sorted(
            (
                str(source_id),
                int(true_label),
            )
            for source_id, true_label in zip(npz_source_ids, y_true)
        ),
    }


def select_global_heads(plan_path: Path) -> dict[str, Any]:
    plan_path = plan_path.expanduser().resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan_sha256 = sha256_file(plan_path)
    if not isinstance(plan, dict) or plan.get("schema_version") != 1:
        raise ValueError("Selection plan must be a JSON object with schema_version=1.")
    heads = plan.get("head_order")
    datasets = plan.get("datasets")
    canonical_heads = list(VARIANT_SPECS_BY_NAME)
    if not isinstance(heads, list) or set(heads) != set(canonical_heads) or len(heads) != len(canonical_heads):
        raise ValueError(f"head_order must contain exactly the seven canonical heads: {canonical_heads}")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("datasets must be a non-empty list.")

    # Reject aliasing before opening any artifact.  Besides producing the most
    # actionable failure, this prevents a changed plan hash from masking reuse
    # of one result under multiple predeclared heads/cells.
    predeclared_artifact_paths: list[Path] = []
    for raw_dataset in datasets:
        if not isinstance(raw_dataset, dict) or not isinstance(raw_dataset.get("cells"), list):
            continue
        for raw_cell in raw_dataset["cells"]:
            artifacts = raw_cell.get("artifacts_by_head") if isinstance(raw_cell, dict) else None
            if not isinstance(artifacts, dict):
                continue
            predeclared_artifact_paths.extend(
                resolve_path(plan_path, str(raw_path)) for raw_path in artifacts.values()
            )
    if len(predeclared_artifact_paths) != len(set(predeclared_artifact_paths)):
        raise ValueError("Artifact path is reused by multiple heads/cells.")

    results: list[dict[str, Any]] = []
    seen_dataset_ids: set[str] = set()
    seen_artifact_paths: set[Path] = set()
    seen_run_fingerprints: set[str] = set()
    for dataset in datasets:
        if not isinstance(dataset, dict):
            raise ValueError("Each dataset selection specification must be an object.")
        dataset_id = str(dataset.get("dataset_id", "")).strip()
        campaign_id = str(dataset.get("campaign_id", "")).strip()
        cells = dataset.get("cells")
        expected_factor_cells = dataset.get("expected_factor_cells")
        head_parameter_counts = dataset.get("head_parameter_counts")
        class_count = dataset.get("class_count")
        expected_real_source_counts = dataset.get("expected_real_source_counts_by_split_class")
        raw_paired_families = dataset.get("paired_analysis_families")
        raw_gradcam_rights = dataset.get("gradcam_rights_manifest")
        raw_pairing_contract_sha256 = dataset.get(
            "generation_pool_pairing_contract_sha256"
        )
        if not dataset_id or dataset_id in seen_dataset_ids:
            raise ValueError(f"Missing or duplicate dataset_id: {dataset_id!r}")
        if not campaign_id:
            raise ValueError(f"Dataset {dataset_id} must provide a non-empty campaign_id.")
        seen_dataset_ids.add(dataset_id)
        if not isinstance(cells, list) or not cells:
            raise ValueError(f"Dataset {dataset_id} has no predeclared factorial cells.")
        if not isinstance(expected_factor_cells, list) or not expected_factor_cells:
            raise ValueError(
                f"Dataset {dataset_id} must freeze a non-empty expected_factor_cells matrix."
            )
        expected_matrix: dict[str, tuple[tuple[str, str], ...]] = {}
        for expected_cell in expected_factor_cells:
            if not isinstance(expected_cell, dict) or set(expected_cell) != {"cell_id", "factors"}:
                raise ValueError(
                    f"Dataset {dataset_id} expected_factor_cells entries must contain exactly "
                    "cell_id and factors."
                )
            expected_cell_id = str(expected_cell["cell_id"]).strip()
            expected_factors = expected_cell["factors"]
            if not expected_cell_id or expected_cell_id in expected_matrix or not isinstance(expected_factors, dict):
                raise ValueError(f"Dataset {dataset_id} has an invalid expected factorial cell.")
            expected_matrix[expected_cell_id] = factor_tuple(expected_factors)
        _factor_mapping_by_semantic_key(expected_matrix)
        generation_pool_pairing_contract = validate_generation_pool_pairing_predeclaration(
            plan_path,
            dataset_id,
            campaign_id,
            cells,
            expected_matrix,
            raw_pairing_contract_sha256,
        )
        if isinstance(class_count, bool) or not isinstance(class_count, int) or class_count <= 0:
            raise ValueError(f"Dataset {dataset_id} must provide a positive integer class_count.")
        if (
            not isinstance(expected_real_source_counts, dict)
            or set(expected_real_source_counts) != {"train", "val", "test"}
            or any(
                not isinstance(counts, dict)
                or len(counts) != class_count
                or any(
                    not isinstance(name, str)
                    or not name
                    or isinstance(count, bool)
                    or not isinstance(count, int)
                    or count <= 0
                    for name, count in counts.items()
                )
                for counts in expected_real_source_counts.values()
            )
            or len(
                {
                    tuple(sorted(counts))
                    for counts in expected_real_source_counts.values()
                }
            )
            != 1
        ):
            raise ValueError(
                f"Dataset {dataset_id} must freeze positive per-class real source counts for train/val/test."
            )
        if not isinstance(head_parameter_counts, dict) or set(head_parameter_counts) != set(heads):
            raise ValueError(
                f"Dataset {dataset_id} head_parameter_counts must map exactly all predeclared heads: {heads}"
            )
        normalized_parameter_counts: dict[str, int] = {}
        for head in heads:
            parameter_count = head_parameter_counts[head]
            if isinstance(parameter_count, bool) or not isinstance(parameter_count, int) or parameter_count <= 0:
                raise ValueError(
                    f"Dataset {dataset_id} has invalid head_parameter_counts[{head!r}]={parameter_count!r}; "
                    "expected a positive integer."
                )
            normalized_parameter_counts[str(head)] = parameter_count
            variant_spec = VARIANT_SPECS_BY_NAME.get(str(head))
            if variant_spec is None:
                raise ValueError(f"Unknown canonical head in head_order: {head}")
            derived_count = head_parameter_count(variant_spec["dense_units"], class_count)
            if parameter_count != derived_count:
                raise ValueError(
                    f"Dataset {dataset_id} head_parameter_counts[{head!r}]={parameter_count} "
                    f"does not match the derived canonical count {derived_count}."
                )

        accuracy_values_by_head: dict[str, list[float]] = {str(head): [] for head in heads}
        macro_f1_values_by_head: dict[str, list[float]] = {str(head): [] for head in heads}
        evidence: list[dict[str, Any]] = []
        seen_cell_ids: set[str] = set()
        seen_factor_tuples: set[tuple[tuple[str, str], ...]] = set()
        reference_class_names: list[str] | None = None
        reference_comparison_fingerprints: dict[str, str] | None = None
        reference_validation_samples: list[tuple[str, int]] | None = None
        for cell in cells:
            if not isinstance(cell, dict):
                raise ValueError(f"Dataset {dataset_id} contains a non-object cell.")
            cell_id = str(cell.get("cell_id", "")).strip()
            artifacts_by_head = cell.get("artifacts_by_head")
            expected_config = cell.get("expected_config")
            dataset_root_raw = cell.get("dataset_root")
            factors = cell.get("factors")
            if not cell_id or cell_id in seen_cell_ids:
                raise ValueError(f"Dataset {dataset_id} has missing/duplicate cell_id {cell_id!r}.")
            seen_cell_ids.add(cell_id)
            if not isinstance(artifacts_by_head, dict) or set(artifacts_by_head) != set(heads):
                raise ValueError(
                    f"Cell {dataset_id}/{cell_id} must contain exactly all predeclared heads: {heads}"
                )
            if not isinstance(expected_config, dict) or not expected_config:
                raise ValueError(
                    f"Cell {dataset_id}/{cell_id} must provide a non-empty expected_config mapping."
                )
            missing_planned_keys = REQUIRED_PLANNED_CONFIG_KEYS - set(expected_config)
            if missing_planned_keys:
                raise ValueError(
                    f"Cell {dataset_id}/{cell_id} expected_config lacks canonical keys: "
                    + ", ".join(sorted(missing_planned_keys))
                )
            for key, canonical_value in CANONICAL_PROTOCOL.items():
                if expected_config.get(key) != canonical_value:
                    raise ValueError(
                        f"Cell {dataset_id}/{cell_id} expected_config[{key!r}] must equal canonical "
                        f"value {canonical_value!r}."
                    )
            if not isinstance(dataset_root_raw, str) or not dataset_root_raw.strip():
                raise ValueError(f"Cell {dataset_id}/{cell_id} must predeclare dataset_root.")
            if not isinstance(factors, dict):
                raise ValueError(f"Cell {dataset_id}/{cell_id} factors must be an object.")
            normalized_factor_tuple = factor_tuple(factors)
            if normalized_factor_tuple in seen_factor_tuples:
                raise ValueError(f"Cell {dataset_id}/{cell_id} has empty or duplicate factor tuple.")
            seen_factor_tuples.add(normalized_factor_tuple)
            if expected_matrix.get(cell_id) != normalized_factor_tuple:
                raise ValueError(
                    f"Cell {dataset_id}/{cell_id} is absent from or disagrees with the frozen "
                    "expected_factor_cells matrix."
                )
            expected_dataset_root = resolve_path(plan_path, dataset_root_raw)
            cell_content_fingerprint: str | None = None
            for head in heads:
                artifact_path = resolve_path(plan_path, str(artifacts_by_head[head]))
                if artifact_path in seen_artifact_paths:
                    raise ValueError(f"Artifact path is reused by multiple heads/cells: {artifact_path}")
                seen_artifact_paths.add(artifact_path)
                accuracy, macro_f1, artifact_evidence = validation_metrics(
                    artifact_path,
                    expected_head=str(head),
                    expected_dataset_root=expected_dataset_root,
                    expected_config=expected_config,
                    expected_class_count=class_count,
                    expected_real_source_counts=expected_real_source_counts,
                    expected_plan_sha256=plan_sha256,
                    expected_campaign_id=campaign_id,
                    expected_dataset_id=dataset_id,
                    expected_cell_id=cell_id,
                    expected_pairing_contract_sha256=generation_pool_pairing_contract[
                        "contract_payload_sha256"
                    ],
                )
                run_fingerprint = str(artifact_evidence["run_fingerprint"])
                if run_fingerprint in seen_run_fingerprints:
                    raise ValueError(
                        f"run_fingerprint is reused by multiple heads/cells: {run_fingerprint}"
                    )
                seen_run_fingerprints.add(run_fingerprint)
                artifact_class_names = artifact_evidence["class_names"]
                comparison_fingerprints = artifact_evidence["comparison_split_fingerprints"]
                validation_samples = artifact_evidence["validation_samples"]
                if (
                    not isinstance(comparison_fingerprints, dict)
                    or set(comparison_fingerprints)
                    != {"real_train", "external_val", "external_test"}
                    or any(not isinstance(value, str) or not value for value in comparison_fingerprints.values())
                ):
                    raise ValueError(f"Artifact lacks comparable real/val/test fingerprints: {artifact_path}")
                if reference_class_names is None:
                    reference_class_names = artifact_class_names
                    reference_comparison_fingerprints = comparison_fingerprints
                    reference_validation_samples = validation_samples
                elif (
                    artifact_class_names != reference_class_names
                    or comparison_fingerprints != reference_comparison_fingerprints
                    or validation_samples != reference_validation_samples
                ):
                    raise ValueError(
                        f"Artifact does not use the same class order and real/validation/test source universe: "
                        f"{artifact_path}"
                    )
                current_content_fingerprint = str(artifact_evidence["dataset_content_fingerprint"])
                if cell_content_fingerprint is None:
                    cell_content_fingerprint = current_content_fingerprint
                elif current_content_fingerprint != cell_content_fingerprint:
                    raise ValueError(
                        f"Heads within cell {dataset_id}/{cell_id} use different dataset content."
                    )
                condition_audit = artifact_evidence["condition_audit"]
                if not isinstance(condition_audit, dict) or any(
                    str(condition_audit.get(key, "")) != str(value)
                    for key, value in factors.items()
                ):
                    raise ValueError(
                        f"Artifact lineage-derived condition audit disagrees with planned factors: {artifact_path}"
                    )
                accuracy_values_by_head[str(head)].append(accuracy)
                macro_f1_values_by_head[str(head)].append(macro_f1)
                evidence.append(
                    {
                        "cell_id": cell_id,
                        "head": head,
                        "external_validation_accuracy": accuracy,
                        "external_validation_macro_f1": macro_f1,
                        "expected_config": expected_config,
                        "factors": factors,
                        **artifact_evidence,
                    }
                )

        if seen_cell_ids != set(expected_matrix):
            missing = sorted(set(expected_matrix) - seen_cell_ids)
            unexpected = sorted(seen_cell_ids - set(expected_matrix))
            raise ValueError(
                f"Dataset {dataset_id} does not exactly realize expected_factor_cells; "
                f"missing={missing}, unexpected={unexpected}."
            )

        paired_analysis_families = validate_paired_analysis_predeclaration(
            selection_plan_path=plan_path,
            dataset_id=dataset_id,
            raw_families=raw_paired_families,
            expected_matrix=expected_matrix,
            cells=cells,
            heads=[str(head) for head in heads],
        )
        gradcam_rights_manifest = validate_gradcam_rights_predeclaration(
            plan_path, dataset_id, raw_gradcam_rights
        )

        mean_accuracies = {
            head: fmean(values) for head, values in accuracy_values_by_head.items()
        }
        mean_macro_f1 = {
            head: fmean(values) for head, values in macro_f1_values_by_head.items()
        }
        selection_keys = {
            str(head): (
                -mean_accuracies[str(head)],
                -mean_macro_f1[str(head)],
                normalized_parameter_counts[str(head)],
                str(head),
            )
            for head in heads
        }
        selected_head = min((str(head) for head in heads), key=lambda head: selection_keys[head])
        results.append(
            {
                "dataset_id": dataset_id,
                "campaign_id": campaign_id,
                "class_count": class_count,
                "expected_real_source_counts_by_split_class": expected_real_source_counts,
                "selection_rule": [
                    "maximum unweighted mean external validation accuracy",
                    "maximum unweighted mean external validation macro-F1 on exact accuracy tie",
                    "minimum head parameter count on exact metric tie",
                    "alphabetically smallest head alias on exact metric and parameter tie",
                ],
                "numeric_tie_policy": (
                    "No rounding or epsilon tolerance: subsequent criteria apply only when computed "
                    "floating-point means compare exactly equal."
                ),
                "predeclared_cell_count": len(cells),
                "expected_factor_cells": expected_factor_cells,
                "paired_analysis_families": paired_analysis_families,
                "gradcam_rights_manifest": gradcam_rights_manifest,
                "generation_pool_pairing_contract": generation_pool_pairing_contract,
                "mean_external_validation_accuracy_by_head": mean_accuracies,
                "mean_external_validation_macro_f1_by_head": mean_macro_f1,
                "head_parameter_counts": normalized_parameter_counts,
                "selection_key_by_head": {
                    head: list(selection_key) for head, selection_key in selection_keys.items()
                },
                "selected_head": selected_head,
                "evidence": evidence,
            }
        )

    result = {
        "schema_version": SELECTION_CERTIFICATE_SCHEMA_VERSION,
        "selection_uses_test_metrics": False,
        "classifier_code_fingerprint": current_classifier_code_fingerprint(),
        "selector_code_sha256": sha256_file(Path(__file__).resolve()),
        "plan_path": str(plan_path),
        "plan_sha256": sha256_file(plan_path),
        "head_order": list(heads),
        "datasets": results,
    }
    result["certificate_payload_sha256"] = canonical_payload_sha256(result)
    return result


def load_selection_certificate(selection_path: Path) -> dict[str, Any]:
    """Load and internally revalidate an immutable validation-only selection result."""

    selection_path = selection_path.expanduser().resolve()
    payload = json.loads(selection_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != SELECTION_CERTIFICATE_SCHEMA_VERSION:
        raise ValueError(
            f"Global-head selection must use schema_version={SELECTION_CERTIFICATE_SCHEMA_VERSION}: "
            f"{selection_path}"
        )
    declared_payload_hash = payload.get("certificate_payload_sha256")
    unsigned_payload = dict(payload)
    unsigned_payload.pop("certificate_payload_sha256", None)
    if not isinstance(declared_payload_hash, str) or canonical_payload_sha256(unsigned_payload) != declared_payload_hash:
        raise ValueError(f"Global-head selection payload hash is absent or mismatched: {selection_path}")
    if payload.get("selection_uses_test_metrics") is not False:
        raise ValueError(f"Global-head selection is not certified test-blind: {selection_path}")
    if payload.get("classifier_code_fingerprint") != current_classifier_code_fingerprint():
        raise ValueError(f"Global-head selection was produced by stale classifier/selection code: {selection_path}")
    if payload.get("selector_code_sha256") != sha256_file(Path(__file__).resolve()):
        raise ValueError(f"Global-head selection was produced by a stale selector: {selection_path}")
    plan_path = Path(str(payload.get("plan_path", ""))).expanduser().resolve()
    if not plan_path.is_file() or sha256_file(plan_path) != payload.get("plan_sha256"):
        raise ValueError(f"Frozen selection plan is missing or hash-mismatched: {selection_path}")
    frozen_plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(frozen_plan, dict) or frozen_plan.get("schema_version") != 1:
        raise ValueError(f"Frozen selection plan is malformed: {selection_path}")
    frozen_plan_datasets = frozen_plan.get("datasets")
    if not isinstance(frozen_plan_datasets, list):
        raise ValueError(f"Frozen selection plan has no datasets: {selection_path}")

    heads = payload.get("head_order")
    canonical_heads = list(VARIANT_SPECS_BY_NAME)
    if not isinstance(heads, list) or set(heads) != set(canonical_heads) or len(heads) != len(canonical_heads):
        raise ValueError(f"Selection certificate does not contain exactly the canonical heads: {selection_path}")
    datasets = payload.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError(f"Selection certificate has no datasets: {selection_path}")

    seen_dataset_ids: set[str] = set()
    for dataset in datasets:
        if not isinstance(dataset, dict):
            raise ValueError(f"Selection certificate contains a non-object dataset: {selection_path}")
        dataset_id = str(dataset.get("dataset_id", "")).strip()
        campaign_id = str(dataset.get("campaign_id", "")).strip()
        cell_count = dataset.get("predeclared_cell_count")
        class_count = dataset.get("class_count")
        expected_real_source_counts = dataset.get("expected_real_source_counts_by_split_class")
        evidence = dataset.get("evidence")
        parameter_counts = dataset.get("head_parameter_counts")
        expected_factor_cells = dataset.get("expected_factor_cells")
        if not dataset_id or dataset_id in seen_dataset_ids or not campaign_id:
            raise ValueError(f"Selection certificate has a missing/duplicate dataset or campaign id.")
        seen_dataset_ids.add(dataset_id)
        if isinstance(cell_count, bool) or not isinstance(cell_count, int) or cell_count <= 0:
            raise ValueError(f"Selection certificate has invalid cell count for {dataset_id}.")
        if isinstance(class_count, bool) or not isinstance(class_count, int) or class_count <= 0:
            raise ValueError(f"Selection certificate has invalid class count for {dataset_id}.")
        if not isinstance(expected_real_source_counts, dict):
            raise ValueError(f"Selection certificate lacks frozen real-source counts for {dataset_id}.")
        if (
            set(expected_real_source_counts) != {"train", "val", "test"}
            or any(
                not isinstance(counts, dict)
                or len(counts) != class_count
                or any(
                    not isinstance(count, int) or isinstance(count, bool) or count <= 0
                    for count in counts.values()
                )
                for counts in expected_real_source_counts.values()
            )
        ):
            raise ValueError(f"Selection certificate has invalid real-source counts for {dataset_id}.")
        if not isinstance(parameter_counts, dict) or set(parameter_counts) != set(heads):
            raise ValueError(f"Selection certificate has incomplete head sizes for {dataset_id}.")
        for head in heads:
            expected_count = head_parameter_count(VARIANT_SPECS_BY_NAME[str(head)]["dense_units"], class_count)
            if parameter_counts.get(head) != expected_count:
                raise ValueError(f"Selection certificate has a noncanonical head size for {dataset_id}/{head}.")
        if not isinstance(expected_factor_cells, list) or len(expected_factor_cells) != cell_count:
            raise ValueError(f"Selection certificate has an incomplete factorial matrix for {dataset_id}.")
        expected_matrix: dict[str, tuple[tuple[str, str], ...]] = {}
        for item in expected_factor_cells:
            if not isinstance(item, dict) or set(item) != {"cell_id", "factors"} or not isinstance(item["factors"], dict):
                raise ValueError(f"Selection certificate has an invalid factorial matrix for {dataset_id}.")
            cell_id = str(item["cell_id"]).strip()
            if not cell_id or cell_id in expected_matrix:
                raise ValueError(f"Selection certificate has duplicate factorial cells for {dataset_id}.")
            expected_matrix[cell_id] = factor_tuple(item["factors"])
        matching_plan_datasets = [
            item
            for item in frozen_plan_datasets
            if isinstance(item, dict) and item.get("dataset_id") == dataset_id
        ]
        if len(matching_plan_datasets) != 1:
            raise ValueError(f"Frozen selection plan lacks unique dataset {dataset_id}.")
        plan_dataset = matching_plan_datasets[0]
        normalized_paired_families = validate_paired_analysis_predeclaration(
            selection_plan_path=plan_path,
            dataset_id=dataset_id,
            raw_families=plan_dataset.get("paired_analysis_families"),
            expected_matrix=expected_matrix,
            cells=plan_dataset.get("cells") if isinstance(plan_dataset.get("cells"), list) else [],
            heads=[str(head) for head in heads],
        )
        if dataset.get("paired_analysis_families") != normalized_paired_families:
            raise ValueError(
                f"Selection certificate paired-family predeclaration changed for {dataset_id}."
            )
        normalized_gradcam_rights = validate_gradcam_rights_predeclaration(
            plan_path, dataset_id, plan_dataset.get("gradcam_rights_manifest")
        )
        if dataset.get("gradcam_rights_manifest") != normalized_gradcam_rights:
            raise ValueError(
                f"Selection certificate Grad-CAM rights predeclaration changed for {dataset_id}."
            )
        normalized_pairing_contract = validate_generation_pool_pairing_predeclaration(
            plan_path,
            dataset_id,
            campaign_id,
            plan_dataset.get("cells") if isinstance(plan_dataset.get("cells"), list) else [],
            expected_matrix,
            plan_dataset.get("generation_pool_pairing_contract_sha256"),
        )
        if dataset.get("generation_pool_pairing_contract") != normalized_pairing_contract:
            raise ValueError(
                f"Selection certificate generation-pool pairing contract changed for {dataset_id}."
            )
        if not isinstance(evidence, list) or len(evidence) != cell_count * len(heads):
            raise ValueError(f"Selection certificate evidence is incomplete for {dataset_id}.")

        metrics_by_head: dict[str, dict[str, list[float]]] = {
            str(head): {"accuracy": [], "macro_f1": []} for head in heads
        }
        seen_pairs: set[tuple[str, str]] = set()
        for item in evidence:
            if not isinstance(item, dict):
                raise ValueError(f"Selection certificate evidence is malformed for {dataset_id}.")
            cell_id = str(item.get("cell_id", "")).strip()
            head = str(item.get("head", "")).strip()
            pair = (cell_id, head)
            factors = item.get("factors")
            if (
                cell_id not in expected_matrix
                or head not in metrics_by_head
                or pair in seen_pairs
                or not isinstance(factors, dict)
                or factor_tuple(factors) != expected_matrix[cell_id]
                or item.get("real_source_counts_by_split_class") != expected_real_source_counts
            ):
                raise ValueError(f"Selection certificate evidence disagrees with its matrix for {dataset_id}.")
            seen_pairs.add(pair)
            for source_key, destination_key in (
                ("external_validation_accuracy", "accuracy"),
                ("external_validation_macro_f1", "macro_f1"),
            ):
                value = item.get(source_key)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"Selection certificate metric is absent for {dataset_id}/{cell_id}/{head}.")
                value = float(value)
                if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                    raise ValueError(f"Selection certificate metric is invalid for {dataset_id}/{cell_id}/{head}.")
                metrics_by_head[head][destination_key].append(value)

        mean_accuracies = {
            head: fmean(metrics_by_head[head]["accuracy"]) for head in metrics_by_head
        }
        mean_macro_f1 = {
            head: fmean(metrics_by_head[head]["macro_f1"]) for head in metrics_by_head
        }
        selection_keys = {
            head: (-mean_accuracies[head], -mean_macro_f1[head], parameter_counts[head], head)
            for head in metrics_by_head
        }
        selected_head = min(metrics_by_head, key=lambda head: selection_keys[head])
        if (
            dataset.get("mean_external_validation_accuracy_by_head") != mean_accuracies
            or dataset.get("mean_external_validation_macro_f1_by_head") != mean_macro_f1
            or dataset.get("selection_key_by_head")
            != {head: list(selection_keys[head]) for head in metrics_by_head}
            or dataset.get("selected_head") != selected_head
        ):
            raise ValueError(f"Selection decision does not recompute exactly for {dataset_id}.")
    return payload


def validate_test_selection_gate(
    selection_path: Path,
    dataset_id: str,
    expected_head: str,
    dataset_root: Path,
    class_count: int,
    current_config: dict[str, Any],
    dataset_content_fingerprint: str,
    comparison_split_fingerprints: dict[str, str],
    condition_audit: dict[str, str],
    real_source_counts_by_split_class: dict[str, dict[str, int]],
    allow_post_selection_sensitivity: bool = False,
) -> dict[str, Any]:
    """Authorize test inference only for the globally validation-selected head/cell."""

    payload = load_selection_certificate(selection_path)
    matches = [item for item in payload["datasets"] if item["dataset_id"] == dataset_id]
    if len(matches) != 1:
        raise ValueError(f"Selection certificate does not contain exactly one dataset_id={dataset_id!r}.")
    dataset = matches[0]
    selected_head = str(dataset["selected_head"])
    if expected_head != selected_head and not allow_post_selection_sensitivity:
        raise ValueError(
            f"Test evaluation rejected: {expected_head} is not the frozen global head "
            f"{selected_head} for dataset {dataset_id}."
        )
    if dataset["class_count"] != class_count:
        raise ValueError(f"Selection class count does not match current dataset {dataset_id}.")
    if dataset["expected_real_source_counts_by_split_class"] != real_source_counts_by_split_class:
        raise ValueError(f"Frozen real-source counts do not match current dataset {dataset_id}.")

    normalized_root = dataset_root.expanduser().resolve()
    candidate_cells: list[dict[str, Any]] = []
    for evidence in dataset["evidence"]:
        if evidence.get("head") != expected_head:
            continue
        expected_config = evidence.get("expected_config")
        if not isinstance(expected_config, dict) or any(
            current_config.get(key) != value for key, value in expected_config.items()
        ):
            continue
        if Path(str(evidence.get("dataset_root", ""))).expanduser().resolve() != normalized_root:
            continue
        if evidence.get("dataset_content_fingerprint") != dataset_content_fingerprint:
            continue
        if evidence.get("comparison_split_fingerprints") != comparison_split_fingerprints:
            continue
        if evidence.get("condition_audit") != condition_audit:
            continue
        candidate_cells.append(evidence)
    if len(candidate_cells) != 1:
        raise ValueError(
            f"Test evaluation rejected: current dataset/config does not match exactly one frozen "
            f"validation cell for {dataset_id}/{selected_head}."
        )
    matched = candidate_cells[0]
    source_artifact_path = Path(str(matched.get("artifact_path", ""))).expanduser().resolve()
    if (
        not source_artifact_path.is_file()
        or sha256_file(source_artifact_path) != matched.get("artifact_summary_sha256")
    ):
        raise ValueError(
            f"Frozen validation-only artifact is missing, changed, or belongs to another output cell: "
            f"{source_artifact_path}"
        )
    expected_output_dir = Path(str(current_config.get("output_dir", ""))).expanduser().resolve()
    if source_artifact_path.parent != expected_output_dir:
        raise ValueError("Test evaluation must reuse the exact output cell selected on validation.")
    checkpoint_audit = matched.get("fold_checkpoint_audit")
    if not isinstance(checkpoint_audit, list) or len(checkpoint_audit) != int(current_config["n_splits"]):
        raise ValueError("Frozen selection has incomplete checkpoint evidence.")
    for fold in checkpoint_audit:
        checkpoint_path = Path(str(fold.get("checkpoint_path", ""))).expanduser().resolve()
        state_path = Path(str(fold.get("fold_state_path", ""))).expanduser().resolve()
        if (
            not checkpoint_path.is_file()
            or sha256_file(checkpoint_path) != fold.get("checkpoint_sha256")
            or checkpoint_path.stat().st_size != fold.get("checkpoint_size_bytes")
            or not state_path.is_file()
            or sha256_file(state_path) != fold.get("fold_state_sha256")
        ):
            raise ValueError("A frozen validation checkpoint/state changed before test evaluation.")
    return {
        "authorized": True,
        "selection_path": str(selection_path.expanduser().resolve()),
        "selection_sha256": sha256_file(selection_path.expanduser().resolve()),
        "certificate_payload_sha256": payload["certificate_payload_sha256"],
        "plan_path": payload["plan_path"],
        "plan_sha256": payload["plan_sha256"],
        "campaign_id": dataset["campaign_id"],
        "dataset_id": dataset_id,
        "cell_id": matched["cell_id"],
        "selected_head": selected_head,
        "evaluated_head": expected_head,
        "evaluation_role": (
            "primary_selected_head"
            if expected_head == selected_head
            else "post_selection_sensitivity_no_selection_claim"
        ),
        "publication_primary": expected_head == selected_head,
        "paired_analysis_families": dataset["paired_analysis_families"],
        "gradcam_rights_manifest": dataset["gradcam_rights_manifest"],
        "generation_pool_pairing_contract": dataset[
            "generation_pool_pairing_contract"
        ],
        "validation_only_artifact_path": str(source_artifact_path),
        "validation_only_artifact_sha256": matched["artifact_summary_sha256"],
        "validation_predictions_csv_sha256": matched["validation_predictions_csv_sha256"],
        "validation_predictions_npz_sha256": matched["validation_predictions_npz_sha256"],
        "selection_uses_test_metrics": False,
    }


def validate_selection_plan_predeclaration(
    plan_path: Path,
    dataset_id: str,
    campaign_id: str,
    cell_id: str,
    dataset_root: Path,
    class_count: int,
    current_config: dict[str, Any],
    real_source_counts_by_split_class: dict[str, dict[str, int]],
    condition_audit: dict[str, Any],
) -> dict[str, Any]:
    """Bind a validation-only run to a frozen plan before metrics exist."""

    plan_path = plan_path.expanduser().resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("schema_version") != 1:
        raise ValueError("Selection predeclaration plan must have schema_version=1.")
    datasets = plan.get("datasets")
    matches = [item for item in datasets if isinstance(item, dict) and item.get("dataset_id") == dataset_id] if isinstance(datasets, list) else []
    if len(matches) != 1:
        raise ValueError(f"Predeclaration plan lacks unique dataset_id={dataset_id!r}.")
    dataset = matches[0]
    if (
        dataset.get("campaign_id") != campaign_id
        or dataset.get("class_count") != class_count
        or dataset.get("expected_real_source_counts_by_split_class")
        != real_source_counts_by_split_class
    ):
        raise ValueError(f"Predeclaration dataset identity/counts disagree for {dataset_id}.")
    cells = dataset.get("cells")
    cell_matches = [item for item in cells if isinstance(item, dict) and item.get("cell_id") == cell_id] if isinstance(cells, list) else []
    if len(cell_matches) != 1:
        raise ValueError(f"Predeclaration plan lacks unique cell_id={cell_id!r}.")
    cell = cell_matches[0]
    if resolve_path(plan_path, str(cell.get("dataset_root", ""))) != dataset_root.resolve():
        raise ValueError(f"Predeclared dataset_root disagrees for {dataset_id}/{cell_id}.")
    factors = cell.get("factors")
    if not isinstance(factors, dict) or any(
        str(condition_audit.get(key, "")) != str(value) for key, value in factors.items()
    ):
        raise ValueError(f"Predeclared factors disagree for {dataset_id}/{cell_id}.")
    expected_config = cell.get("expected_config")
    if not isinstance(expected_config, dict) or any(
        current_config.get(key) != value for key, value in expected_config.items()
    ):
        raise ValueError(f"Predeclared classifier config disagrees for {dataset_id}/{cell_id}.")
    expected_matrix = dataset.get("expected_factor_cells")
    if not isinstance(expected_matrix, list):
        raise ValueError(f"Predeclaration matrix is absent for {dataset_id}.")
    matrix_mapping = {
        str(item.get("cell_id", "")): factor_tuple(item.get("factors", {}))
        for item in expected_matrix
        if isinstance(item, dict) and isinstance(item.get("factors"), dict)
    }
    if set(matrix_mapping) != {
        str(item.get("cell_id", "")) for item in cells if isinstance(item, dict)
    } or matrix_mapping.get(cell_id) != factor_tuple(factors):
        raise ValueError(f"Predeclaration matrix/cell list is incomplete for {dataset_id}.")
    heads = plan.get("head_order")
    if not isinstance(heads, list):
        raise ValueError("Predeclaration plan lacks head_order.")
    paired_analysis_families = validate_paired_analysis_predeclaration(
        selection_plan_path=plan_path,
        dataset_id=dataset_id,
        raw_families=dataset.get("paired_analysis_families"),
        expected_matrix=matrix_mapping,
        cells=cells,
        heads=[str(head) for head in heads],
    )
    gradcam_rights_manifest = validate_gradcam_rights_predeclaration(
        plan_path, dataset_id, dataset.get("gradcam_rights_manifest")
    )
    generation_pool_pairing_contract = validate_generation_pool_pairing_predeclaration(
        plan_path,
        dataset_id,
        campaign_id,
        cells,
        matrix_mapping,
        dataset.get("generation_pool_pairing_contract_sha256"),
    )
    return {
        "bound_before_validation": True,
        "plan_path": str(plan_path),
        "plan_sha256": sha256_file(plan_path),
        "campaign_id": campaign_id,
        "dataset_id": dataset_id,
        "cell_id": cell_id,
        "factors": factors,
        "paired_analysis_families": paired_analysis_families,
        "gradcam_rights_manifest": gradcam_rights_manifest,
        "generation_pool_pairing_contract": generation_pool_pairing_contract,
        "selector_code_sha256": sha256_file(Path(__file__).resolve()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select one global head per dataset from external validation.")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", default="global_head_selection.json")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = select_global_heads(Path(args.plan))
    print(json.dumps(result, indent=2, ensure_ascii=True))
    if not args.dry_run:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=True), encoding="utf-8")


if __name__ == "__main__":
    main()
