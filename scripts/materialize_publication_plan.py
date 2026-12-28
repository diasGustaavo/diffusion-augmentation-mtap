#!/usr/bin/env python3
"""Freeze the complete v4 18-cell x 7-head publication campaign plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from experiment_protocol import CANONICAL_PROTOCOL
from select_global_head import (
    canonical_factor_matrix,
    canonical_paired_contrasts,
    derive_generation_pool_pairing_contract,
    validate_gradcam_rights_predeclaration,
)
from variant_protocol import VARIANT_SPECS, head_parameter_count


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, indent=2, ensure_ascii=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def parse_dataset_spec(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use DATASET_ID=/absolute/cells/root.")
    dataset_id, raw_root = value.split("=", 1)
    if not dataset_id.strip() or not raw_root.strip():
        raise argparse.ArgumentTypeError("Dataset ID/root must be non-empty.")
    return dataset_id.strip(), Path(raw_root).expanduser().resolve()


def real_counts(lineage_path: Path) -> tuple[int, dict[str, dict[str, int]]]:
    payload = json.loads(lineage_path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if payload.get("schema_version") != 2 or not isinstance(records, list):
        raise ValueError(f"Invalid lineage schema: {lineage_path}")
    counts: dict[str, dict[str, int]] = {split: {} for split in ("train", "val", "test")}
    for record in records:
        if not isinstance(record, dict) or record.get("role") != "real":
            continue
        split = str(record.get("split"))
        # The classifier reports ImageNet-subset display labels without the
        # numeric directory prefix; freeze the same class identity in plans.
        class_name = re.sub(r"^\s*\d+\s*-\s*", "", str(record.get("class_name", ""))).strip()
        if split in counts and class_name:
            counts[split][class_name] = counts[split].get(class_name, 0) + 1
    class_names = set(counts["train"])
    if (
        not class_names
        or any(set(counts[split]) != class_names for split in counts)
        or any(value <= 0 for split in counts.values() for value in split.values())
    ):
        raise ValueError(f"Real class/split universe is incomplete: {lineage_path}")
    return len(class_names), counts


def endpoint(cell: dict[str, Any], label: str) -> dict[str, Any]:
    return {
        "label": label,
        "cell_id": cell["cell_id"],
        "factors": cell["factors"],
        "artifacts_by_head": {
            head: str(Path(path).parent / "artifacts_summary_test.json")
            for head, path in cell["artifacts_by_head"].items()
        },
    }


def build_campaign(
    dataset_specs: list[tuple[str, Path]],
    output_dir: Path,
    checkpoint_root: Path,
    campaign_id: str,
    rights_by_dataset: dict[str, Path] | None = None,
) -> dict[str, Any]:
    output_dir = output_dir.expanduser().resolve()
    checkpoint_root = checkpoint_root.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"Plan output directory must be new/empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = output_dir / "selection_plan_v4.json"
    selection_path = output_dir / "global_head_selection_v4.json"
    heads = [str(spec["variant_name"]) for spec in VARIANT_SPECS]
    factors_by_semantic = canonical_factor_matrix()
    rights_by_dataset = rights_by_dataset or {}
    plan_datasets: list[dict[str, Any]] = []
    validation_jobs: list[dict[str, Any]] = []
    test_jobs: list[dict[str, Any]] = []

    for dataset_id, cells_root in dataset_specs:
        cells: list[dict[str, Any]] = []
        semantic_to_cell: dict[str, dict[str, Any]] = {}
        reference_counts: dict[str, dict[str, int]] | None = None
        reference_class_count: int | None = None
        for semantic_key, factors in factors_by_semantic.items():
            dataset_root = (cells_root / semantic_key).resolve()
            lineage_path = dataset_root / "lineage_manifest.json"
            if not lineage_path.is_file():
                raise FileNotFoundError(
                    f"All 18 datasets must be materialized before plan freeze; missing {lineage_path}"
                )
            class_count, counts = real_counts(lineage_path)
            if reference_counts is None:
                reference_counts = counts
                reference_class_count = class_count
            elif counts != reference_counts or class_count != reference_class_count:
                raise ValueError(f"Real split/class universe changes in {dataset_id}/{semantic_key}.")
            cell_id = f"{dataset_id}__{semantic_key}"
            augmentation_mode = (
                "traditional"
                if factors["control_condition"] == "dynamic_traditional"
                else "none"
            )
            expected_config = {
                **CANONICAL_PROTOCOL,
                "augmentation_mode": augmentation_mode,
                "partial_fold_resume_policy": "restart_fold",
                "check_real_source_hashes": True,
                "strict_generator_fold_isolation": False,
                "lineage_manifest_path": str(lineage_path),
            }
            artifacts_by_head = {
                head: str(
                    checkpoint_root
                    / campaign_id
                    / dataset_id
                    / semantic_key
                    / head
                    / "artifacts_summary.json"
                )
                for head in heads
            }
            cell = {
                "cell_id": cell_id,
                "dataset_root": str(dataset_root),
                "expected_config": expected_config,
                "factors": factors,
                "artifacts_by_head": artifacts_by_head,
            }
            cells.append(cell)
            semantic_to_cell[semantic_key] = cell
            for spec in VARIANT_SPECS:
                head = str(spec["variant_name"])
                output_cell = Path(artifacts_by_head[head]).parent
                common_args = [
                    sys.executable,
                    str(CODE_ROOT / "efficientnetv2b0_kfold_runner.py"),
                    "--dataset-root",
                    str(dataset_root),
                    "--output-dir",
                    str(output_cell),
                    "--lineage-manifest",
                    str(lineage_path),
                    "--variant-name",
                    head,
                    "--dense-units",
                    *[str(value) for value in spec["dense_units"]],
                    "--dropout-rate",
                    str(spec["dropout_rate"]),
                    "--augmentation-mode",
                    augmentation_mode,
                    "--selection-plan",
                    str(plan_path),
                    "--global-head-dataset-id",
                    dataset_id,
                    "--selection-campaign-id",
                    campaign_id,
                    "--selection-cell-id",
                    cell_id,
                ]
                validation_jobs.append(
                    {"dataset_id": dataset_id, "cell_id": cell_id, "head": head, "command": [*common_args, "--defer-test-evaluation"]}
                )
                test_jobs.append(
                    {
                        "dataset_id": dataset_id,
                        "cell_id": cell_id,
                        "head": head,
                        "role": "primary_if_selected_else_post_selection_sensitivity",
                        "command": [
                            *common_args,
                            "--evaluate-test",
                            "--post-selection-sensitivity",
                            "--global-head-selection",
                            str(selection_path),
                        ],
                    }
                )

        if dataset_id in rights_by_dataset:
            rights_path = rights_by_dataset[dataset_id].expanduser().resolve()
            if not rights_path.is_file():
                raise FileNotFoundError(f"Grad-CAM rights manifest not found: {rights_path}")
        else:
            rights_path = output_dir / f"gradcam_rights_{dataset_id}.json"
            write_json_atomic(
                rights_path,
                {"schema_version": 1, "dataset_id": dataset_id, "entries": []},
            )
        rights_declaration = {"path": str(rights_path), "sha256": sha256_file(rights_path)}
        rights_declaration = validate_gradcam_rights_predeclaration(
            plan_path, dataset_id, rights_declaration
        )
        paired_declarations: list[dict[str, str]] = []
        for family_id, contrasts in canonical_paired_contrasts().items():
            paired_path = output_dir / f"paired_{dataset_id}_{family_id}.json"
            write_json_atomic(
                paired_path,
                {
                    "schema_version": 2,
                    "family_id": family_id,
                    "dataset_id": dataset_id,
                    "global_head_selection": str(selection_path),
                    "alpha": 0.05,
                    "comparisons": [
                        {
                            "label": f"{reference}_vs_{comparison}",
                            "reference": endpoint(semantic_to_cell[reference], reference),
                            "comparison": endpoint(semantic_to_cell[comparison], comparison),
                        }
                        for reference, comparison in sorted(contrasts)
                    ],
                },
            )
            paired_declarations.append(
                {"family_id": family_id, "plan_path": str(paired_path), "plan_sha256": sha256_file(paired_path)}
            )
        assert reference_counts is not None and reference_class_count is not None
        plan_datasets.append(
            {
                "dataset_id": dataset_id,
                "campaign_id": campaign_id,
                "class_count": reference_class_count,
                "expected_real_source_counts_by_split_class": reference_counts,
                "head_parameter_counts": {
                    head: head_parameter_count(
                        next(spec["dense_units"] for spec in VARIANT_SPECS if spec["variant_name"] == head),
                        reference_class_count,
                    )
                    for head in heads
                },
                "paired_analysis_families": paired_declarations,
                "gradcam_rights_manifest": rights_declaration,
                "generation_pool_pairing_contract_sha256": "pending",
                "expected_factor_cells": [
                    {"cell_id": cell["cell_id"], "factors": cell["factors"]} for cell in cells
                ],
                "cells": cells,
            }
        )

    plan = {"schema_version": 1, "head_order": heads, "datasets": plan_datasets}
    write_json_atomic(plan_path, plan)
    for dataset in plan_datasets:
        expected_matrix = {
            item["cell_id"]: tuple(sorted(item["factors"].items()))
            for item in dataset["expected_factor_cells"]
        }
        contract = derive_generation_pool_pairing_contract(
            plan_path,
            dataset["dataset_id"],
            dataset["campaign_id"],
            dataset["cells"],
            expected_matrix,
        )
        dataset["generation_pool_pairing_contract_sha256"] = contract[
            "contract_payload_sha256"
        ]
    write_json_atomic(plan_path, plan)
    write_json_atomic(output_dir / "validation_jobs_18x7.json", {"job_count": len(validation_jobs), "jobs": validation_jobs})
    write_json_atomic(output_dir / "test_sensitivity_jobs_18x7.json", {"job_count": len(test_jobs), "jobs": test_jobs})
    campaign_audit = {
        "schema_version": 1,
        "campaign_id": campaign_id,
        "selection_plan": str(plan_path),
        "selection_plan_sha256": sha256_file(plan_path),
        "global_head_selection_output": str(selection_path),
        "dataset_count": len(dataset_specs),
        "cells_per_dataset": 18,
        "heads_per_cell": 7,
        "validation_job_count": len(validation_jobs),
        "post_selection_test_job_count": len(test_jobs),
        "checkpoint_root": str(checkpoint_root),
        "pool_roots": {dataset_id: str(root) for dataset_id, root in dataset_specs},
        "no_c_or_a_drive_dependencies": all(
            not str(root).lower().startswith(("/mnt/c", "/mnt/a")) for _, root in dataset_specs
        ),
        "gradcam_rights_manifests": {
            dataset["dataset_id"]: dataset["gradcam_rights_manifest"]
            for dataset in plan_datasets
        },
        "gradcam_rights_policy": (
            "provide --gradcam-rights before plan freeze; otherwise the frozen empty allow-list "
            "permanently omits Grad-CAM for this campaign"
        ),
    }
    if not campaign_audit["no_c_or_a_drive_dependencies"]:
        raise ValueError("Publication pools may not depend on C: or A: paths.")
    write_json_atomic(output_dir / "campaign_audit.json", campaign_audit)
    return campaign_audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", type=parse_dataset_spec, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint-root", default="/home/guga/publication_v4_checkpoints")
    parser.add_argument("--campaign-id", default="asoc-fast-track-v4")
    parser.add_argument(
        "--gradcam-rights",
        action="append",
        type=parse_dataset_spec,
        default=[],
        help=(
            "Optional DATASET_ID=/path/rights.json frozen before the plan. Without it, an empty "
            "allow-list is frozen and Grad-CAM is permanently omitted for that campaign."
        ),
    )
    args = parser.parse_args()
    dataset_ids = [dataset_id for dataset_id, _ in args.dataset]
    if len(dataset_ids) != len(set(dataset_ids)):
        raise ValueError("Dataset IDs must be unique.")
    rights_by_dataset = dict(args.gradcam_rights)
    if len(rights_by_dataset) != len(args.gradcam_rights) or set(rights_by_dataset) - set(dataset_ids):
        raise ValueError("Grad-CAM rights IDs must be unique and belong to a declared dataset.")
    print(
        json.dumps(
            build_campaign(
                args.dataset,
                Path(args.output_dir),
                Path(args.checkpoint_root),
                args.campaign_id,
                rights_by_dataset,
            ),
            indent=2,
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
