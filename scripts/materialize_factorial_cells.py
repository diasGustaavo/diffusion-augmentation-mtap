#!/usr/bin/env python3
"""Materialize the frozen 18-cell dataset matrix for one publication domain."""

from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from build_controlled_mix_dataset import build_controlled_mix_dataset
from select_global_head import canonical_factor_matrix


def factorial_cell_arguments() -> dict[str, dict[str, Any]]:
    cells: dict[str, dict[str, Any]] = {
        "real_only": {"synthetic_per_source": 0, "traditional_per_source": 0},
    }
    for ratio in (2, 5, 10):
        suffix = f"{ratio}to1"
        cells[f"traditional_{suffix}"] = {
            "synthetic_per_source": 0,
            "traditional_per_source": ratio,
        }
        for adapter in ("lora", "no_lora"):
            common = {
                "synthetic_per_source": ratio,
                "traditional_per_source": 0,
                "adapter_condition": adapter,
                "generation_ratio": "10:1",
            }
            cells[f"generative_{adapter}_{suffix}"] = dict(common)
            cells[f"combined_{adapter}_{suffix}"] = dict(common)
    for ratio in (5, 10):
        cells[f"control_50_50_{ratio}to1"] = {
            "synthetic_per_source": None,
            "traditional_per_source": 0,
            "total_added_per_source": ratio,
            "synthetic_fraction": 0.5,
            "adapter_condition": "lora",
            "generation_ratio": "10:1",
        }
    if set(cells) != set(canonical_factor_matrix()):
        raise AssertionError("Cell materialization arguments do not cover the canonical 18-cell matrix.")
    return cells


def materialize_matrix(
    original_root: Path,
    augmented_root: Path,
    output_root: Path,
    seed: int,
) -> dict[str, Any]:
    original_root = original_root.expanduser().resolve()
    augmented_root = augmented_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    audit_path = augmented_root / "traditional_pool_audit.json"
    if not audit_path.is_file():
        raise FileNotFoundError(f"The augmented pool lacks traditional campaign evidence: {audit_path}")
    traditional_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    recipe_sha256 = str(traditional_audit.get("recipe_sha256", ""))
    implementation_sha256 = str(traditional_audit.get("implementation_sha256", ""))
    if len(recipe_sha256) != 64 or len(implementation_sha256) != 64:
        raise ValueError("Traditional pool audit lacks frozen recipe/implementation SHA-256 values.")

    output_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for semantic_key, cell_overrides in factorial_cell_arguments().items():
        traditional_requested = (
            int(cell_overrides.get("traditional_per_source", 0)) > 0
            or cell_overrides.get("total_added_per_source") is not None
        )
        values: dict[str, Any] = {
            "workspace_root": str(CODE_ROOT),
            "original_root": str(original_root),
            "augmented_root": str(augmented_root),
            "output_root": str(output_root / semantic_key),
            "synthetic_per_source": None,
            "synthetic_per_class": None,
            "traditional_per_source": 0,
            "traditional_recipe_sha256": recipe_sha256 if traditional_requested else "",
            "traditional_implementation_sha256": (
                implementation_sha256 if traditional_requested else ""
            ),
            "total_added_per_source": None,
            "synthetic_fraction": 0.5,
            "materialization_mode": "hardlink",
            "adapter_condition": "",
            "generation_id_prefix": "",
            "generation_ratio": "",
            "cell_id": semantic_key,
            "seed": seed,
            "augmented_lineage_manifest": str(augmented_root / "lineage_manifest.json"),
        }
        values.update(cell_overrides)
        print(f"[cell] {semantic_key}", flush=True)
        result = build_controlled_mix_dataset(Namespace(**values))
        results[semantic_key] = {
            "build_fingerprint": result["build_fingerprint"],
            "lineage_manifest_sha256": result["output_lineage_manifest_sha256"],
            "allocation_audit": result["allocation_audit"],
            "dataset_condition": result["dataset_condition"],
        }
    return {
        "schema_version": 1,
        "original_root": str(original_root),
        "augmented_root": str(augmented_root),
        "output_root": str(output_root),
        "seed": seed,
        "cell_count": len(results),
        "cells": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", required=True)
    parser.add_argument("--augmented-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(
        json.dumps(
            materialize_matrix(
                Path(args.original_root),
                Path(args.augmented_root),
                Path(args.output_root),
                args.seed,
            ),
            indent=2,
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
