from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from experiment_protocol import (
    CANONICAL_BATCH_SIZE,
    CANONICAL_EARLY_STOPPING_PATIENCE,
    CANONICAL_EPOCHS,
    CANONICAL_FREEZE_BASE,
    CANONICAL_LEARNING_RATE,
    CANONICAL_MOMENTUM,
    CANONICAL_OPTIMIZER_NAME,
    CANONICAL_REDUCE_LR_MIN_LR,
    CANONICAL_REDUCE_LR_PATIENCE,
    CANONICAL_USE_IMAGENET_WEIGHTS,
    CANONICAL_WEIGHT_DECAY,
    CLASSIFIER_PROTOCOL_REVISION,
    classifier_code_fingerprint,
)
from lineage_cv import sha256_file
from run_all_efficientnetv2b0_variants import run_all_variants
from select_global_head import load_selection_certificate


DEFAULT_EXPERIMENT_SPECS = [
    {
        "name": "original",
        "dataset_root": "datasets/original",
        "output_dir_name": "original_efficientnetv2b0",
        "augmentation_mode": "none",
        "selection_dataset_id": "generalist",
    },
    {
        "name": "augmented",
        "dataset_root": "datasets/augmented",
        "output_dir_name": "augmented_efficientnetv2b0",
        "augmentation_mode": "none",
        "selection_dataset_id": "generalist",
    },
    {
        "name": "traditional_augmented",
        "dataset_root": "datasets/original",
        "output_dir_name": "original_efficientnetv2b0_traditional",
        "augmentation_mode": "traditional",
        "selection_dataset_id": "generalist",
    },
    {
        "name": "generative_plus_traditional",
        "dataset_root": "datasets/augmented",
        "output_dir_name": "augmented_efficientnetv2b0_generative_plus_traditional",
        "augmentation_mode": "traditional",
        "selection_dataset_id": "generalist",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 4 EfficientNetV2B0 experiments in sequence, with automatic resume.")
    parser.add_argument("--workspace-root", default="/home/guga/masters")
    parser.add_argument("--experiment-specs-path", default="")
    parser.add_argument("--output-suffix", default="")
    parser.add_argument("--summary-name", default="")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--use-imagenet-weights", dest="use_imagenet_weights", action="store_true")
    weights.add_argument("--no-imagenet-weights", dest="use_imagenet_weights", action="store_false")
    parser.set_defaults(use_imagenet_weights=CANONICAL_USE_IMAGENET_WEIGHTS)
    backbone = parser.add_mutually_exclusive_group()
    backbone.add_argument("--freeze-base", dest="unfreeze_base", action="store_false")
    backbone.add_argument("--unfreeze-base", dest="unfreeze_base", action="store_true")
    parser.set_defaults(unfreeze_base=not CANONICAL_FREEZE_BASE)
    parser.add_argument("--batch-size", type=int, default=CANONICAL_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=CANONICAL_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=CANONICAL_LEARNING_RATE)
    parser.add_argument("--early-stopping-patience", type=int, default=CANONICAL_EARLY_STOPPING_PATIENCE)
    parser.add_argument("--optimizer-name", default=CANONICAL_OPTIMIZER_NAME)
    parser.add_argument("--momentum", type=float, default=CANONICAL_MOMENTUM)
    parser.add_argument("--weight-decay", type=float, default=CANONICAL_WEIGHT_DECAY)
    parser.add_argument("--reduce-lr-patience", type=int, default=CANONICAL_REDUCE_LR_PATIENCE)
    parser.add_argument("--reduce-lr-min-lr", type=float, default=CANONICAL_REDUCE_LR_MIN_LR)
    parser.add_argument("--no-resume-training", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    test_group = parser.add_mutually_exclusive_group()
    test_group.add_argument("--defer-test-evaluation", dest="defer_test_evaluation", action="store_true")
    test_group.add_argument("--evaluate-test", dest="defer_test_evaluation", action="store_false")
    parser.set_defaults(defer_test_evaluation=True)
    parser.add_argument(
        "--post-selection-sensitivity",
        action="store_true",
        help="Evaluate all seven frozen heads on test only as a post-selection sensitivity analysis.",
    )
    parser.add_argument("--global-head-selection", default="")
    parser.add_argument("--selection-plan", default="")
    parser.add_argument("--selection-campaign-id", default="")
    parser.add_argument("--allow-legacy-ungrouped-cv", action="store_true")
    parser.add_argument("--skip-real-source-hash-check", action="store_true")
    parser.add_argument("--strict-generator-fold-isolation", action="store_true")
    return parser.parse_args()


def resolve_workspace_path(workspace_root: Path, raw_path: str | Path) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = workspace_root / path
    return path.resolve()


def load_experiment_specs(workspace_root: Path, experiment_specs_path: str) -> list[dict[str, object]]:
    if not experiment_specs_path:
        return [dict(spec) for spec in DEFAULT_EXPERIMENT_SPECS]

    raw_specs_path = Path(experiment_specs_path).expanduser()
    if raw_specs_path.is_absolute():
        specs_path = raw_specs_path.resolve()
    else:
        code_relative = (Path(__file__).resolve().parent / raw_specs_path).resolve()
        workspace_relative = (workspace_root / raw_specs_path).resolve()
        if code_relative.is_file():
            specs_path = code_relative
        elif workspace_relative.is_file():
            specs_path = workspace_relative
        else:
            raise FileNotFoundError(
                f"Experiment specification not found in code or workspace roots: {experiment_specs_path}"
            )
    payload = json.loads(specs_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("The experiment file must contain a list of specifications.")

    specs: list[dict[str, object]] = []
    for index, item in enumerate(payload, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid specification at position {index}: expected JSON object.")
        specs.append(dict(item))
    return specs


def build_experiment_specs(
    workspace_root: Path,
    experiment_specs_path: str,
    output_suffix: str,
) -> list[dict[str, object]]:
    raw_specs = load_experiment_specs(workspace_root, experiment_specs_path)
    normalized_suffix = output_suffix.strip()
    if normalized_suffix:
        normalized_suffix = normalized_suffix.strip("_")

    resolved_specs: list[dict[str, object]] = []
    for spec in raw_specs:
        if "name" not in spec or "dataset_root" not in spec or "augmentation_mode" not in spec:
            raise ValueError(f"Incomplete specification: {spec}")

        output_dir_name = spec.get("output_dir_name")
        output_dir = spec.get("output_dir")
        if output_dir_name is None and output_dir is None:
            raise ValueError(f"Specification must provide output_dir_name or output_dir: {spec}")
        if output_dir_name is not None and output_dir is not None:
            raise ValueError(f"Specification must provide exactly one of output_dir_name and output_dir: {spec}")

        if output_dir_name is not None:
            output_dir_name = str(output_dir_name)
            if normalized_suffix:
                output_dir_name = f"{output_dir_name}_{normalized_suffix}"
            resolved_output_dir = (workspace_root / "outputs" / output_dir_name).resolve()
        else:
            resolved_output_dir = resolve_workspace_path(workspace_root, str(output_dir))

        resolved_specs.append(
            {
                "name": str(spec["name"]),
                "dataset_root": resolve_workspace_path(workspace_root, str(spec["dataset_root"])),
                "output_dir": resolved_output_dir,
                "augmentation_mode": str(spec["augmentation_mode"]),
                "selection_dataset_id": str(spec.get("selection_dataset_id", "")).strip(),
                "selection_cell_id": str(spec.get("selection_cell_id", spec["name"])).strip(),
                "lineage_manifest_path": (
                    str(resolve_workspace_path(workspace_root, str(spec["lineage_manifest"])))
                    if spec.get("lineage_manifest")
                    else None
                ),
            }
        )

    return resolved_specs


def experiment_suite_identity(experiment_specs: list[dict[str, object]]) -> dict[str, object]:
    cells: list[dict[str, object]] = []
    for spec in experiment_specs:
        dataset_root = Path(str(spec["dataset_root"])).resolve()
        lineage_raw = spec.get("lineage_manifest_path")
        lineage_path = (
            Path(str(lineage_raw)).resolve() if lineage_raw else dataset_root / "lineage_manifest.json"
        )
        cells.append(
            {
                "name": spec["name"],
                "dataset_root": str(dataset_root),
                "output_dir": str(Path(str(spec["output_dir"])).resolve()),
                "augmentation_mode": spec["augmentation_mode"],
                "selection_dataset_id": spec.get("selection_dataset_id"),
                "selection_cell_id": spec.get("selection_cell_id"),
                "lineage_manifest_path": str(lineage_path),
                "lineage_manifest_sha256": sha256_file(lineage_path) if lineage_path.is_file() else None,
            }
        )
    canonical = json.dumps(cells, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return {
        "cells": cells,
        "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def main() -> None:
    args = parse_args()
    workspace_root = Path(args.workspace_root).expanduser().resolve()
    experiment_specs = build_experiment_specs(
        workspace_root=workspace_root,
        experiment_specs_path=args.experiment_specs_path,
        output_suffix=args.output_suffix,
    )
    evaluate_test = not args.defer_test_evaluation
    if args.post_selection_sensitivity and not evaluate_test:
        raise ValueError("--post-selection-sensitivity requires --evaluate-test.")
    suite_identity = experiment_suite_identity(experiment_specs)
    for cell in suite_identity["cells"]:
        if not Path(str(cell["dataset_root"])).is_dir():
            raise FileNotFoundError(f"Experiment dataset root does not exist: {cell['dataset_root']}")
        if not args.allow_legacy_ungrouped_cv and cell["lineage_manifest_sha256"] is None:
            raise FileNotFoundError(
                f"Experiment lacks required lineage manifest: {cell['lineage_manifest_path']}"
            )
    selection_path = (
        Path(args.global_head_selection).expanduser().resolve()
        if args.global_head_selection
        else None
    )
    selection_certificate = None
    if evaluate_test:
        if selection_path is None:
            raise ValueError("--evaluate-test requires --global-head-selection.")
        selection_certificate = load_selection_certificate(selection_path)
    selection_plan_path = (
        Path(args.selection_plan).expanduser().resolve() if args.selection_plan else None
    )
    if not evaluate_test and not args.allow_legacy_ungrouped_cv:
        if selection_plan_path is None or not args.selection_campaign_id:
            raise ValueError(
                "Validation campaign requires --selection-plan and --selection-campaign-id."
            )

    all_experiments: list[dict[str, object]] = []
    for spec in experiment_specs:
        print(f"\n==============================")
        print(f"Running experiment: {spec['name']}")
        print(f"Dataset: {spec['dataset_root']}")
        print(f"Saida: {spec['output_dir']}")
        print(f"Aumento: {spec['augmentation_mode']}")
        print(f"Resume: {not args.no_resume_training}")
        print(f"==============================")

        selection_dataset_id = str(spec["selection_dataset_id"])
        selected_variant_names = None
        if evaluate_test:
            matches = [
                item
                for item in selection_certificate["datasets"]
                if item.get("dataset_id") == selection_dataset_id
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Selection certificate lacks unique dataset_id={selection_dataset_id!r}."
                )
            selected_variant_names = (
                None
                if args.post_selection_sensitivity
                else [str(matches[0]["selected_head"])]
            )
        variant_results = run_all_variants(
            dataset_root=spec["dataset_root"],
            output_dir=spec["output_dir"],
            augmentation_mode=spec["augmentation_mode"],
            use_imagenet_weights=args.use_imagenet_weights,
            unfreeze_base=args.unfreeze_base,
            resume_training=not args.no_resume_training,
            smoke_test=args.smoke_test,
            variant_names=selected_variant_names,
            isolate_processes=True,
            python_bin=sys.executable,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            early_stopping_patience=args.early_stopping_patience,
            optimizer_name=args.optimizer_name,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            reduce_lr_patience=args.reduce_lr_patience,
            reduce_lr_min_lr=args.reduce_lr_min_lr,
            evaluate_test=evaluate_test,
            post_selection_sensitivity=args.post_selection_sensitivity,
            global_head_selection_path=str(selection_path) if selection_path else None,
            global_head_dataset_id=selection_dataset_id,
            selection_plan_path=str(selection_plan_path) if selection_plan_path else None,
            selection_campaign_id=args.selection_campaign_id or None,
            selection_cell_id=str(spec["selection_cell_id"]),
            lineage_manifest_path=spec["lineage_manifest_path"],
            allow_legacy_ungrouped_cv=args.allow_legacy_ungrouped_cv,
            check_real_source_hashes=not args.skip_real_source_hash_check,
            strict_generator_fold_isolation=args.strict_generator_fold_isolation,
        )
        all_experiments.append(
            {
                "experiment_name": spec["name"],
                "dataset_root": str(spec["dataset_root"]),
                "output_dir": str(spec["output_dir"]),
                "augmentation_mode": spec["augmentation_mode"],
                "selection_dataset_id": selection_dataset_id,
                "selection_cell_id": spec["selection_cell_id"],
                "variant_results": variant_results,
            }
        )

    if args.summary_name:
        summary_name = args.summary_name
    elif args.output_suffix:
        summary_name = f"all_experiments_summary_{args.output_suffix.strip('_')}.json"
    else:
        summary_name = "all_experiments_summary.json"

    summary_path = workspace_root / "outputs" / summary_name
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "schema_version": 3,
        "status": "completed",
        "protocol_revision": CLASSIFIER_PROTOCOL_REVISION,
        "evaluate_test": evaluate_test,
        "post_selection_sensitivity": args.post_selection_sensitivity,
        "classifier_code_fingerprint": classifier_code_fingerprint(),
        "experiment_suite_identity": suite_identity,
        "global_head_selection_path": str(selection_path) if selection_path else None,
        "global_head_selection_sha256": sha256_file(selection_path) if selection_path else None,
        "selection_plan_path": str(selection_plan_path) if selection_plan_path else None,
        "selection_plan_sha256": sha256_file(selection_plan_path) if selection_plan_path else None,
        "selection_campaign_id": args.selection_campaign_id or None,
        "requested_classifier_config": {
            "use_imagenet_weights": args.use_imagenet_weights,
            "freeze_base": not args.unfreeze_base,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "early_stopping_patience": args.early_stopping_patience,
            "optimizer_name": args.optimizer_name,
            "momentum": args.momentum,
            "weight_decay": args.weight_decay,
            "reduce_lr_patience": args.reduce_lr_patience,
            "reduce_lr_min_lr": args.reduce_lr_min_lr,
        },
        "experiment_count": len(all_experiments),
        "experiments": all_experiments,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=True), encoding="utf-8")

    print("\nOverall summary:")
    print(json.dumps(summary_payload, indent=2, ensure_ascii=True))
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
