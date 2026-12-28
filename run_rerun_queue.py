from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from experiment_protocol import CLASSIFIER_PROTOCOL_REVISION, classifier_code_fingerprint
from lineage_cv import sha256_file


DEFAULT_SUITE_RAW = [
    ("original", "datasets/original", "original_efficientnetv2b0", "none", "generalist"),
    ("augmented", "datasets/augmented", "augmented_efficientnetv2b0", "none", "generalist"),
    (
        "traditional_augmented",
        "datasets/original",
        "original_efficientnetv2b0_traditional",
        "traditional",
        "generalist",
    ),
    (
        "generative_plus_traditional",
        "datasets/augmented",
        "augmented_efficientnetv2b0_generative_plus_traditional",
        "traditional",
        "generalist",
    ),
]


HISTORICAL_SGD_PROTOCOL = {
    "batch_size": 32,
    "epochs": 300,
    "learning_rate": 1e-5,
    "early_stopping_patience": 30,
    "optimizer_name": "sgd",
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "reduce_lr_patience": 10,
    "reduce_lr_min_lr": 1e-7,
}


QUEUE_ITEMS = [
    {
        "name": "rerun1_imagenet_frozen",
        "use_imagenet_weights": True,
        "unfreeze_base": False,
        "experiment_specs_path": "",
        "output_suffix": "rerun1_imagenet_frozen",
        "summary_name": "all_experiments_summary_rerun1_imagenet_frozen.json",
        **HISTORICAL_SGD_PROTOCOL,
        "publication_eligible": False,
    },
    {
        "name": "rerun2_imagenet_unfrozen",
        "use_imagenet_weights": True,
        "unfreeze_base": True,
        "experiment_specs_path": "",
        "output_suffix": "rerun2_imagenet_unfrozen",
        "summary_name": "all_experiments_summary_rerun2_imagenet_unfrozen.json",
        **HISTORICAL_SGD_PROTOCOL,
        "publication_eligible": False,
    },
    {
        "name": "rerun3_controlled_mix_imagenet_unfrozen",
        "use_imagenet_weights": True,
        "unfreeze_base": True,
        "experiment_specs_path": "experiment_suites/controlled_mix.json",
        "output_suffix": "rerun3_controlled_mix_imagenet_unfrozen",
        "summary_name": "all_experiments_summary_rerun3_controlled_mix_imagenet_unfrozen.json",
        **HISTORICAL_SGD_PROTOCOL,
        "publication_eligible": False,
    },
    {
        "name": "rerun4_from_scratch_unfrozen",
        "use_imagenet_weights": False,
        "unfreeze_base": True,
        "experiment_specs_path": "",
        "output_suffix": "rerun4_from_scratch_unfrozen",
        "summary_name": "all_experiments_summary_rerun4_from_scratch_unfrozen.json",
        **HISTORICAL_SGD_PROTOCOL,
        "publication_eligible": False,
    },
    {
        "name": "rerun5_from_scratch_unfrozen_adamw",
        "use_imagenet_weights": False,
        "unfreeze_base": True,
        "experiment_specs_path": "",
        "output_suffix": "rerun5_from_scratch_unfrozen_adamw",
        "summary_name": "all_experiments_summary_rerun5_from_scratch_unfrozen_adamw.json",
        "batch_size": 32,
        "epochs": 300,
        "learning_rate": 3e-4,
        "early_stopping_patience": 50,
        "optimizer_name": "adamw",
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "reduce_lr_patience": 15,
        "reduce_lr_min_lr": 1e-6,
        "stall_timeout_seconds": 3600,
    },
    {
        "name": "rerun6_mix_5to1_from_scratch_unfrozen_adamw",
        "use_imagenet_weights": False,
        "unfreeze_base": True,
        "experiment_specs_path": "experiment_suites/mix_5to1.json",
        "output_suffix": "rerun6_mix_5to1_from_scratch_unfrozen_adamw",
        "summary_name": "all_experiments_summary_rerun6_mix_5to1_from_scratch_unfrozen_adamw.json",
        "batch_size": 32,
        "epochs": 300,
        "learning_rate": 3e-4,
        "early_stopping_patience": 50,
        "optimizer_name": "adamw",
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "reduce_lr_patience": 15,
        "reduce_lr_min_lr": 1e-6,
        "stall_timeout_seconds": 3600,
    },
    {
        "name": "rerun7_mix_2to1_from_scratch_unfrozen_adamw",
        "use_imagenet_weights": False,
        "unfreeze_base": True,
        "experiment_specs_path": "experiment_suites/mix_2to1.json",
        "output_suffix": "rerun7_mix_2to1_from_scratch_unfrozen_adamw",
        "summary_name": "all_experiments_summary_rerun7_mix_2to1_from_scratch_unfrozen_adamw.json",
        "batch_size": 32,
        "epochs": 300,
        "learning_rate": 3e-4,
        "early_stopping_patience": 50,
        "optimizer_name": "adamw",
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "reduce_lr_patience": 15,
        "reduce_lr_min_lr": 1e-6,
        "stall_timeout_seconds": 3600,
    },
    {
        "name": "rerun8_architecture_without_generative_from_scratch_unfrozen_adamw",
        "use_imagenet_weights": False,
        "unfreeze_base": True,
        "experiment_specs_path": "experiment_suites/architecture_without_generative.json",
        "output_suffix": "rerun8_architecture_without_generative_from_scratch_unfrozen_adamw",
        "summary_name": "all_experiments_summary_rerun8_architecture_without_generative_from_scratch_unfrozen_adamw.json",
        "batch_size": 32,
        "epochs": 300,
        "learning_rate": 3e-4,
        "early_stopping_patience": 50,
        "optimizer_name": "adamw",
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "reduce_lr_patience": 15,
        "reduce_lr_min_lr": 1e-6,
        "stall_timeout_seconds": 3600,
    },
    {
        "name": "rerun9_architecture_with_generative_from_scratch_unfrozen_adamw",
        "use_imagenet_weights": False,
        "unfreeze_base": True,
        "experiment_specs_path": "experiment_suites/architecture_with_generative.json",
        "output_suffix": "rerun9_architecture_with_generative_from_scratch_unfrozen_adamw",
        "summary_name": "all_experiments_summary_rerun9_architecture_with_generative_from_scratch_unfrozen_adamw.json",
        "batch_size": 32,
        "epochs": 300,
        "learning_rate": 3e-4,
        "early_stopping_patience": 50,
        "optimizer_name": "adamw",
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "reduce_lr_patience": 15,
        "reduce_lr_min_lr": 1e-6,
        "stall_timeout_seconds": 3600,
    },
    {
        "name": "rerun10_architecture_mix_5to1_from_scratch_unfrozen_adamw",
        "use_imagenet_weights": False,
        "unfreeze_base": True,
        "experiment_specs_path": "experiment_suites/architecture_with_generative_mix_5to1.json",
        "output_suffix": "rerun10_architecture_mix_5to1_from_scratch_unfrozen_adamw",
        "summary_name": "all_experiments_summary_rerun10_architecture_mix_5to1_from_scratch_unfrozen_adamw.json",
        "batch_size": 32,
        "epochs": 300,
        "learning_rate": 3e-4,
        "early_stopping_patience": 50,
        "optimizer_name": "adamw",
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "reduce_lr_patience": 15,
        "reduce_lr_min_lr": 1e-6,
        "stall_timeout_seconds": 3600,
    },
    {
        "name": "rerun11_architecture_mix_2to1_from_scratch_unfrozen_adamw",
        "use_imagenet_weights": False,
        "unfreeze_base": True,
        "experiment_specs_path": "experiment_suites/architecture_with_generative_mix_2to1.json",
        "output_suffix": "rerun11_architecture_mix_2to1_from_scratch_unfrozen_adamw",
        "summary_name": "all_experiments_summary_rerun11_architecture_mix_2to1_from_scratch_unfrozen_adamw.json",
        "batch_size": 32,
        "epochs": 300,
        "learning_rate": 3e-4,
        "early_stopping_patience": 50,
        "optimizer_name": "adamw",
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "reduce_lr_patience": 15,
        "reduce_lr_min_lr": 1e-6,
        "stall_timeout_seconds": 3600,
    },
]


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a queue of supervised, isolated reruns.")
    parser.add_argument("--workspace-root", default=".")
    parser.add_argument("--python-bin", default="")
    parser.add_argument("--cpu-only", action="store_true")
    test_group = parser.add_mutually_exclusive_group()
    test_group.add_argument("--defer-test-evaluation", dest="defer_test_evaluation", action="store_true")
    test_group.add_argument("--evaluate-test", dest="defer_test_evaluation", action="store_false")
    parser.set_defaults(defer_test_evaluation=True)
    parser.add_argument("--global-head-selection", default="")
    parser.add_argument("--selection-plan", default="")
    parser.add_argument("--selection-campaign-id", default="")
    parser.add_argument("--allow-legacy-ungrouped-cv", action="store_true")
    parser.add_argument("--skip-real-source-hash-check", action="store_true")
    parser.add_argument("--strict-generator-fold-isolation", action="store_true")
    parser.add_argument("--include-historical-sensitivity", action="store_true")
    return parser.parse_args()


def write_status(status_path: Path, payload: dict[str, object]) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def get_summary_path(workspace_root: Path, item: dict[str, object]) -> Path:
    return workspace_root / "outputs" / str(item["summary_name"])


def expected_suite_identity(workspace_root: Path, item: dict[str, object]) -> dict[str, object]:
    raw_specs_path = str(item.get("experiment_specs_path", ""))
    if raw_specs_path:
        path = Path(raw_specs_path)
        if not path.is_absolute():
            code_candidate = Path(__file__).resolve().parent / path
            path = code_candidate if code_candidate.is_file() else workspace_root / path
        raw_specs = json.loads(path.resolve().read_text(encoding="utf-8"))
    else:
        raw_specs = [
            {
                "name": name,
                "dataset_root": dataset,
                "output_dir_name": output,
                "augmentation_mode": mode,
                "selection_dataset_id": dataset_id,
            }
            for name, dataset, output, mode, dataset_id in DEFAULT_SUITE_RAW
        ]
    suffix = str(item.get("output_suffix", "")).strip("_")
    cells: list[dict[str, object]] = []
    for spec in raw_specs:
        dataset_root = (workspace_root / str(spec["dataset_root"])).resolve()
        if spec.get("output_dir_name") is not None:
            output_name = str(spec["output_dir_name"])
            if suffix:
                output_name = f"{output_name}_{suffix}"
            output_dir = (workspace_root / "outputs" / output_name).resolve()
        else:
            output_dir = (workspace_root / str(spec["output_dir"])).resolve()
        lineage_path = (
            (workspace_root / str(spec["lineage_manifest"])).resolve()
            if spec.get("lineage_manifest")
            else dataset_root / "lineage_manifest.json"
        )
        cells.append(
            {
                "name": str(spec["name"]),
                "dataset_root": str(dataset_root),
                "output_dir": str(output_dir),
                "augmentation_mode": str(spec["augmentation_mode"]),
                "selection_dataset_id": str(spec.get("selection_dataset_id", "")),
                "selection_cell_id": str(spec.get("selection_cell_id", spec["name"])),
                "lineage_manifest_path": str(lineage_path),
                "lineage_manifest_sha256": sha256_file(lineage_path) if lineage_path.is_file() else None,
            }
        )
    canonical = json.dumps(cells, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return {"cells": cells, "sha256": hashlib.sha256(canonical.encode()).hexdigest()}


def is_item_completed(
    workspace_root: Path,
    item: dict[str, object],
    evaluate_test: bool,
    global_head_selection_path: Path | None = None,
) -> bool:
    summary_path = get_summary_path(workspace_root, item)
    if not summary_path.is_file():
        return False
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != 3
        or payload.get("status") != "completed"
        or payload.get("protocol_revision") != CLASSIFIER_PROTOCOL_REVISION
        or payload.get("evaluate_test") is not evaluate_test
        or payload.get("classifier_code_fingerprint") != classifier_code_fingerprint()
        or payload.get("experiment_suite_identity") != expected_suite_identity(workspace_root, item)
    ):
        return False
    if evaluate_test:
        if (
            global_head_selection_path is None
            or not global_head_selection_path.is_file()
            or payload.get("global_head_selection_sha256") != sha256_file(global_head_selection_path)
        ):
            return False
    expected_config = {
        "use_imagenet_weights": bool(item["use_imagenet_weights"]),
        "freeze_base": not bool(item["unfreeze_base"]),
        "batch_size": item["batch_size"],
        "epochs": item["epochs"],
        "learning_rate": item["learning_rate"],
        "early_stopping_patience": item["early_stopping_patience"],
        "optimizer_name": item["optimizer_name"],
        "momentum": item["momentum"],
        "weight_decay": item["weight_decay"],
        "reduce_lr_patience": item["reduce_lr_patience"],
        "reduce_lr_min_lr": item["reduce_lr_min_lr"],
    }
    if payload.get("requested_classifier_config") != expected_config:
        return False
    experiments = payload.get("experiments")
    if not isinstance(experiments, list) or len(experiments) != payload.get("experiment_count"):
        return False
    for experiment in experiments:
        variant_results = experiment.get("variant_results") if isinstance(experiment, dict) else None
        if not isinstance(variant_results, list) or not variant_results:
            return False
        expected_result_count = 1 if evaluate_test else 7
        if len(variant_results) != expected_result_count:
            return False
        if not evaluate_test and {result.get("variant_name") for result in variant_results if isinstance(result, dict)} != {
            "Variant_A", "Variant_B", "Variant_C", "Variant_D", "Variant_E", "Variant_G", "Variant_H"
        }:
            return False
        for result in variant_results:
            if (
                not isinstance(result, dict)
                or result.get("interrupted") is not False
                or not result.get("run_fingerprint")
                or not result.get("dataset_content_fingerprint")
                or result.get("classifier_code_fingerprint") != classifier_code_fingerprint()
                or result.get("backbone_call_mode") != "propagated_train_eval_context"
                or result.get("evaluate_test") is not evaluate_test
                or result.get("validation_accuracy") is None
                or result.get("validation_macro_f1") is None
                or (evaluate_test and result.get("test_accuracy") is None)
            ):
                return False
    return True


def build_supervisor_command(
    workspace_root: Path,
    python_bin: str,
    item: dict[str, object],
    cpu_only: bool,
    defer_test_evaluation: bool = False,
    allow_legacy_ungrouped_cv: bool = False,
    check_real_source_hashes: bool = True,
    strict_generator_fold_isolation: bool = False,
    global_head_selection_path: str = "",
    selection_plan_path: str = "",
    selection_campaign_id: str = "",
) -> list[str]:
    logs_root = workspace_root / "rerun_logs"
    logs_root.mkdir(parents=True, exist_ok=True)

    command = [
        python_bin,
        str(Path(__file__).resolve().parent / "run_all_experiments_supervisor.py"),
        "--workspace-root",
        str(workspace_root),
        "--python-bin",
        python_bin,
        "--child-log-path",
        str(logs_root / f"{item['name']}_child_windows.log"),
        "--supervisor-log-path",
        str(logs_root / f"{item['name']}_supervisor_windows.log"),
        "--status-path",
        str(logs_root / f"{item['name']}_status.json"),
        "--output-suffix",
        str(item["output_suffix"]),
        "--summary-name",
        str(item["summary_name"]),
    ]
    if item.get("experiment_specs_path"):
        command.extend(["--experiment-specs-path", str(item["experiment_specs_path"])])
    if item.get("use_imagenet_weights"):
        command.append("--use-imagenet-weights")
    if item.get("unfreeze_base"):
        command.append("--unfreeze-base")
    if item.get("stall_timeout_seconds") is not None:
        command.extend(["--stall-timeout-seconds", str(item["stall_timeout_seconds"])])
    command.extend(
        [
            "--batch-size",
            str(item["batch_size"]),
            "--epochs",
            str(item["epochs"]),
            "--learning-rate",
            str(item["learning_rate"]),
            "--early-stopping-patience",
            str(item["early_stopping_patience"]),
            "--optimizer-name",
            str(item["optimizer_name"]),
            "--momentum",
            str(item["momentum"]),
            "--weight-decay",
            str(item["weight_decay"]),
            "--reduce-lr-patience",
            str(item["reduce_lr_patience"]),
            "--reduce-lr-min-lr",
            str(item["reduce_lr_min_lr"]),
        ]
    )
    if cpu_only:
        command.append("--cpu-only")
    if defer_test_evaluation:
        command.append("--defer-test-evaluation")
        if not allow_legacy_ungrouped_cv:
            if not selection_plan_path or not selection_campaign_id:
                raise ValueError(
                    "Validation requires a frozen selection plan and campaign id."
                )
            command.extend(["--selection-plan", selection_plan_path])
            command.extend(["--selection-campaign-id", selection_campaign_id])
    else:
        command.append("--evaluate-test")
        if not global_head_selection_path:
            raise ValueError("--evaluate-test requires --global-head-selection.")
        command.extend(["--global-head-selection", global_head_selection_path])
    if allow_legacy_ungrouped_cv:
        command.append("--allow-legacy-ungrouped-cv")
    if not check_real_source_hashes:
        command.append("--skip-real-source-hash-check")
    if strict_generator_fold_isolation:
        command.append("--strict-generator-fold-isolation")
    return command


def main() -> None:
    args = parse_args()
    workspace_root = Path(args.workspace_root).expanduser().resolve()
    python_bin = args.python_bin or sys.executable
    queue_status_path = workspace_root / "rerun_logs" / "rerun_queue_status.json"
    evaluate_test = not args.defer_test_evaluation
    selection_path = (
        Path(args.global_head_selection).expanduser().resolve()
        if args.global_head_selection
        else None
    )
    if evaluate_test and selection_path is None:
        raise ValueError("--evaluate-test requires --global-head-selection.")
    eligible_items = [
        item
        for item in QUEUE_ITEMS
        if args.include_historical_sensitivity or item.get("publication_eligible") is True
    ]
    if not eligible_items:
        write_status(
            queue_status_path,
            {
                "status": "blocked_no_publication_campaign_declared",
                "updated_at": now_iso(),
                "total_items": 0,
                "completed_items": [],
            },
        )
        raise SystemExit(
            "No publication-eligible queue items are declared. Materialize the corrected datasets/"
            "manifests and add their exact frozen suites before launching the queue."
        )
    completed_items = [
        item["name"]
        for item in eligible_items
        if is_item_completed(
            workspace_root,
            item,
            evaluate_test=evaluate_test,
            global_head_selection_path=selection_path,
        )
    ]
    pending_items = [
        (index, item)
        for index, item in enumerate(eligible_items, start=1)
        if item["name"] not in completed_items
    ]

    if not pending_items:
        write_status(
            queue_status_path,
            {
                "status": "completed",
                "updated_at": now_iso(),
                "total_items": len(eligible_items),
                "completed_items": completed_items,
            },
        )
        return

    for index, item in pending_items:
        write_status(
            queue_status_path,
            {
                "status": "running",
                "updated_at": now_iso(),
                "current_item": item["name"],
                "current_index": index,
                "total_items": len(eligible_items),
                "completed_items": completed_items,
                "remaining_items": [pending_item["name"] for pending_index, pending_item in pending_items if pending_index >= index],
            },
        )
        command = build_supervisor_command(
            workspace_root,
            python_bin,
            item,
            args.cpu_only,
            defer_test_evaluation=args.defer_test_evaluation,
            allow_legacy_ungrouped_cv=args.allow_legacy_ungrouped_cv,
            check_real_source_hashes=not args.skip_real_source_hash_check,
            strict_generator_fold_isolation=args.strict_generator_fold_isolation,
            global_head_selection_path=str(selection_path) if selection_path else "",
            selection_plan_path=args.selection_plan,
            selection_campaign_id=args.selection_campaign_id,
        )
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        return_code = subprocess.run(command, cwd=str(workspace_root), env=env, check=False).returncode
        if return_code != 0:
            write_status(
                queue_status_path,
                {
                    "status": "failed",
                    "updated_at": now_iso(),
                    "current_item": item["name"],
                    "current_index": index,
                    "total_items": len(eligible_items),
                    "return_code": return_code,
                    "completed_items": completed_items,
                },
            )
            raise SystemExit(return_code)

        completed_items.append(item["name"])

    write_status(
        queue_status_path,
        {
            "status": "completed",
            "updated_at": now_iso(),
            "total_items": len(eligible_items),
            "completed_items": completed_items,
        },
    )


if __name__ == "__main__":
    main()
