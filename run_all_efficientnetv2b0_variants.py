from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from efficientnetv2b0_kfold_runner import (
    PipelineConfig,
    apply_smoke_test_defaults,
    build_run_fingerprint,
    classifier_code_fingerprint,
    run_pipeline,
)
from experiment_protocol import (
    CANONICAL_BATCH_SIZE,
    CANONICAL_EARLY_STOPPING_PATIENCE,
    CANONICAL_EPOCHS,
    CANONICAL_FREEZE_BASE,
    CANONICAL_IMAGE_SIZE,
    CANONICAL_LEARNING_RATE,
    CANONICAL_MOMENTUM,
    CANONICAL_N_SPLITS,
    CANONICAL_OPTIMIZER_NAME,
    CANONICAL_REDUCE_LR_FACTOR,
    CANONICAL_REDUCE_LR_MIN_DELTA,
    CANONICAL_REDUCE_LR_MIN_LR,
    CANONICAL_REDUCE_LR_PATIENCE,
    CANONICAL_USE_IMAGENET_WEIGHTS,
    CANONICAL_WEIGHT_DECAY,
)
from lineage_cv import (
    attach_manifest_to_inventory,
    build_lineage_plan,
    collect_dataset_inventory,
    load_lineage_manifest,
    sha256_file,
)
from variant_protocol import VARIANT_SPECS, VARIANT_SPECS_BY_NAME


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EfficientNetV2B0 variants without relying on a notebook.")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--augmentation-mode", choices=["none", "traditional"], default="none")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--use-imagenet-weights", dest="use_imagenet_weights", action="store_true")
    weights.add_argument("--no-imagenet-weights", dest="use_imagenet_weights", action="store_false")
    parser.set_defaults(use_imagenet_weights=CANONICAL_USE_IMAGENET_WEIGHTS)
    backbone = parser.add_mutually_exclusive_group()
    backbone.add_argument("--freeze-base", dest="unfreeze_base", action="store_false")
    backbone.add_argument("--unfreeze-base", dest="unfreeze_base", action="store_true")
    parser.set_defaults(unfreeze_base=not CANONICAL_FREEZE_BASE)
    parser.add_argument("--no-resume-training", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--batch-size", type=int, default=CANONICAL_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=CANONICAL_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=CANONICAL_LEARNING_RATE)
    parser.add_argument("--early-stopping-patience", type=int, default=CANONICAL_EARLY_STOPPING_PATIENCE)
    parser.add_argument("--optimizer-name", default=CANONICAL_OPTIMIZER_NAME)
    parser.add_argument("--momentum", type=float, default=CANONICAL_MOMENTUM)
    parser.add_argument("--weight-decay", type=float, default=CANONICAL_WEIGHT_DECAY)
    parser.add_argument("--reduce-lr-patience", type=int, default=CANONICAL_REDUCE_LR_PATIENCE)
    parser.add_argument("--reduce-lr-min-lr", type=float, default=CANONICAL_REDUCE_LR_MIN_LR)
    parser.add_argument("--variant-name", action="append", default=[], help="Run only the given variants.")
    parser.add_argument("--isolate-variants", action="store_true", help="Run each variant in an isolated subprocess.")
    parser.add_argument("--python-bin", default="", help="Python used for isolated subprocesses.")
    test_group = parser.add_mutually_exclusive_group()
    test_group.add_argument("--defer-test-evaluation", dest="defer_test_evaluation", action="store_true")
    test_group.add_argument("--evaluate-test", dest="defer_test_evaluation", action="store_false")
    parser.set_defaults(defer_test_evaluation=True)
    parser.add_argument(
        "--post-selection-sensitivity",
        action="store_true",
        help=(
            "After the validation-only global head is frozen, evaluate all seven heads on test "
            "strictly as a sensitivity analysis; never use these results for head selection."
        ),
    )
    parser.add_argument("--global-head-selection", default="")
    parser.add_argument("--global-head-dataset-id", default="")
    parser.add_argument("--selection-plan", default="")
    parser.add_argument("--selection-campaign-id", default="")
    parser.add_argument("--selection-cell-id", default="")
    parser.add_argument("--lineage-manifest", default="")
    parser.add_argument("--allow-legacy-ungrouped-cv", action="store_true")
    parser.add_argument("--skip-real-source-hash-check", action="store_true")
    parser.add_argument("--strict-generator-fold-isolation", action="store_true")
    return parser.parse_args()


def resolve_variant_specs(variant_names: list[str] | None) -> list[dict[str, object]]:
    if not variant_names:
        return [dict(spec) for spec in VARIANT_SPECS]

    resolved_specs: list[dict[str, object]] = []
    missing: list[str] = []
    for variant_name in variant_names:
        spec = VARIANT_SPECS_BY_NAME.get(variant_name)
        if spec is None:
            missing.append(variant_name)
            continue
        resolved_specs.append(dict(spec))

    if missing:
        available = ", ".join(sorted(VARIANT_SPECS_BY_NAME))
        requested = ", ".join(missing)
        raise ValueError(f"Variants desconhecidas: {requested}. Disponiveis: {available}")

    return resolved_specs


def build_common_config(
    dataset_root: Path,
    augmentation_mode: str,
    use_imagenet_weights: bool,
    unfreeze_base: bool,
    resume_training: bool,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    early_stopping_patience: int,
    optimizer_name: str,
    momentum: float,
    weight_decay: float,
    reduce_lr_patience: int,
    reduce_lr_min_lr: float,
    evaluate_test: bool,
    post_selection_sensitivity: bool,
    lineage_manifest_path: str | None,
    allow_legacy_ungrouped_cv: bool,
    check_real_source_hashes: bool,
    strict_generator_fold_isolation: bool,
    global_head_selection_path: str | None,
    global_head_dataset_id: str | None,
    selection_plan_path: str | None,
    selection_campaign_id: str | None,
    selection_cell_id: str | None,
) -> dict[str, object]:
    return {
        "dataset_root": str(dataset_root),
        "image_size": CANONICAL_IMAGE_SIZE,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "n_splits": CANONICAL_N_SPLITS,
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_delta": 1e-4,
        "optimizer_name": optimizer_name,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "reduce_lr_factor": CANONICAL_REDUCE_LR_FACTOR,
        "reduce_lr_patience": reduce_lr_patience,
        "reduce_lr_min_lr": reduce_lr_min_lr,
        "reduce_lr_min_delta": CANONICAL_REDUCE_LR_MIN_DELTA,
        "augmentation_mode": augmentation_mode,
        "augmentation_rotation_deg": 5.0,
        "augmentation_width_shift": 0.1,
        "augmentation_height_shift": 0.1,
        "augmentation_shear": 0.1,
        "augmentation_zoom": 0.1,
        "augmentation_horizontal_flip": True,
        "augmentation_fill_mode": "nearest",
        "use_imagenet_weights": use_imagenet_weights,
        "freeze_base": not unfreeze_base,
        "resume_training": resume_training,
        "dataset_num_parallel_calls": -1,
        "dataset_prefetch_buffer": -1,
        "state_save_frequency_epochs": 5,
        "load_images_into_memory": True,
        "evaluate_test": evaluate_test,
        "post_selection_sensitivity": post_selection_sensitivity,
        "lineage_manifest_path": lineage_manifest_path,
        "allow_legacy_ungrouped_cv": allow_legacy_ungrouped_cv,
        "check_real_source_hashes": check_real_source_hashes,
        "strict_generator_fold_isolation": strict_generator_fold_isolation,
        "global_head_selection_path": global_head_selection_path,
        "global_head_dataset_id": global_head_dataset_id,
        "selection_plan_path": selection_plan_path,
        "selection_campaign_id": selection_campaign_id,
        "selection_cell_id": selection_cell_id,
    }


def build_variant_config(
    variant: dict[str, object],
    output_dir: Path,
    common_config: dict[str, object],
    smoke_test: bool,
) -> PipelineConfig:
    config = PipelineConfig(
        output_dir=str(output_dir / str(variant["variant_name"]).lower()),
        dense_units=tuple(variant["dense_units"]),
        dropout_rate=float(variant["dropout_rate"]),
        variant_name=str(variant["variant_name"]),
        variant_aliases=(),
        **common_config,
    )
    if smoke_test:
        config = apply_smoke_test_defaults(config)
    return config


def summarize_artifacts(variant: dict[str, object], output_dir: Path, artifacts: dict[str, object]) -> dict[str, object]:
    return {
        "variant_name": variant["variant_name"],
        "output_dir": str(output_dir / str(variant["variant_name"]).lower()),
        "validation_accuracy": artifacts["validation_metrics"].get("accuracy"),
        "validation_macro_f1": artifacts["validation_metrics"].get("macro_f1"),
        "test_accuracy": artifacts["test_metrics"].get("accuracy"),
        "interrupted": artifacts.get("interrupted", False),
        "run_fingerprint": artifacts.get("run_fingerprint"),
        "dataset_content_fingerprint": artifacts.get("dataset_content_fingerprint"),
        "classifier_code_fingerprint": artifacts.get("classifier_code_fingerprint"),
        "backbone_call_mode": artifacts.get("backbone_call_mode"),
        "global_head_selection": artifacts.get("global_head_selection"),
        "evaluate_test": artifacts.get("config", {}).get("evaluate_test"),
        "test_evaluation_role": artifacts.get("test_evaluation_role"),
    }


def run_variants_inprocess(
    dataset_root: Path,
    output_dir: Path,
    augmentation_mode: str,
    use_imagenet_weights: bool,
    unfreeze_base: bool,
    resume_training: bool,
    smoke_test: bool,
    variant_specs: list[dict[str, object]],
    batch_size: int,
    epochs: int,
    learning_rate: float,
    early_stopping_patience: int,
    optimizer_name: str,
    momentum: float,
    weight_decay: float,
    reduce_lr_patience: int,
    reduce_lr_min_lr: float,
    evaluate_test: bool,
    post_selection_sensitivity: bool,
    lineage_manifest_path: str | None,
    allow_legacy_ungrouped_cv: bool,
    check_real_source_hashes: bool,
    strict_generator_fold_isolation: bool,
    global_head_selection_path: str | None,
    global_head_dataset_id: str | None,
    selection_plan_path: str | None,
    selection_campaign_id: str | None,
    selection_cell_id: str | None,
) -> list[dict[str, object]]:
    common_config = build_common_config(
        dataset_root=dataset_root,
        augmentation_mode=augmentation_mode,
        use_imagenet_weights=use_imagenet_weights,
        unfreeze_base=unfreeze_base,
        resume_training=resume_training,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        early_stopping_patience=early_stopping_patience,
        optimizer_name=optimizer_name,
        momentum=momentum,
        weight_decay=weight_decay,
        reduce_lr_patience=reduce_lr_patience,
        reduce_lr_min_lr=reduce_lr_min_lr,
        evaluate_test=evaluate_test,
        post_selection_sensitivity=post_selection_sensitivity,
        lineage_manifest_path=lineage_manifest_path,
        allow_legacy_ungrouped_cv=allow_legacy_ungrouped_cv,
        check_real_source_hashes=check_real_source_hashes,
        strict_generator_fold_isolation=strict_generator_fold_isolation,
        global_head_selection_path=global_head_selection_path,
        global_head_dataset_id=global_head_dataset_id,
        selection_plan_path=selection_plan_path,
        selection_campaign_id=selection_campaign_id,
        selection_cell_id=selection_cell_id,
    )

    all_artifacts: list[dict[str, object]] = []
    for variant in variant_specs:
        variant_name = str(variant["variant_name"])
        config = build_variant_config(variant, output_dir, common_config, smoke_test=smoke_test)
        if is_variant_fully_cached(output_dir, variant_name, dataset_root, expected_config=config):
            print(f"\n===== Variant {variant_name} ja concluida (cache). Reutilizando artifacts_summary.json. =====", flush=True)
            artifacts = load_variant_artifacts(output_dir, variant_name, evaluate_test=evaluate_test)
            all_artifacts.append(summarize_artifacts(variant, output_dir, artifacts))
            if artifacts.get("interrupted"):
                break
            continue
        print(f"\n===== Running {variant_name} =====")
        artifacts = run_pipeline(config)
        all_artifacts.append(summarize_artifacts(variant, output_dir, artifacts))
        if artifacts.get("interrupted"):
            raise RuntimeError(f"Variant {variant_name} was interrupted; campaign is incomplete.")
    return all_artifacts


def build_variant_subprocess_command(
    python_bin: str,
    dataset_root: Path,
    output_dir: Path,
    augmentation_mode: str,
    use_imagenet_weights: bool,
    unfreeze_base: bool,
    resume_training: bool,
    smoke_test: bool,
    variant_name: str,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    early_stopping_patience: int,
    optimizer_name: str,
    momentum: float,
    weight_decay: float,
    reduce_lr_patience: int,
    reduce_lr_min_lr: float,
    evaluate_test: bool,
    post_selection_sensitivity: bool,
    lineage_manifest_path: str | None,
    allow_legacy_ungrouped_cv: bool,
    check_real_source_hashes: bool,
    strict_generator_fold_isolation: bool,
    global_head_selection_path: str | None,
    global_head_dataset_id: str | None,
    selection_plan_path: str | None,
    selection_campaign_id: str | None,
    selection_cell_id: str | None,
) -> list[str]:
    command = [
        python_bin,
        str(Path(__file__).resolve()),
        "--dataset-root",
        str(dataset_root),
        "--output-dir",
        str(output_dir),
        "--augmentation-mode",
        augmentation_mode,
        "--variant-name",
        variant_name,
        "--batch-size",
        str(batch_size),
        "--epochs",
        str(epochs),
        "--learning-rate",
        str(learning_rate),
        "--early-stopping-patience",
        str(early_stopping_patience),
        "--optimizer-name",
        optimizer_name,
        "--momentum",
        str(momentum),
        "--weight-decay",
        str(weight_decay),
        "--reduce-lr-patience",
        str(reduce_lr_patience),
        "--reduce-lr-min-lr",
        str(reduce_lr_min_lr),
    ]
    if use_imagenet_weights:
        command.append("--use-imagenet-weights")
    else:
        command.append("--no-imagenet-weights")
    if unfreeze_base:
        command.append("--unfreeze-base")
    else:
        command.append("--freeze-base")
    if not resume_training:
        command.append("--no-resume-training")
    if smoke_test:
        command.append("--smoke-test")
    if not evaluate_test:
        command.append("--defer-test-evaluation")
    else:
        command.append("--evaluate-test")
        if post_selection_sensitivity:
            command.append("--post-selection-sensitivity")
    if lineage_manifest_path:
        command.extend(["--lineage-manifest", lineage_manifest_path])
    if allow_legacy_ungrouped_cv:
        command.append("--allow-legacy-ungrouped-cv")
    if not check_real_source_hashes:
        command.append("--skip-real-source-hash-check")
    if strict_generator_fold_isolation:
        command.append("--strict-generator-fold-isolation")
    if global_head_selection_path:
        command.extend(["--global-head-selection", global_head_selection_path])
    if global_head_dataset_id:
        command.extend(["--global-head-dataset-id", global_head_dataset_id])
    if selection_plan_path:
        command.extend(["--selection-plan", selection_plan_path])
    if selection_campaign_id:
        command.extend(["--selection-campaign-id", selection_campaign_id])
    if selection_cell_id:
        command.extend(["--selection-cell-id", selection_cell_id])
    return command


def load_variant_artifacts(
    output_dir: Path,
    variant_name: str,
    evaluate_test: bool = False,
) -> dict[str, object]:
    filename = "artifacts_summary_test.json" if evaluate_test else "artifacts_summary.json"
    artifacts_path = output_dir / variant_name.lower() / filename
    if not artifacts_path.exists():
        raise FileNotFoundError(f"Variant summary not found: {artifacts_path}")
    return json.loads(artifacts_path.read_text(encoding="utf-8"))


def is_variant_fully_cached(
    output_dir: Path,
    variant_name: str,
    dataset_root: Path,
    expected_config: PipelineConfig,
) -> bool:
    try:
        variant_dir = output_dir / variant_name.lower()
        artifacts_filename = "artifacts_summary_test.json" if expected_config.evaluate_test else "artifacts_summary.json"
        artifacts_path = variant_dir / artifacts_filename
        if not artifacts_path.exists():
            return False
        artifacts = json.loads(artifacts_path.read_text(encoding="utf-8"))
        if artifacts.get("interrupted") is not False:
            return False
        if artifacts.get("variant_name") != variant_name:
            return False
        if Path(str(artifacts.get("dataset_root", ""))).resolve() != dataset_root.resolve():
            return False
        if (
            artifacts.get("classifier_lineage_safe_cv") is not True
            or artifacts.get("cv_interpretation")
            not in {"conditional_on_fixed_generator", "end_to_end_independent"}
            or not artifacts.get("lineage_audit_fingerprint")
            or not artifacts.get("run_fingerprint")
            or artifacts.get("classifier_code_fingerprint") != classifier_code_fingerprint()
        ):
            return False

        expected_payload = json.loads(json.dumps(asdict(expected_config), ensure_ascii=True))
        if expected_config.evaluate_test:
            selection_path = Path(str(expected_config.global_head_selection_path)).expanduser().resolve()
            from select_global_head import load_selection_certificate

            if not selection_path.is_file():
                return False
            certificate = load_selection_certificate(selection_path)
            datasets = [
                item
                for item in certificate["datasets"]
                if item.get("dataset_id") == expected_config.global_head_dataset_id
            ]
            if len(datasets) != 1:
                return False
            gate = artifacts.get("global_head_selection")
            if (
                not isinstance(gate, dict)
                or gate.get("authorized") is not True
                or gate.get("selection_sha256") != sha256_file(selection_path)
                or gate.get("dataset_id") != expected_config.global_head_dataset_id
                or gate.get("selected_head") != datasets[0]["selected_head"]
                or gate.get("evaluated_head") != variant_name
                or gate.get("publication_primary")
                is not (variant_name == datasets[0]["selected_head"])
                or gate.get("evaluation_role")
                != (
                    "primary_selected_head"
                    if variant_name == datasets[0]["selected_head"]
                    else "post_selection_sensitivity_no_selection_claim"
                )
            ):
                return False
            expected_payload["selection_plan_path"] = str(
                Path(str(certificate["plan_path"])).expanduser().resolve()
            )
            expected_payload["selection_campaign_id"] = datasets[0]["campaign_id"]
            expected_payload["selection_cell_id"] = gate.get("cell_id")
        else:
            forbidden_residues = (
                variant_dir / "artifacts_summary_test.json",
                variant_dir / "predictions_test.csv",
                variant_dir / "predictions_test.npz",
                variant_dir / "confusion_matrix_test.png",
                variant_dir / "gradcam_explainability_cases.png",
                variant_dir / "gradcam_explainability_cases.cases.csv",
                variant_dir / "gradcam_explainability_cases.audit.json",
            )
            if any(path.exists() for path in forbidden_residues):
                return False
        if artifacts.get("config") != expected_payload:
            return False

        manifest_path = (
            Path(expected_config.lineage_manifest_path).expanduser().resolve()
            if expected_config.lineage_manifest_path
            else dataset_root / "lineage_manifest.json"
        )
        if not manifest_path.is_file() or not expected_config.check_real_source_hashes:
            return False
        inventory = collect_dataset_inventory(dataset_root)
        manifest_records, generation_runs, manifest_metadata = load_lineage_manifest(
            manifest_path, dataset_root
        )
        records = attach_manifest_to_inventory(inventory, manifest_records)
        lineage_plan = build_lineage_plan(
            records,
            generation_runs,
            n_splits=expected_config.n_splits,
            seed=expected_config.seed,
            manifest_metadata=manifest_metadata,
            check_real_hashes=True,
            strict_generator_fold_isolation=expected_config.strict_generator_fold_isolation,
        )
        expected_run_fingerprint = build_run_fingerprint(expected_config, lineage_plan.fingerprint)
        expected_content_fingerprint = lineage_plan.audit["validation"]["dataset_content_fingerprint"]
        if artifacts.get("run_fingerprint") != expected_run_fingerprint:
            return False
        if artifacts.get("lineage_audit_fingerprint") != lineage_plan.fingerprint:
            return False
        if artifacts.get("lineage_manifest_sha256") != sha256_file(manifest_path):
            return False
        if artifacts.get("dataset_content_fingerprint") != expected_content_fingerprint:
            return False

        validation_metrics = artifacts.get("validation_metrics", {})
        if validation_metrics.get("available") is not True or "macro_f1" not in validation_metrics:
            return False
        test_available = artifacts.get("test_metrics", {}).get("available") is True
        if bool(expected_config.evaluate_test) != test_available:
            return False

        def prediction_audit_is_valid(raw_audit: object) -> bool:
            if not isinstance(raw_audit, dict):
                return False
            for kind in ("csv", "npz"):
                path = Path(str(raw_audit.get(f"{kind}_path", "")))
                if not path.is_file() or sha256_file(path) != raw_audit.get(f"{kind}_sha256"):
                    return False
            return raw_audit.get("includes_per_fold_probabilities") is True

        saved_files = artifacts.get("saved_files", {})
        if not prediction_audit_is_valid(saved_files.get("validation_predictions")):
            return False
        if expected_config.evaluate_test:
            if not prediction_audit_is_valid(saved_files.get("test_predictions")):
                return False
        elif saved_files.get("test_predictions") is not None:
            return False

        for fold_index in range(1, expected_config.n_splits + 1):
            fold_dir = variant_dir / f"fold_{fold_index}"
            state_path = fold_dir / "fold_state.json"
            checkpoint_path = fold_dir / "best_model.keras"
            if not state_path.is_file() or not checkpoint_path.is_file():
                return False
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("status") != "completed" or state.get("run_fingerprint") != expected_run_fingerprint:
                return False
            summary = state.get("summary", {})
            if summary.get("fold_seed") != expected_config.seed:
                return False
            if summary.get("checkpoint_sha256") != sha256_file(checkpoint_path):
                return False
            if summary.get("checkpoint_size_bytes") != checkpoint_path.stat().st_size:
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return False


def run_variants_isolated(
    dataset_root: Path,
    output_dir: Path,
    augmentation_mode: str,
    use_imagenet_weights: bool,
    unfreeze_base: bool,
    resume_training: bool,
    smoke_test: bool,
    variant_specs: list[dict[str, object]],
    python_bin: str,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    early_stopping_patience: int,
    optimizer_name: str,
    momentum: float,
    weight_decay: float,
    reduce_lr_patience: int,
    reduce_lr_min_lr: float,
    evaluate_test: bool,
    post_selection_sensitivity: bool,
    lineage_manifest_path: str | None,
    allow_legacy_ungrouped_cv: bool,
    check_real_source_hashes: bool,
    strict_generator_fold_isolation: bool,
    global_head_selection_path: str | None,
    global_head_dataset_id: str | None,
    selection_plan_path: str | None,
    selection_campaign_id: str | None,
    selection_cell_id: str | None,
) -> list[dict[str, object]]:
    common_config = build_common_config(
        dataset_root=dataset_root,
        augmentation_mode=augmentation_mode,
        use_imagenet_weights=use_imagenet_weights,
        unfreeze_base=unfreeze_base,
        resume_training=resume_training,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        early_stopping_patience=early_stopping_patience,
        optimizer_name=optimizer_name,
        momentum=momentum,
        weight_decay=weight_decay,
        reduce_lr_patience=reduce_lr_patience,
        reduce_lr_min_lr=reduce_lr_min_lr,
        evaluate_test=evaluate_test,
        post_selection_sensitivity=post_selection_sensitivity,
        lineage_manifest_path=lineage_manifest_path,
        allow_legacy_ungrouped_cv=allow_legacy_ungrouped_cv,
        check_real_source_hashes=check_real_source_hashes,
        strict_generator_fold_isolation=strict_generator_fold_isolation,
        global_head_selection_path=global_head_selection_path,
        global_head_dataset_id=global_head_dataset_id,
        selection_plan_path=selection_plan_path,
        selection_campaign_id=selection_campaign_id,
        selection_cell_id=selection_cell_id,
    )
    all_artifacts: list[dict[str, object]] = []
    for variant in variant_specs:
        variant_name = str(variant["variant_name"])
        expected_config = build_variant_config(variant, output_dir, common_config, smoke_test=smoke_test)
        if is_variant_fully_cached(output_dir, variant_name, dataset_root, expected_config=expected_config):
            print(f"\n===== Variant {variant_name} ja concluida (cache). Reutilizando artifacts_summary.json. =====", flush=True)
            artifacts = load_variant_artifacts(output_dir, variant_name, evaluate_test=evaluate_test)
            all_artifacts.append(summarize_artifacts(variant, output_dir, artifacts))
            if artifacts.get("interrupted"):
                break
            continue
        print(f"\n===== Running {variant_name} in an isolated process =====")
        command = build_variant_subprocess_command(
            python_bin=python_bin,
            dataset_root=dataset_root,
            output_dir=output_dir,
            augmentation_mode=augmentation_mode,
            use_imagenet_weights=use_imagenet_weights,
            unfreeze_base=unfreeze_base,
            resume_training=resume_training,
            smoke_test=smoke_test,
            variant_name=variant_name,
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate,
            early_stopping_patience=early_stopping_patience,
            optimizer_name=optimizer_name,
            momentum=momentum,
            weight_decay=weight_decay,
            reduce_lr_patience=reduce_lr_patience,
            reduce_lr_min_lr=reduce_lr_min_lr,
            evaluate_test=evaluate_test,
            post_selection_sensitivity=post_selection_sensitivity,
            lineage_manifest_path=lineage_manifest_path,
            allow_legacy_ungrouped_cv=allow_legacy_ungrouped_cv,
            check_real_source_hashes=check_real_source_hashes,
            strict_generator_fold_isolation=strict_generator_fold_isolation,
            global_head_selection_path=global_head_selection_path,
            global_head_dataset_id=global_head_dataset_id,
            selection_plan_path=selection_plan_path,
            selection_campaign_id=selection_campaign_id,
            selection_cell_id=selection_cell_id,
        )
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        return_code = subprocess.run(command, cwd=str(Path(__file__).resolve().parent), env=env, check=False).returncode
        if return_code != 0:
            raise RuntimeError(f"Failed to run {variant_name} in isolated subprocess. return_code={return_code}")
        artifacts = load_variant_artifacts(output_dir, variant_name, evaluate_test=evaluate_test)
        all_artifacts.append(summarize_artifacts(variant, output_dir, artifacts))
        if artifacts.get("interrupted"):
            raise RuntimeError(f"Variant {variant_name} was interrupted; campaign is incomplete.")
    return all_artifacts


def run_all_variants(
    dataset_root: str | Path,
    output_dir: str | Path,
    augmentation_mode: str = "none",
    use_imagenet_weights: bool = CANONICAL_USE_IMAGENET_WEIGHTS,
    unfreeze_base: bool = not CANONICAL_FREEZE_BASE,
    resume_training: bool = True,
    smoke_test: bool = False,
    variant_names: list[str] | None = None,
    isolate_processes: bool = False,
    python_bin: str = "",
    batch_size: int = CANONICAL_BATCH_SIZE,
    epochs: int = CANONICAL_EPOCHS,
    learning_rate: float = CANONICAL_LEARNING_RATE,
    early_stopping_patience: int = CANONICAL_EARLY_STOPPING_PATIENCE,
    optimizer_name: str = CANONICAL_OPTIMIZER_NAME,
    momentum: float = CANONICAL_MOMENTUM,
    weight_decay: float = CANONICAL_WEIGHT_DECAY,
    reduce_lr_patience: int = CANONICAL_REDUCE_LR_PATIENCE,
    reduce_lr_min_lr: float = CANONICAL_REDUCE_LR_MIN_LR,
    evaluate_test: bool = False,
    post_selection_sensitivity: bool = False,
    lineage_manifest_path: str | None = None,
    allow_legacy_ungrouped_cv: bool = False,
    check_real_source_hashes: bool = True,
    strict_generator_fold_isolation: bool = False,
    global_head_selection_path: str | None = None,
    global_head_dataset_id: str | None = None,
    selection_plan_path: str | None = None,
    selection_campaign_id: str | None = None,
    selection_cell_id: str | None = None,
) -> list[dict[str, object]]:
    resolved_dataset_root = Path(dataset_root).expanduser().resolve()
    resolved_output_dir = Path(output_dir).expanduser().resolve()
    resolved_variant_specs = resolve_variant_specs(variant_names)
    if evaluate_test:
        if not global_head_selection_path or not global_head_dataset_id:
            raise ValueError(
                "Test evaluation requires a frozen global-head selection and dataset id."
            )
        from select_global_head import load_selection_certificate

        certificate = load_selection_certificate(Path(global_head_selection_path))
        datasets = [
            item for item in certificate["datasets"] if item.get("dataset_id") == global_head_dataset_id
        ]
        if len(datasets) != 1:
            raise ValueError(f"Selection dataset_id is absent or duplicated: {global_head_dataset_id!r}")
        selected_head = str(datasets[0]["selected_head"])
        requested_heads = [str(spec["variant_name"]) for spec in resolved_variant_specs]
        expected_heads = list(VARIANT_SPECS_BY_NAME) if post_selection_sensitivity else [selected_head]
        if requested_heads != expected_heads:
            raise ValueError(
                f"Test evaluation requested heads {requested_heads}; expected {expected_heads}."
            )
    resolved_python_bin = python_bin or sys.executable

    if isolate_processes and len(resolved_variant_specs) > 1:
        return run_variants_isolated(
            dataset_root=resolved_dataset_root,
            output_dir=resolved_output_dir,
            augmentation_mode=augmentation_mode,
            use_imagenet_weights=use_imagenet_weights,
            unfreeze_base=unfreeze_base,
            resume_training=resume_training,
            smoke_test=smoke_test,
            variant_specs=resolved_variant_specs,
            python_bin=resolved_python_bin,
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate,
            early_stopping_patience=early_stopping_patience,
            optimizer_name=optimizer_name,
            momentum=momentum,
            weight_decay=weight_decay,
            reduce_lr_patience=reduce_lr_patience,
            reduce_lr_min_lr=reduce_lr_min_lr,
            evaluate_test=evaluate_test,
            post_selection_sensitivity=post_selection_sensitivity,
            lineage_manifest_path=lineage_manifest_path,
            allow_legacy_ungrouped_cv=allow_legacy_ungrouped_cv,
            check_real_source_hashes=check_real_source_hashes,
            strict_generator_fold_isolation=strict_generator_fold_isolation,
            global_head_selection_path=global_head_selection_path,
            global_head_dataset_id=global_head_dataset_id,
            selection_plan_path=selection_plan_path,
            selection_campaign_id=selection_campaign_id,
            selection_cell_id=selection_cell_id,
        )

    return run_variants_inprocess(
        dataset_root=resolved_dataset_root,
        output_dir=resolved_output_dir,
        augmentation_mode=augmentation_mode,
        use_imagenet_weights=use_imagenet_weights,
        unfreeze_base=unfreeze_base,
        resume_training=resume_training,
        smoke_test=smoke_test,
        variant_specs=resolved_variant_specs,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        early_stopping_patience=early_stopping_patience,
        optimizer_name=optimizer_name,
        momentum=momentum,
        weight_decay=weight_decay,
        reduce_lr_patience=reduce_lr_patience,
        reduce_lr_min_lr=reduce_lr_min_lr,
        evaluate_test=evaluate_test,
        post_selection_sensitivity=post_selection_sensitivity,
        lineage_manifest_path=lineage_manifest_path,
        allow_legacy_ungrouped_cv=allow_legacy_ungrouped_cv,
        check_real_source_hashes=check_real_source_hashes,
        strict_generator_fold_isolation=strict_generator_fold_isolation,
        global_head_selection_path=global_head_selection_path,
        global_head_dataset_id=global_head_dataset_id,
        selection_plan_path=selection_plan_path,
        selection_campaign_id=selection_campaign_id,
        selection_cell_id=selection_cell_id,
    )


def main() -> None:
    args = parse_args()
    all_artifacts = run_all_variants(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        augmentation_mode=args.augmentation_mode,
        use_imagenet_weights=args.use_imagenet_weights,
        unfreeze_base=args.unfreeze_base,
        resume_training=not args.no_resume_training,
        smoke_test=args.smoke_test,
        variant_names=args.variant_name,
        isolate_processes=args.isolate_variants,
        python_bin=args.python_bin,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        early_stopping_patience=args.early_stopping_patience,
        optimizer_name=args.optimizer_name,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        reduce_lr_patience=args.reduce_lr_patience,
        reduce_lr_min_lr=args.reduce_lr_min_lr,
        evaluate_test=not args.defer_test_evaluation,
        post_selection_sensitivity=args.post_selection_sensitivity,
        lineage_manifest_path=args.lineage_manifest or None,
        allow_legacy_ungrouped_cv=args.allow_legacy_ungrouped_cv,
        check_real_source_hashes=not args.skip_real_source_hash_check,
        strict_generator_fold_isolation=args.strict_generator_fold_isolation,
        global_head_selection_path=args.global_head_selection or None,
        global_head_dataset_id=args.global_head_dataset_id or None,
        selection_plan_path=args.selection_plan or None,
        selection_campaign_id=args.selection_campaign_id or None,
        selection_cell_id=args.selection_cell_id or None,
    )
    print("\nVariant summary:")
    print(json.dumps(all_artifacts, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
