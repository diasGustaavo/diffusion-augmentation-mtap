"""Exact paired comparisons from audited per-image prediction artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from experiment_protocol import (
    CLASSIFIER_PROTOCOL_REVISION,
    classifier_code_fingerprint,
)
from select_global_head import factor_tuple, load_selection_certificate
from variant_protocol import VARIANT_SPECS_BY_NAME


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def exact_mcnemar_p_value(reference_correct: list[bool], comparison_correct: list[bool]) -> dict[str, Any]:
    if len(reference_correct) != len(comparison_correct) or not reference_correct:
        raise ValueError("Paired correctness vectors must be non-empty and have equal length.")
    reference_only = sum(ref and not comp for ref, comp in zip(reference_correct, comparison_correct))
    comparison_only = sum(comp and not ref for ref, comp in zip(reference_correct, comparison_correct))
    discordant = reference_only + comparison_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(discordant, index) for index in range(min(reference_only, comparison_only) + 1))
        p_value = min(1.0, 2.0 * tail / (2**discordant))
    return {
        "reference_correct_comparison_wrong": reference_only,
        "reference_wrong_comparison_correct": comparison_only,
        "discordant_pairs": discordant,
        "exact_two_sided_p_value": p_value,
    }


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    if not p_values:
        raise ValueError("BH correction requires a non-empty predeclared comparison family.")
    if any(not math.isfinite(value) or value < 0 or value > 1 for value in p_values):
        raise ValueError("BH correction requires finite p-values in [0, 1].")
    count = len(p_values)
    order = sorted(range(count), key=lambda index: (p_values[index], index))
    adjusted = [0.0] * count
    running = 1.0
    for reverse_rank, index in enumerate(reversed(order), start=1):
        rank = count - reverse_rank + 1
        running = min(running, p_values[index] * count / rank)
        adjusted[index] = min(1.0, running)
    return adjusted


def ensemble_mean_matches(probabilities: np.ndarray, folds: np.ndarray) -> bool:
    """Reproduce the producer's mean without weakening numerical validation.

    The classifier averages float32 predictions, then stores both arrays as
    float64. Recomputing in float64 is a different arithmetic operation.
    Accept that path only when every fold value is exactly float32-representable
    and the recomputed float32 mean matches the stored mean exactly.
    """
    if np.allclose(probabilities, folds.mean(axis=0), rtol=0.0, atol=1e-12):
        return True
    folds32 = folds.astype(np.float32)
    return bool(
        np.array_equal(folds, folds32.astype(np.float64))
        and np.array_equal(probabilities, folds32.mean(axis=0).astype(np.float64))
    )


def load_test_predictions(
    artifacts_path: Path,
    selection_path: Path,
    dataset_id: str,
    *,
    allow_post_selection_sensitivity: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    artifacts_path = artifacts_path.expanduser().resolve()
    payload = json.loads(artifacts_path.read_text(encoding="utf-8"))
    if (
        payload.get("interrupted") is not False
        or payload.get("config", {}).get("protocol_revision") != CLASSIFIER_PROTOCOL_REVISION
        or payload.get("classifier_code_fingerprint") != classifier_code_fingerprint()
        or payload.get("backbone_call_mode") != "propagated_train_eval_context"
        or payload.get("classifier_lineage_safe_cv") is not True
        or payload.get("test_metrics", {}).get("available") is not True
    ):
        raise ValueError(f"Test artifact is incomplete, stale, or not current: {artifacts_path}")
    selection_path = selection_path.expanduser().resolve()
    certificate = load_selection_certificate(selection_path)
    datasets = [item for item in certificate["datasets"] if item.get("dataset_id") == dataset_id]
    if len(datasets) != 1:
        raise ValueError(f"Selection certificate lacks dataset_id={dataset_id!r}.")
    dataset_certificate = datasets[0]
    selected_head = str(dataset_certificate["selected_head"])
    evaluated_head = str(payload.get("variant_name", "")).strip()
    sensitivity = evaluated_head != selected_head
    gate = payload.get("global_head_selection")
    if (
        not isinstance(gate, dict)
        or gate.get("authorized") is not True
        or gate.get("selection_uses_test_metrics") is not False
        or gate.get("dataset_id") != dataset_id
        or gate.get("selected_head") != selected_head
        or gate.get("evaluated_head") != evaluated_head
        or (sensitivity and not allow_post_selection_sensitivity)
        or gate.get("evaluation_role")
        != (
            "post_selection_sensitivity_no_selection_claim"
            if sensitivity
            else "primary_selected_head"
        )
        or gate.get("publication_primary") is not (not sensitivity)
        or payload.get("test_evaluation_role") != gate.get("evaluation_role")
        or (
            sensitivity
            and payload.get("config", {}).get("post_selection_sensitivity") is not True
        )
        or payload.get("config", {}).get("global_head_dataset_id") != dataset_id
        or sha256_file(selection_path) != gate.get("selection_sha256")
        or Path(str(gate.get("selection_path", ""))).expanduser().resolve() != selection_path
    ):
        raise ValueError(f"Test artifact is not bound to the frozen selected head: {artifacts_path}")
    cell_id = str(gate.get("cell_id", "")).strip()
    matching_evidence = [
        item
        for item in dataset_certificate["evidence"]
        if item.get("cell_id") == cell_id and item.get("head") == evaluated_head
    ]
    if len(matching_evidence) != 1:
        raise ValueError(f"Test artifact gate has no unique frozen cell evidence: {artifacts_path}")
    cell_evidence = matching_evidence[0]
    if (
        gate.get("campaign_id") != dataset_certificate.get("campaign_id")
        or gate.get("plan_sha256") != certificate.get("plan_sha256")
        or gate.get("certificate_payload_sha256")
        != certificate.get("certificate_payload_sha256")
        or payload.get("condition_audit") != cell_evidence.get("condition_audit")
        or payload.get("dataset_content_fingerprint")
        != cell_evidence.get("dataset_content_fingerprint")
        or any(
            payload.get("config", {}).get(key) != value
            for key, value in cell_evidence.get("expected_config", {}).items()
        )
    ):
        raise ValueError(f"Test artifact no longer matches its frozen factor cell: {artifacts_path}")
    audit = payload.get("saved_files", {}).get("test_predictions")
    if not isinstance(audit, dict):
        raise ValueError(f"Test prediction audit is absent: {artifacts_path}")
    csv_path = Path(str(audit.get("csv_path", "")))
    npz_path = Path(str(audit.get("npz_path", "")))
    if not csv_path.is_file() or sha256_file(csv_path) != audit.get("csv_sha256"):
        raise ValueError(f"Test prediction CSV is missing or hash-mismatched: {artifacts_path}")
    if not npz_path.is_file() or sha256_file(npz_path) != audit.get("npz_sha256"):
        raise ValueError(f"Test prediction NPZ is missing or hash-mismatched: {artifacts_path}")
    frame = pd.read_csv(csv_path)
    required = {
        "path",
        "source_id",
        "true_label_index",
        "predicted_label_index",
        "true_label",
        "predicted_label",
    }
    if required - set(frame.columns):
        raise ValueError(f"Test prediction CSV lacks paired fields: {artifacts_path}")
    frame["source_id"] = frame["source_id"].astype(str)
    if frame["source_id"].eq("").any() or frame["source_id"].duplicated().any():
        raise ValueError(f"Test source_id must be non-empty and unique: {artifacts_path}")
    with np.load(npz_path, allow_pickle=False) as arrays:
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
            raise ValueError(f"Test prediction NPZ lacks audited arrays: {artifacts_path}")
        paths = arrays["paths"].astype(str)
        source_ids = arrays["source_ids"].astype(str)
        class_names = arrays["class_names"].astype(str).tolist()
        y_true = arrays["y_true"].astype(np.int64)
        y_pred = arrays["y_pred"].astype(np.int64)
        probabilities = arrays["mean_probabilities"].astype(np.float64)
        fold_probabilities = arrays["fold_probabilities"].astype(np.float64)
    class_count = len(class_names)
    n_splits = int(payload["config"]["n_splits"])
    if (
        class_names != payload.get("class_names")
        or not np.array_equal(paths, frame["path"].astype(str).to_numpy())
        or not np.array_equal(source_ids, frame["source_id"].astype(str).to_numpy())
        or not np.array_equal(y_true, frame["true_label_index"].astype(int).to_numpy())
        or not np.array_equal(y_pred, frame["predicted_label_index"].astype(int).to_numpy())
        or frame["true_label"].astype(str).tolist() != [class_names[int(value)] for value in y_true]
        or frame["predicted_label"].astype(str).tolist() != [class_names[int(value)] for value in y_pred]
        or probabilities.shape != (len(frame), class_count)
        or fold_probabilities.shape != (n_splits, len(frame), class_count)
        or not np.isfinite(probabilities).all()
        or not np.isfinite(fold_probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0.0, atol=1e-6)
        or not np.allclose(fold_probabilities.sum(axis=2), 1.0, rtol=0.0, atol=1e-6)
        or not ensemble_mean_matches(probabilities, fold_probabilities)
        or not np.array_equal(y_pred, probabilities.argmax(axis=1))
    ):
        raise ValueError(f"Test CSV/NPZ/probabilities disagree: {artifacts_path}")
    declared_metrics = payload["test_metrics"]
    accuracy = float(np.mean(y_true == y_pred))
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=list(range(class_count)), average="macro", zero_division=0)
    )
    if (
        not math.isclose(float(declared_metrics.get("accuracy", -1)), accuracy, rel_tol=0.0, abs_tol=1e-12)
        or not math.isclose(float(declared_metrics.get("macro_f1", -1)), macro_f1, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise ValueError(f"Declared test metrics disagree with audited predictions: {artifacts_path}")
    payload["_statistics_input_audit"] = {
        "artifact_sha256": sha256_file(artifacts_path),
        "csv_sha256": audit["csv_sha256"],
        "npz_sha256": audit["npz_sha256"],
        "selected_head": selected_head,
        "evaluated_head": evaluated_head,
        "evaluation_role": gate["evaluation_role"],
        "publication_primary": not sensitivity,
        "selection_sha256": sha256_file(selection_path),
        "campaign_id": dataset_certificate["campaign_id"],
        "cell_id": cell_id,
        "factors": cell_evidence["factors"],
    }
    return frame, payload


def compare_artifacts(
    pairs: list[
        tuple[
            str,
            str,
            Path,
            str,
            dict[str, Any],
            str,
            Path,
            str,
            dict[str, Any],
        ]
    ],
    selection_path: Path,
    dataset_id: str,
    family_id: str,
    analysis_plan_path: Path,
    alpha: float = 0.05,
) -> dict[str, Any]:
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be finite and strictly between 0 and 1.")
    if not pairs:
        raise ValueError("The predeclared paired-comparison family cannot be empty.")
    labels = [item[0] for item in pairs]
    if len(labels) != len(set(labels)):
        raise ValueError("Paired comparison labels must be unique within a family.")
    selection_path = selection_path.expanduser().resolve()
    analysis_plan_path = analysis_plan_path.expanduser().resolve()
    certificate = load_selection_certificate(selection_path)
    datasets = [item for item in certificate["datasets"] if item.get("dataset_id") == dataset_id]
    if len(datasets) != 1:
        raise ValueError(f"Selection certificate lacks dataset_id={dataset_id!r}.")
    frozen_families = [
        item
        for item in datasets[0].get("paired_analysis_families", [])
        if item.get("family_id") == family_id
    ]
    if (
        len(frozen_families) != 1
        or Path(str(frozen_families[0].get("plan_path", ""))).resolve()
        != analysis_plan_path
        or frozen_families[0].get("plan_sha256") != sha256_file(analysis_plan_path)
    ):
        raise ValueError(
            "Paired family was not hash-frozen in the validation-only selection plan/certificate."
        )

    loaded: dict[Path, tuple[pd.DataFrame, dict[str, Any]]] = {}

    def audited(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
        resolved = path.expanduser().resolve()
        if resolved not in loaded:
            loaded[resolved] = load_test_predictions(resolved, selection_path, dataset_id)
        frame, payload = loaded[resolved]
        return frame.copy(), payload

    reference_test_fingerprint: str | None = None
    rows: list[dict[str, Any]] = []
    for (
        label,
        reference_label,
        reference_path,
        reference_cell_id,
        reference_factors,
        comparison_label,
        comparison_path,
        comparison_cell_id,
        comparison_factors,
    ) in pairs:
        if reference_path.resolve() == comparison_path.resolve():
            raise ValueError(f"Paired comparison {label} compares an artifact with itself.")
        reference, reference_payload = audited(reference_path)
        comparison, comparison_payload = audited(comparison_path)
        reference_binding = reference_payload["_statistics_input_audit"]
        comparison_binding = comparison_payload["_statistics_input_audit"]
        if (
            reference_binding.get("cell_id") != reference_cell_id
            or factor_tuple(reference_binding.get("factors", {}))
            != factor_tuple(reference_factors)
        ):
            raise ValueError(
                f"Reference endpoint in {label} does not match its predeclared cell_id/factors."
            )
        if (
            comparison_binding.get("cell_id") != comparison_cell_id
            or factor_tuple(comparison_binding.get("factors", {}))
            != factor_tuple(comparison_factors)
        ):
            raise ValueError(
                f"Comparison {label} does not match its predeclared cell_id/factors."
            )
        reference_fingerprint = reference_payload["comparison_split_fingerprints"]["external_test"]
        comparison_fingerprint = comparison_payload["comparison_split_fingerprints"]["external_test"]
        if reference_test_fingerprint is None:
            reference_test_fingerprint = reference_fingerprint
        if (
            reference_fingerprint != reference_test_fingerprint
            or comparison_fingerprint != reference_test_fingerprint
        ):
            raise ValueError(f"Comparison {label} uses a different external test set.")
        reference = reference.set_index("source_id").sort_index()
        comparison = comparison.set_index("source_id").sort_index()
        if not reference.index.equals(comparison.index):
            raise ValueError(f"Comparison {label} has a different source_id universe.")
        if not reference["true_label_index"].equals(comparison["true_label_index"]):
            raise ValueError(f"Comparison {label} has different true labels after source_id alignment.")
        reference_correct = (
            reference["true_label_index"].to_numpy()
            == reference["predicted_label_index"].to_numpy()
        ).tolist()
        comparison_correct = (
            comparison["true_label_index"].to_numpy()
            == comparison["predicted_label_index"].to_numpy()
        ).tolist()
        reference_accuracy = float(np.mean(reference_correct))
        comparison_accuracy = float(np.mean(comparison_correct))
        rows.append(
            {
                "label": label,
                "reference_label": reference_label,
                "comparison_label": comparison_label,
                "reference_artifact_path": str(reference_path.resolve()),
                "comparison_artifact_path": str(comparison_path.resolve()),
                "reference_input_audit": reference_binding,
                "comparison_input_audit": comparison_binding,
                "reference_cell_id": reference_cell_id,
                "comparison_cell_id": comparison_cell_id,
                "reference_factors": reference_factors,
                "comparison_factors": comparison_factors,
                "accuracy_reference": reference_accuracy,
                "accuracy_comparison": comparison_accuracy,
                "delta_pp": 100.0 * (comparison_accuracy - reference_accuracy),
                **exact_mcnemar_p_value(reference_correct, comparison_correct),
            }
        )
    adjusted = benjamini_hochberg([row["exact_two_sided_p_value"] for row in rows])
    for row, adjusted_p in zip(rows, adjusted):
        row["bh_adjusted_p_value"] = adjusted_p
        row["reject_at_alpha"] = adjusted_p <= alpha
    return {
        "schema_version": 2,
        "test_uses_source_id_alignment": True,
        "test": "exact_two_sided_mcnemar",
        "multiple_testing_correction": "Benjamini-Hochberg",
        "alpha": alpha,
        "family_id": family_id,
        "family_predeclared": True,
        "predeclaration_audited_in_selection_certificate": True,
        "analysis_plan_path": str(analysis_plan_path),
        "analysis_plan_sha256": sha256_file(analysis_plan_path),
        "statistics_code_sha256": sha256_file(Path(__file__).resolve()),
        "selection_path": str(selection_path.resolve()),
        "selection_sha256": sha256_file(selection_path),
        "dataset_id": dataset_id,
        "external_test_fingerprint": reference_test_fingerprint,
        "comparisons": rows,
    }


def compare_from_plan(plan_path: Path) -> dict[str, Any]:
    plan_path = plan_path.expanduser().resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("schema_version") != 2:
        raise ValueError("Paired analysis plan must be an object with schema_version=2.")
    if set(plan) != {
        "schema_version",
        "family_id",
        "dataset_id",
        "global_head_selection",
        "alpha",
        "comparisons",
    }:
        raise ValueError("Paired analysis plan has missing or unexpected fields.")
    if not isinstance(plan["family_id"], str) or not plan["family_id"].strip():
        raise ValueError("Paired analysis plan requires a non-empty family_id.")
    comparisons = plan["comparisons"]
    required_entry_fields = {"label", "cell_id", "factors", "artifacts_by_head"}
    if not isinstance(comparisons, list) or not comparisons or any(
        not isinstance(item, dict)
        or set(item) != {"label", "reference", "comparison"}
        for item in comparisons
    ):
        raise ValueError("Paired analysis comparisons must be a non-empty predeclared list.")
    selection_path_raw = Path(str(plan["global_head_selection"])).expanduser()
    selection_path = (
        (plan_path.parent / selection_path_raw).resolve()
        if not selection_path_raw.is_absolute()
        else selection_path_raw.resolve()
    )
    certificate = load_selection_certificate(selection_path)
    datasets = [
        item for item in certificate["datasets"] if item.get("dataset_id") == plan["dataset_id"]
    ]
    if len(datasets) != 1:
        raise ValueError("Paired plan dataset is absent from the selection certificate.")
    selected_head = str(datasets[0]["selected_head"])
    seen_labels: set[str] = set()
    resolved_pairs = []
    for item in comparisons:
        label = str(item["label"]).strip()
        if not label or label in seen_labels:
            raise ValueError("Paired comparison labels must be non-empty and unique.")
        seen_labels.add(label)
        endpoints = []
        for endpoint_name in ("reference", "comparison"):
            endpoint = item[endpoint_name]
            if (
                not isinstance(endpoint, dict)
                or set(endpoint) != required_entry_fields
                or not isinstance(endpoint.get("factors"), dict)
                or not isinstance(endpoint.get("artifacts_by_head"), dict)
                or set(endpoint["artifacts_by_head"]) != set(VARIANT_SPECS_BY_NAME)
            ):
                raise ValueError(f"Paired {endpoint_name} endpoint is malformed.")
            factor_tuple(endpoint["factors"])
            raw_artifact = Path(str(endpoint["artifacts_by_head"][selected_head])).expanduser()
            artifact = (
                (plan_path.parent / raw_artifact).resolve()
                if not raw_artifact.is_absolute()
                else raw_artifact.resolve()
            )
            endpoints.append(
                (
                    str(endpoint["label"]),
                    artifact,
                    str(endpoint["cell_id"]),
                    endpoint["factors"],
                )
            )
        resolved_pairs.append((label, *endpoints[0], *endpoints[1]))
    result = compare_artifacts(
        pairs=resolved_pairs,
        selection_path=selection_path,
        dataset_id=str(plan["dataset_id"]),
        family_id=str(plan["family_id"]),
        alpha=float(plan["alpha"]),
        analysis_plan_path=plan_path,
    )
    return result


def parse_comparison(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Comparison must have LABEL=ARTIFACTS_JSON format.")
    label, path = value.split("=", 1)
    if not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Comparison label and path must be non-empty.")
    return label.strip(), Path(path).expanduser().resolve()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = compare_from_plan(Path(args.plan))
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
