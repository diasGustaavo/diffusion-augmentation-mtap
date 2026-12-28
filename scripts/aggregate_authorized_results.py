#!/usr/bin/env python3
"""Aggregate publication outputs from globally selected, authorized test artifacts only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from experiment_protocol import CLASSIFIER_PROTOCOL_REVISION, classifier_code_fingerprint
from paired_prediction_statistics import compare_from_plan, load_test_predictions, sha256_file
from select_global_head import load_selection_certificate
from variant_protocol import VARIANT_SPECS_BY_NAME


def parse_artifact(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Artifact must use CELL_ID=artifacts_summary_test.json.")
    cell_id, raw_path = value.split("=", 1)
    if not cell_id.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Artifact cell/path must be non-empty.")
    return cell_id.strip(), Path(raw_path).expanduser().resolve()


def parse_sensitivity_artifact(value: str) -> tuple[str, str, Path]:
    if "=" not in value or ":" not in value.split("=", 1)[0]:
        raise argparse.ArgumentTypeError(
            "Sensitivity artifact must use CELL_ID:HEAD=artifacts_summary_test.json."
        )
    binding, raw_path = value.split("=", 1)
    cell_id, head = binding.rsplit(":", 1)
    if not cell_id.strip() or not head.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Sensitivity cell/head/path must be non-empty.")
    return cell_id.strip(), head.strip(), Path(raw_path).expanduser().resolve()


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0 or successes < 0 or successes > total:
        raise ValueError("Wilson interval requires 0 <= successes <= positive total.")
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    radius = z * math.sqrt(
        proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)
    ) / denominator
    return center - radius, center + radius


def summarize_cell(
    cell_id: str,
    predictions: pd.DataFrame,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    audit = payload["_statistics_input_audit"]
    y_true = predictions["true_label_index"].astype(int)
    y_pred = predictions["predicted_label_index"].astype(int)
    class_names = list(payload["class_names"])
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    successes = int((y_true == y_pred).sum())
    lower, upper = wilson_interval(successes, len(predictions))
    factors = audit["factors"]
    row = {
        "dataset_id": payload["config"]["global_head_dataset_id"],
        "campaign_id": audit["campaign_id"],
        "cell_id": cell_id,
        "selected_head": audit["selected_head"],
        **{f"factor_{key}": value for key, value in sorted(factors.items())},
        "sample_count": len(predictions),
        "correct_count": successes,
        "accuracy": successes / len(predictions),
        "wilson_95_lower": lower,
        "wilson_95_upper": upper,
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "artifact_sha256": audit["artifact_sha256"],
        "prediction_csv_sha256": audit["csv_sha256"],
        "prediction_npz_sha256": audit["npz_sha256"],
    }
    per_class = [
        {
            "dataset_id": row["dataset_id"],
            "cell_id": cell_id,
            "class_index": index,
            "class_name": class_name,
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, class_name in enumerate(class_names)
    ]
    return row, per_class


def validation_all_head_summary(dataset_certificate: dict[str, Any]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for evidence in dataset_certificate["evidence"]:
        grouped.setdefault(str(evidence["cell_id"]), []).append(evidence)
    rows: list[dict[str, Any]] = []
    for cell_id, evidence in sorted(grouped.items()):
        accuracies = [float(item["external_validation_accuracy"]) for item in evidence]
        macro_f1 = [float(item["external_validation_macro_f1"]) for item in evidence]
        maximum_accuracy = max(accuracies)
        rows.append(
            {
                "cell_id": cell_id,
                "head_count": len(evidence),
                "validation_accuracy_all_head_mean": fmean(accuracies),
                "validation_accuracy_all_head_sample_sd": stdev(accuracies),
                "validation_macro_f1_all_head_mean": fmean(macro_f1),
                "validation_macro_f1_all_head_sample_sd": stdev(macro_f1),
                "validation_accuracy_best_heads": sorted(
                    str(item["head"])
                    for item in evidence
                    if float(item["external_validation_accuracy"]) == maximum_accuracy
                ),
            }
        )
    return rows


def aggregate(
    selection_path: Path,
    dataset_id: str,
    artifacts: list[tuple[str, Path]],
    paired_plan_paths: list[Path],
    sensitivity_artifacts: list[tuple[str, str, Path]] | None = None,
) -> dict[str, Any]:
    selection_path = selection_path.expanduser().resolve()
    certificate = load_selection_certificate(selection_path)
    datasets = [item for item in certificate["datasets"] if item.get("dataset_id") == dataset_id]
    if len(datasets) != 1:
        raise ValueError(f"Selection certificate lacks unique dataset_id={dataset_id!r}.")
    dataset_certificate = datasets[0]
    expected_cells = {
        str(item["cell_id"]) for item in dataset_certificate["expected_factor_cells"]
    }
    declared_cells = [cell_id for cell_id, _ in artifacts]
    if len(declared_cells) != len(set(declared_cells)) or set(declared_cells) != expected_cells:
        raise ValueError(
            f"Authorized test artifacts must cover every frozen factor cell exactly; "
            f"expected={sorted(expected_cells)}, got={sorted(declared_cells)}."
        )

    cell_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    artifact_audit: list[dict[str, Any]] = []
    primary_predictions_by_cell: dict[str, pd.DataFrame] = {}
    for declared_cell_id, artifacts_path in artifacts:
        predictions, payload = load_test_predictions(
            artifacts_path, selection_path, dataset_id
        )
        actual_cell_id = payload["_statistics_input_audit"]["cell_id"]
        if actual_cell_id != declared_cell_id:
            raise ValueError(
                f"Artifact declared as {declared_cell_id!r} is authorized for {actual_cell_id!r}."
            )
        row, per_class = summarize_cell(declared_cell_id, predictions, payload)
        primary_predictions_by_cell[declared_cell_id] = predictions.sort_values(
            "source_id", kind="stable"
        ).reset_index(drop=True)
        cell_rows.append(row)
        per_class_rows.extend(per_class)
        artifact_audit.append(
            {
                "cell_id": declared_cell_id,
                "path": str(artifacts_path),
                "sha256": sha256_file(artifacts_path),
                "run_fingerprint": payload["run_fingerprint"],
                "dataset_content_fingerprint": payload["dataset_content_fingerprint"],
            }
        )

    maximum_accuracy = max(row["accuracy"] for row in cell_rows)
    maximum_macro_f1 = max(row["macro_f1"] for row in cell_rows)
    if len(paired_plan_paths) != 4 or len({path.resolve() for path in paired_plan_paths}) != 4:
        raise ValueError("Aggregation requires exactly four distinct predeclared paired plans.")
    paired_families = [compare_from_plan(path) for path in paired_plan_paths]
    expected_family_ids = {
        str(item["family_id"]) for item in dataset_certificate["paired_analysis_families"]
    }
    observed_family_ids = {str(item.get("family_id", "")) for item in paired_families}
    if len(observed_family_ids) != 4 or observed_family_ids != expected_family_ids or any(
        item.get("dataset_id") != dataset_id
        or item.get("selection_sha256") != sha256_file(selection_path)
        or item.get("family_predeclared") is not True
        or item.get("predeclaration_audited_in_selection_certificate") is not True
        for item in paired_families
    ):
        raise ValueError(
            "Paired analysis plans do not exactly match the four families frozen before test."
        )
    authorized_artifact_paths = {str(path.resolve()) for _, path in artifacts}
    paired_artifact_paths = {
        str(Path(row[path_key]).resolve())
        for family in paired_families
        for row in family["comparisons"]
        for path_key in ("reference_artifact_path", "comparison_artifact_path")
    }
    if not paired_artifact_paths.issubset(authorized_artifact_paths):
        raise ValueError("Paired family references an artifact outside the authorized aggregation set.")

    expected_bindings = {
        (cell_id, head) for cell_id in expected_cells for head in VARIANT_SPECS_BY_NAME
    }
    declared_bindings = [
        (cell_id, head) for cell_id, head, _ in (sensitivity_artifacts or [])
    ]
    if (
        len(expected_cells) != 18
        or len(declared_bindings) != len(set(declared_bindings))
        or set(declared_bindings) != expected_bindings
    ):
        raise ValueError(
            "Publication-ready aggregation requires exactly 18 x 7=126 post-selection "
            "sensitivity artifacts, one per frozen cell/head binding."
        )
    test_all_head_sensitivity: list[dict[str, Any]] = []
    test_all_head_sensitivity_rows: list[dict[str, Any]] = []
    confusion_matrix_test_long: list[dict[str, Any]] = []
    if sensitivity_artifacts is not None:
        primary_by_cell = {cell_id: path.resolve() for cell_id, path in artifacts}
        grouped_sensitivity: dict[str, list[dict[str, Any]]] = {
            cell_id: [] for cell_id in expected_cells
        }
        for cell_id, declared_head, artifact_path in sensitivity_artifacts:
            predictions, payload = load_test_predictions(
                artifact_path,
                selection_path,
                dataset_id,
                allow_post_selection_sensitivity=True,
            )
            audit = payload["_statistics_input_audit"]
            if audit["cell_id"] != cell_id or audit["evaluated_head"] != declared_head:
                raise ValueError(
                    f"Sensitivity artifact binding disagrees for {cell_id}/{declared_head}."
                )
            if declared_head == dataset_certificate["selected_head"] and (
                artifact_path.resolve() != primary_by_cell[cell_id]
                or audit["publication_primary"] is not True
            ):
                raise ValueError(
                    "The selected-head sensitivity entry must reuse the authorized primary artifact."
                )
            if declared_head != dataset_certificate["selected_head"] and (
                audit["evaluation_role"]
                != "post_selection_sensitivity_no_selection_claim"
                or audit["publication_primary"] is not False
            ):
                raise ValueError("A non-selected test head is not labeled as sensitivity-only.")
            aligned = predictions.sort_values("source_id", kind="stable").reset_index(drop=True)
            primary_aligned = primary_predictions_by_cell[cell_id]
            if (
                not aligned["source_id"].equals(primary_aligned["source_id"])
                or not aligned["true_label_index"].astype(int).equals(
                    primary_aligned["true_label_index"].astype(int)
                )
                or payload["class_names"]
                != next(
                    item["class_names"]
                    for item in dataset_certificate["evidence"]
                    if item["cell_id"] == cell_id
                )
            ):
                raise ValueError(
                    f"Sensitivity artifact changes source universe, labels, or class order: "
                    f"{cell_id}/{declared_head}."
                )
            y_true = predictions["true_label_index"].astype(int)
            y_pred = predictions["predicted_label_index"].astype(int)
            class_count = len(payload["class_names"])
            macro_f1 = precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=list(range(class_count)),
                average="macro",
                zero_division=0,
            )[2]
            sensitivity_row = {
                    "head": declared_head,
                    "accuracy": float((y_true == y_pred).mean()),
                    "macro_f1": float(macro_f1),
                    "artifact_path": str(artifact_path.resolve()),
                    "artifact_sha256": audit["artifact_sha256"],
                    "evaluation_role": audit["evaluation_role"],
                    "prediction_csv_sha256": audit["csv_sha256"],
                    "prediction_npz_sha256": audit["npz_sha256"],
                }
            grouped_sensitivity[cell_id].append(sensitivity_row)
            test_all_head_sensitivity_rows.append(
                {"cell_id": cell_id, **sensitivity_row}
            )
            class_names = list(payload["class_names"])
            counts = pd.crosstab(
                pd.Categorical(y_true, categories=range(class_count)),
                pd.Categorical(y_pred, categories=range(class_count)),
                dropna=False,
            )
            for true_index, true_name in enumerate(class_names):
                for predicted_index, predicted_name in enumerate(class_names):
                    confusion_matrix_test_long.append(
                        {
                            "cell_id": cell_id,
                            "head": declared_head,
                            "evaluation_role": audit["evaluation_role"],
                            "true_class_index": true_index,
                            "true_class_name": true_name,
                            "predicted_class_index": predicted_index,
                            "predicted_class_name": predicted_name,
                            "count": int(counts.iloc[true_index, predicted_index]),
                        }
                    )
        for cell_id, rows in sorted(grouped_sensitivity.items()):
            rows.sort(key=lambda item: item["head"])
            accuracies = [float(item["accuracy"]) for item in rows]
            macro_f1_values = [float(item["macro_f1"]) for item in rows]
            maximum_test_accuracy = max(accuracies)
            maximum_test_macro_f1 = max(macro_f1_values)
            test_all_head_sensitivity.append(
                {
                    "cell_id": cell_id,
                    "head_count": len(rows),
                    "analysis_role": "post_selection_sensitivity_no_selection_claim",
                    "must_not_be_used_for_head_or_cell_selection": True,
                    "test_accuracy_all_head_mean": fmean(accuracies),
                    "test_accuracy_all_head_sample_sd": stdev(accuracies),
                    "test_macro_f1_all_head_mean": fmean(macro_f1_values),
                    "test_macro_f1_all_head_sample_sd": stdev(macro_f1_values),
                    "test_accuracy_best_heads": sorted(
                        item["head"]
                        for item in rows
                        if float(item["accuracy"]) == maximum_test_accuracy
                    ),
                    "test_macro_f1_best_heads": sorted(
                        item["head"]
                        for item in rows
                        if float(item["macro_f1"]) == maximum_test_macro_f1
                    ),
                    "heads": rows,
                }
            )

    return {
        "schema_version": 2,
        "protocol_revision": CLASSIFIER_PROTOCOL_REVISION,
        "classifier_code_fingerprint": classifier_code_fingerprint(),
        "aggregation_code_sha256": sha256_file(Path(__file__).resolve()),
        "selection_path": str(selection_path),
        "selection_sha256": sha256_file(selection_path),
        "selection_certificate_payload_sha256": certificate["certificate_payload_sha256"],
        "selection_uses_test_metrics": False,
        "dataset_id": dataset_id,
        "campaign_id": dataset_certificate["campaign_id"],
        "selected_head": dataset_certificate["selected_head"],
        "cell_metrics": sorted(cell_rows, key=lambda item: item["cell_id"]),
        "per_class_metrics": sorted(
            per_class_rows, key=lambda item: (item["cell_id"], item["class_index"])
        ),
        "validation_all_head_summary": validation_all_head_summary(dataset_certificate),
        "test_accuracy_best_cells_with_ties": sorted(
            row["cell_id"] for row in cell_rows if row["accuracy"] == maximum_accuracy
        ),
        "test_macro_f1_best_cells_with_ties": sorted(
            row["cell_id"] for row in cell_rows if row["macro_f1"] == maximum_macro_f1
        ),
        "paired_mcnemar_bh_families": sorted(
            paired_families, key=lambda item: item["family_id"]
        ),
        "test_all_head_post_selection_sensitivity": test_all_head_sensitivity,
        "test_all_head_post_selection_sensitivity_rows": sorted(
            test_all_head_sensitivity_rows,
            key=lambda item: (item["cell_id"], item["head"]),
        ),
        "confusion_matrix_test_long": sorted(
            confusion_matrix_test_long,
            key=lambda item: (
                item["cell_id"],
                item["head"],
                item["true_class_index"],
                item["predicted_class_index"],
            ),
        ),
        "artifact_audit": sorted(artifact_audit, key=lambda item: item["cell_id"]),
    }


def write_atomic_text(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.write(contents)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_outputs(payload: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cell_frame = pd.DataFrame(payload["cell_metrics"])
    class_frame = pd.DataFrame(payload["per_class_metrics"])
    paired_frame = pd.DataFrame(
        [
            {"family_id": family["family_id"], **row}
            for family in payload["paired_mcnemar_bh_families"]
            for row in family["comparisons"]
        ]
    )
    validation_frame = pd.DataFrame(payload["validation_all_head_summary"])
    sensitivity_frame = pd.DataFrame(
        payload["test_all_head_post_selection_sensitivity_rows"]
    )
    confusion_frame = pd.DataFrame(payload["confusion_matrix_test_long"])
    write_atomic_text(
        output_dir / "authorized_results.json",
        json.dumps(payload, indent=2, ensure_ascii=True),
    )
    for name, frame in (
        ("cell_metrics.csv", cell_frame),
        ("per_class_metrics.csv", class_frame),
        ("paired_mcnemar_bh.csv", paired_frame),
        ("validation_all_head_summary.csv", validation_frame),
        ("test_all_head_post_selection_sensitivity.csv", sensitivity_frame),
        ("confusion_matrix_test_long.csv", confusion_frame),
    ):
        write_atomic_text(output_dir / name, frame.to_csv(index=False))
    latex = "\n\n".join(
        (
            "% Generated only from globally selected, authorized v4 test artifacts.",
            cell_frame.to_latex(index=False, float_format=lambda value: f"{value:.4f}"),
            class_frame.to_latex(index=False, float_format=lambda value: f"{value:.4f}"),
            paired_frame.to_latex(index=False, float_format=lambda value: f"{value:.4g}"),
            sensitivity_frame.to_latex(index=False, float_format=lambda value: f"{value:.4f}"),
            confusion_frame.loc[
                confusion_frame["evaluation_role"] == "primary_selected_head"
            ].to_latex(index=False),
        )
    )
    write_atomic_text(output_dir / "authorized_results_tables.tex", latex)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--artifact", action="append", type=parse_artifact, required=True)
    parser.add_argument("--paired-plan", action="append", required=True)
    parser.add_argument(
        "--sensitivity-artifact",
        action="append",
        type=parse_sensitivity_artifact,
        required=True,
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    payload = aggregate(
        Path(args.selection),
        args.dataset_id,
        args.artifact,
        [Path(path) for path in args.paired_plan],
        args.sensitivity_artifact,
    )
    write_outputs(payload, Path(args.output_dir).expanduser().resolve())
    print(json.dumps(payload, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
