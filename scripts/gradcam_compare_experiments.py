"""Compare Grad-CAM only from v4, selected-head-authorized test artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_XLA_FLAGS", "--tf_xla_auto_jit=0 --tf_xla_enable_xla_devices=false")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from experiment_protocol import CLASSIFIER_PROTOCOL_REVISION, classifier_code_fingerprint
from select_global_head import load_selection_certificate


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_artifact(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Artifact must use LABEL=ARTIFACTS_SUMMARY_TEST_JSON.")
    label, path = value.split("=", 1)
    if not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Artifact label/path must be non-empty.")
    return label.strip(), Path(path).expanduser().resolve()


def load_authorized_artifact(label: str, artifacts_path: Path) -> dict[str, Any]:
    payload = json.loads(artifacts_path.read_text(encoding="utf-8"))
    config = payload.get("config", {})
    gate = payload.get("global_head_selection")
    gradcam = payload.get("gradcam_audit")
    if (
        payload.get("interrupted") is not False
        or config.get("protocol_revision") != CLASSIFIER_PROTOCOL_REVISION
        or payload.get("classifier_code_fingerprint") != classifier_code_fingerprint()
        or payload.get("backbone_call_mode") != "propagated_train_eval_context"
        or payload.get("classifier_lineage_safe_cv") is not True
        or payload.get("test_metrics", {}).get("available") is not True
        or not isinstance(gate, dict)
        or gate.get("authorized") is not True
        or gate.get("selection_uses_test_metrics") is not False
        or gate.get("selected_head") != payload.get("variant_name")
        or not isinstance(gradcam, dict)
        or gradcam.get("case_selection_predictions") != "five_fold_probability_mean_ensemble"
        or gradcam.get("attribution_model_scope") != "single_fold_checkpoint"
        or gradcam.get("attribution_target") != "five_fold_ensemble_predicted_class"
    ):
        raise ValueError(f"Refusing stale, unselected, or unaudited Grad-CAM artifact: {artifacts_path}")

    selection_path = Path(str(gate.get("selection_path", ""))).expanduser().resolve()
    if not selection_path.is_file() or sha256_file(selection_path) != gate.get("selection_sha256"):
        raise ValueError(f"Selection certificate is missing/hash-mismatched: {artifacts_path}")
    certificate = load_selection_certificate(selection_path)
    datasets = [item for item in certificate["datasets"] if item.get("dataset_id") == gate.get("dataset_id")]
    if len(datasets) != 1 or datasets[0].get("selected_head") != payload.get("variant_name"):
        raise ValueError(f"Artifact head no longer matches its frozen selection: {artifacts_path}")

    attribution_fold = gradcam.get("attribution_fold")
    folds = [item for item in payload.get("fold_summaries", []) if item.get("fold") == attribution_fold]
    if len(folds) != 1:
        raise ValueError(f"Attribution fold is absent/ambiguous: {artifacts_path}")
    fold = folds[0]
    checkpoint_path = Path(str(fold.get("model_path", ""))).expanduser().resolve()
    state_path = checkpoint_path.parent / "fold_state.json"
    if not checkpoint_path.is_file() or not state_path.is_file():
        raise ValueError(f"Attribution checkpoint/state is missing: {artifacts_path}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    expected_checkpoint_hash = fold.get("checkpoint_sha256")
    if (
        sha256_file(checkpoint_path) != expected_checkpoint_hash
        or expected_checkpoint_hash != gradcam.get("attribution_checkpoint_sha256")
        or state.get("status") != "completed"
        or state.get("run_fingerprint") != payload.get("run_fingerprint")
        or state.get("summary", {}).get("checkpoint_sha256") != expected_checkpoint_hash
    ):
        raise ValueError(f"Attribution checkpoint/state/run fingerprint disagree: {artifacts_path}")

    prediction_audit = payload.get("saved_files", {}).get("test_predictions")
    if not isinstance(prediction_audit, dict):
        raise ValueError(f"Artifact lacks test prediction audit: {artifacts_path}")
    prediction_path = Path(str(prediction_audit.get("csv_path", ""))).expanduser().resolve()
    if not prediction_path.is_file() or sha256_file(prediction_path) != prediction_audit.get("csv_sha256"):
        raise ValueError(f"Test prediction CSV is missing/hash-mismatched: {artifacts_path}")
    predictions = pd.read_csv(prediction_path)
    required = {
        "path",
        "source_id",
        "true_label_index",
        "predicted_label_index",
        "true_label",
        "predicted_label",
        "ensemble_confidence",
    }
    if required - set(predictions) or predictions["source_id"].astype(str).duplicated().any():
        raise ValueError(f"Test prediction CSV is incomplete/duplicated: {artifacts_path}")
    return {
        "label": label,
        "artifact_path": artifacts_path,
        "artifact_sha256": sha256_file(artifacts_path),
        "payload": payload,
        "selection_path": selection_path,
        "selection_sha256": gate["selection_sha256"],
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": expected_checkpoint_hash,
        "predictions": predictions.set_index("source_id", drop=False).sort_index(),
    }


def load_and_preprocess(path: Path, image_size: int) -> tuple[np.ndarray, np.ndarray]:
    image = Image.open(path).convert("RGB")
    display = np.asarray(image, dtype=np.uint8)
    resized = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    model_input = tf.keras.applications.efficientnet_v2.preprocess_input(
        np.asarray(resized, dtype=np.float32)
    )
    return display, model_input


def make_gradcam(
    model: tf.keras.Model,
    image: np.ndarray,
    target_class_index: int,
) -> np.ndarray:
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer("gradcam_target").output, model.output],
    )
    inputs = tf.convert_to_tensor(image[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(inputs, training=False)
        class_channel = predictions[:, target_class_index]
    gradients = tape.gradient(class_channel, conv_outputs)
    pooled = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * pooled, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    maximum = float(tf.reduce_max(heatmap))
    return np.zeros(heatmap.shape, dtype=np.float32) if maximum == 0 else (heatmap / maximum).numpy()


def overlay(display_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    heatmap_image = Image.fromarray(np.uint8(255 * heatmap)).resize(
        (display_image.shape[1], display_image.shape[0]), Image.Resampling.BILINEAR
    )
    colored = plt.get_cmap("jet")(np.asarray(heatmap_image, dtype=np.float32) / 255.0)[..., :3]
    return np.clip((display_image / 255.0) * (1 - alpha) + colored * alpha, 0, 1)


def main() -> None:
    raise SystemExit(
        "This cross-experiment Grad-CAM compositor is retired because it cannot preserve the "
        "canonical per-artifact case-selection audit. Use each selected-head "
        "gradcam_explainability_cases.png generated by efficientnetv2b0_kfold_runner.py "
        "(confident errors/correct predictions/lowest confidence, <=4 unique cases, alpha=0.35, "
        "best-validation fold)."
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", action="append", required=True, type=parse_artifact)
    parser.add_argument("--images", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.images <= 0:
        raise ValueError("--images must be positive.")
    labels = [label for label, _ in args.artifact]
    paths = [path for _, path in args.artifact]
    if len(set(labels)) != len(labels) or len(set(paths)) != len(paths):
        raise ValueError("Artifact labels and paths must be unique.")
    artifacts = [load_authorized_artifact(label, path) for label, path in args.artifact]
    reference = artifacts[0]
    reference_payload = reference["payload"]
    reference_predictions = reference["predictions"]
    for artifact in artifacts[1:]:
        payload = artifact["payload"]
        predictions = artifact["predictions"]
        if (
            payload.get("comparison_split_fingerprints", {}).get("external_test")
            != reference_payload.get("comparison_split_fingerprints", {}).get("external_test")
            or payload.get("class_names") != reference_payload.get("class_names")
            or not predictions.index.equals(reference_predictions.index)
            or not predictions["true_label_index"].equals(reference_predictions["true_label_index"])
        ):
            raise ValueError("Grad-CAM comparison artifacts do not share the exact test/class universe.")

    rng = random.Random(args.seed)
    source_ids = list(reference_predictions.index)
    chosen_source_ids = rng.sample(source_ids, k=min(args.images, len(source_ids)))
    loaded_models: list[tf.keras.Model] = []
    with tf.device("/CPU:0"):
        for artifact in artifacts:
            loaded_models.append(tf.keras.models.load_model(artifact["checkpoint_path"], compile=False))

    rows = len(chosen_source_ids)
    columns = 1 + len(artifacts)
    fig, axes = plt.subplots(rows, columns, figsize=(3.5 * columns, 3.7 * rows), squeeze=False)
    for row_index, source_id in enumerate(chosen_source_ids):
        reference_row = reference_predictions.loc[source_id]
        display, model_input = load_and_preprocess(
            Path(str(reference_row["path"])), int(reference_payload["config"]["image_size"])
        )
        axes[row_index, 0].imshow(display)
        axes[row_index, 0].set_title(f"Original\nReal: {reference_row['true_label']}")
        axes[row_index, 0].axis("off")
        for column_index, (artifact, model) in enumerate(zip(artifacts, loaded_models), start=1):
            prediction = artifact["predictions"].loc[source_id]
            target_index = int(prediction["predicted_label_index"])
            with tf.device("/CPU:0"):
                heatmap = make_gradcam(model, model_input, target_index)
            axes[row_index, column_index].imshow(overlay(display, heatmap))
            axes[row_index, column_index].set_title(
                f"{artifact['label']}\n{prediction['predicted_label']} "
                f"({float(prediction['ensemble_confidence']):.1%})"
            )
            axes[row_index, column_index].axis("off")
    fig.tight_layout()
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    audit = {
        "schema_version": 1,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "classifier_code_fingerprint": classifier_code_fingerprint(),
        "target_class": "each_artifact_five_fold_ensemble_prediction",
        "attribution_scope": "each_artifact_frozen_single_fold_checkpoint",
        "selected_source_ids": chosen_source_ids,
        "artifacts": [
            {
                "label": artifact["label"],
                "artifact_path": str(artifact["artifact_path"]),
                "artifact_sha256": artifact["artifact_sha256"],
                "selection_sha256": artifact["selection_sha256"],
                "checkpoint_sha256": artifact["checkpoint_sha256"],
            }
            for artifact in artifacts
        ],
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
    }
    output_path.with_suffix(output_path.suffix + ".audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
