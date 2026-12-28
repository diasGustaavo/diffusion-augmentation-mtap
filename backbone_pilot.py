"""Test-blind, restart-safe GPU pilot; never launches the full campaign.

Uses the corrected v4 source-grouped fold builder and pixel/augmentation
loader unchanged. Pilot outputs are separate and cannot count as final runs.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import time
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from backbone_models import build_classifier
import efficientnetv2b0_kfold_runner as legacy
from lineage_cv import (collect_dataset_inventory, load_lineage_manifest,
                        attach_manifest_to_inventory, build_lineage_plan,
                        persist_lineage_plan, sha256_file)


def atomic_weights(model, path: Path, fingerprint: str):
    """Weights only: no Adam slots; interrupted folds restart from epoch one."""
    size = sum(int(np.prod(v.shape)) * 4 for v in model.weights)
    if shutil.disk_usage(path.parent).free < 10 * 1024**3 + 2 * size:
        raise RuntimeError("Insufficient disk reserve for atomic checkpoint replacement")
    temporary = path.with_suffix(".tmp.h5")
    with h5py.File(temporary, "w") as handle:
        handle.attrs["fingerprint"] = fingerprint
        handle.attrs["count"] = len(model.weights)
        for index, variable in enumerate(model.weights):
            data = handle.create_dataset(str(index), data=variable.numpy())
            data.attrs["variable_path"] = variable.path
        handle.flush()
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_weights(model, path: Path, fingerprint: str):
    with h5py.File(path, "r") as handle:
        if handle.attrs["fingerprint"] != fingerprint or handle.attrs["count"] != len(model.weights):
            raise ValueError("Checkpoint identity mismatch")
        for index, variable in enumerate(model.weights):
            dataset = handle[str(index)]
            if tuple(dataset.shape) != tuple(variable.shape) or dataset.attrs["variable_path"] != variable.path:
                raise ValueError("Checkpoint variable mismatch")
        for index, variable in enumerate(model.weights):
            variable.assign(handle[str(index)][:])


class SafetyCheckpoint(tf.keras.callbacks.Callback):
    def __init__(self, output, fingerprint, parameters):
        super().__init__()
        self.output, self.fingerprint, self.parameters = output, fingerprint, parameters
        self.best, self.history = -float("inf"), []
        self.started = time.monotonic()
        self.interrupted = False

    def on_train_batch_end(self, batch, logs=None):
        if self.interrupted:
            self.model.stop_training = True
        if batch % 20 == 0:
            legacy.save_json(self.output / "heartbeat.json", {
                "batch": batch, "at": time.time(), "fingerprint": self.fingerprint,
            })
            if shutil.disk_usage(self.output).free < 10 * 1024**3:
                raise RuntimeError("Low disk space: stopping pilot")

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_started = time.monotonic()

    def on_epoch_end(self, epoch, logs=None):
        if self.interrupted:
            return
        if not all(np.isfinite(value) for value in logs.values()):
            raise RuntimeError("Non-finite training metrics")
        row = {key: float(value) for key, value in logs.items()}
        row.update(epoch=epoch + 1, seconds=time.monotonic() - self.epoch_started)
        self.history.append(row)
        if row["val_accuracy"] > self.best:
            atomic_weights(self.model, self.output / "best_weights.h5", self.fingerprint)
            self.best = row["val_accuracy"]
        legacy.save_json(self.output / "history.json", self.history)
        legacy.save_json(self.output / "state.json", {
            "status": "running", "fingerprint": self.fingerprint,
            "parameters": self.parameters, "epoch": epoch + 1,
            "partial_fold_resume_policy": "restart_fold",
        })
        print(f"[pilot] epoch={epoch + 1} seconds={row['seconds']:.1f} val_accuracy={self.best:.4f}", flush=True)


def pilot(args):
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return locked_pilot(args, output)


def locked_pilot(args, output):
    root = Path(args.dataset_root).resolve()
    manifest = root / "lineage_manifest.json"
    config = legacy.PipelineConfig(
        dataset_root=str(root), output_dir=str(output), epochs=args.epochs,
        batch_size=args.microbatch, dense_units=(), dropout_rate=0,
        dataset_num_parallel_calls=1, dataset_prefetch_buffer=1,
        augmentation_mode=args.augmentation_mode,
    )
    code_files = [Path(__file__), Path(__file__).with_name("backbone_models.py"),
                  Path(legacy.__file__), Path(__file__).with_name("lineage_cv.py")]
    parameters = {
        "phase": "pilot_not_final", "backbone": args.backbone, "head": "linear",
        "initialization": "random", "image_size": 224, "precision": "float32",
        "microbatch": args.microbatch, "effective_batch": 32, "epochs": args.epochs,
        "fold": 1, "seed": 42, "augmentation_mode": args.augmentation_mode,
        "manifest_sha256": sha256_file(manifest),
        "code_hashes": {path.name: sha256_file(path) for path in code_files},
        "dependencies": legacy.dependency_versions(),
        "test_evaluation": False, "warmup_epochs": 0,
        "gradient_accumulation_note": "last incomplete accumulation may carry across epoch boundaries",
    }
    fingerprint = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()
    previous = legacy.load_json(output / "state.json", {})
    if previous and previous.get("fingerprint") != fingerprint:
        raise ValueError("Existing pilot has a different fingerprint; choose a fresh directory")
    if previous.get("status") == "completed":
        if sha256_file(output / "best_weights.h5") != previous["checkpoint_sha256"]:
            raise ValueError("Completed checkpoint is corrupt")
        print("[resume] Verified completed pilot; no retraining", flush=True)
        return previous
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    legacy.configure_tensorflow_runtime()
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("GPU is required; refusing silent CPU fallback")
    legacy.set_global_seed(42)
    records, runs, metadata = load_lineage_manifest(manifest, root)
    records = attach_manifest_to_inventory(collect_dataset_inventory(root), records)
    classes = sorted(records[records.split == "train"].class_name.unique())
    records = legacy.add_classification_columns(records, {name: index for index, name in enumerate(classes)})
    plan = build_lineage_plan(records, runs, n_splits=5, seed=42,
                             manifest_metadata=metadata, check_real_hashes=True)
    # Persist the same audit and split identifiers as the previous campaign.
    persist_lineage_plan(plan, output)
    fold = plan.folds[0]
    train_records = records.loc[list(fold.train_positions)].reset_index(drop=True)
    val_records = records.loc[list(fold.validation_positions)].reset_index(drop=True)
    external = records[records.split == "val"].reset_index(drop=True)
    if set(train_records.source_id) & set(val_records.source_id) or set(val_records.role) != {"real"}:
        raise AssertionError("Invalid grouped fold")
    train_images, train_labels = legacy.load_images_to_numpy(train_records, 224)
    val_images, val_labels = legacy.load_images_to_numpy(val_records, 224)
    external_images, external_labels = legacy.load_images_to_numpy(external, 224)
    train_data = (
        legacy.build_numpy_image_data_generator(train_images, train_labels, config=config, training=True)
        if args.augmentation_mode == "traditional" else
        legacy.build_tf_dataset_from_arrays(train_images, train_labels, config=config, training=True)
    )
    val_data = legacy.build_tf_dataset_from_arrays(val_images, val_labels, config=config, training=False)
    model = build_classifier(args.backbone, len(classes), microbatch=args.microbatch)
    parameters["model_parameters"] = model.count_params()
    legacy.save_json(output / "parameters.json", parameters)
    checkpoint = SafetyCheckpoint(output, fingerprint, parameters)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: setattr(checkpoint, "interrupted", True))
    legacy.save_json(output / "state.json", {"status": "running", "fingerprint": fingerprint})
    callbacks = [checkpoint, tf.keras.callbacks.TerminateOnNaN(),
                 tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=50, min_delta=1e-4),
                 tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                     patience=15, min_lr=1e-6, min_delta=1e-4),
                 legacy.StopOnMinLRStagnation("val_loss", 1e-6, 1e-4, 15)]
    model.fit(train_data, validation_data=val_data, epochs=args.epochs, verbose=2, callbacks=callbacks)
    if checkpoint.interrupted:
        legacy.save_json(output / "state.json", {"status": "interrupted", "fingerprint": fingerprint})
        raise SystemExit(130)
    load_weights(model, output / "best_weights.h5", fingerprint)
    probabilities = model.predict(external_images, batch_size=args.microbatch, verbose=0)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
        raise RuntimeError("Invalid inference probabilities")
    np.savez_compressed(output / "predictions_val.npz", probabilities=probabilities, labels=external_labels,
                        source_ids=external.source_id.astype(str).to_numpy(dtype=str))
    predicted = probabilities.argmax(axis=1)
    result = {
        "status": "completed", "fingerprint": fingerprint, "parameters": parameters,
        "checkpoint_sha256": sha256_file(output / "best_weights.h5"),
        "checkpoint_bytes": (output / "best_weights.h5").stat().st_size,
        "validation_accuracy": accuracy_score(external_labels, predicted),
        "validation_macro_f1": f1_score(external_labels, predicted, average="macro", zero_division=0),
        "lineage_fingerprint": plan.fingerprint,
        "cv_interpretation": plan.audit["cv_interpretation"],
        "gpu_peak_bytes": tf.config.experimental.get_memory_info("GPU:0")["peak"],
        "elapsed_seconds": time.monotonic() - checkpoint.started,
        "test_evaluation": False,
    }
    legacy.save_json(output / "state.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("efficientnetv2b0", "resnet50", "vit_b16"), required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--microbatch", type=int, default=32)
    parser.add_argument("--augmentation-mode", choices=("none", "traditional"), default="none")
    args = parser.parse_args()
    if not 1 <= args.epochs <= 10 or args.microbatch < 1 or 32 % args.microbatch:
        parser.error("Pilot: 1–10 epochs and microbatch must divide 32")
    pilot(args)


if __name__ == "__main__":
    main()
