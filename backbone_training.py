"""Frozen-plan, source-grouped training for the fixed-head backbone campaign.

Calibration and definitive training use different plans/output directories.
No test image is loaded here. Completed folds are hash-verified and reused;
partial folds restart from seed 42 with fresh optimizer and callback states.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from backbone_models import build_classifier
from backbone_runtime_revision import validate_runtime
from backbone_pilot import SafetyCheckpoint, atomic_weights, load_weights
import efficientnetv2b0_kfold_runner as legacy
from lineage_cv import (collect_dataset_inventory, load_lineage_manifest,
                        attach_manifest_to_inventory, build_lineage_plan,
                        persist_lineage_plan, sha256_file)


def digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def atomic_predictions(path, probabilities, labels, source_ids):
    temporary = path.with_suffix(".tmp.npz")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, probabilities=probabilities, labels=labels,
                            source_ids=np.asarray(source_ids, dtype=str))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def validate_probabilities(values):
    if (values.ndim != 2 or not np.isfinite(values).all()
            or (values < 0).any() or not np.allclose(values.sum(axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid inference probabilities")


def verified_completed(output, fingerprint):
    state = legacy.load_json(output / "state.json", {})
    if state and state.get("fingerprint") != fingerprint:
        raise ValueError(f"Stale configuration at {output}; no files overwritten")
    if state.get("status") != "completed":
        return None
    required = {"best_weights.h5", "predictions_val.npz", "history.json"}
    hashes = state.get("artifact_hashes", {})
    if not required.issubset(hashes):
        raise ValueError("Incomplete artifact integrity certificate")
    for name, expected in hashes.items():
        path = output / name
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Corrupt completed artifact: {path}")
    return state


class Warmup(tf.keras.callbacks.Callback):
    def __init__(self, epochs, peak=3e-4):
        super().__init__()
        self.epochs, self.peak = epochs, peak

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.epochs:
            self.model.optimizer.learning_rate.assign(self.peak * (epoch + 1) / self.epochs)


class TrainingCheckpoint(SafetyCheckpoint):
    def on_epoch_end(self, epoch, logs=None):
        if self.interrupted:
            return
        if not all(np.isfinite(value) for value in logs.values()):
            raise RuntimeError("Non-finite training metrics")
        row = {key: float(value) for key, value in logs.items()}
        row.update(epoch=epoch + 1, seconds=time.monotonic() - self.epoch_started,
                   learning_rate=float(self.model.optimizer.learning_rate.numpy()))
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
        print(f"[training] epoch={epoch + 1} seconds={row['seconds']:.1f} best_val_accuracy={self.best:.4f}", flush=True)


def load_job(plan_path, job_id):
    plan = json.loads(plan_path.read_text())
    if plan["phase"] not in {"calibration", "definitive_training"} or plan.get("test_evaluation") is not False:
        raise ValueError("Unknown phase or test-blind gate violated")
    if sha256_file(Path(plan["source_plan_path"])) != plan["source_plan_sha256"]:
        raise ValueError("Frozen source-data plan changed")
    validate_runtime(plan_path, plan, Path(__file__).parent)
    if plan["dependencies"] != legacy.dependency_versions():
        raise ValueError("Frozen dependency versions changed")
    matches = [job for job in plan["jobs"] if job["id"] == job_id]
    if len(matches) != 1:
        raise ValueError("Job not uniquely present in frozen plan")
    job = matches[0]
    manifest = Path(job["dataset_root"]) / "lineage_manifest.json"
    if sha256_file(manifest) != job["manifest_sha256"]:
        raise ValueError("Frozen dataset manifest changed")
    return plan, job


def run(args):
    plan_path = Path(args.plan).resolve()
    plan, job = load_job(plan_path, args.job_id)
    output = Path(job["output_dir"])
    physical_volume = Path(job["physical_volume"])
    if not physical_volume.is_mount():
        raise RuntimeError(f"Required physical output volume is not mounted: {physical_volume}")
    output.mkdir(parents=True, exist_ok=True)
    if getattr(args, "fold", None) is not None:
        if not 1 <= args.fold <= job["fold_count"]:
            raise ValueError("Invalid fold worker index")
        with (output / f".fold_{args.fold}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return train_locked(plan_path, plan, job, output, only_fold=args.fold)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if getattr(args, "isolate_folds", False):
            fingerprint = digest({"plan_sha256": sha256_file(plan_path), "job": job})
            state = legacy.load_json(output / "job_state.json", {})
            if state and state.get("fingerprint") != fingerprint:
                raise ValueError("Different job fingerprint; refusing overwrite")
            lineage_fingerprint = state.get("lineage_fingerprint")
            for fold in range(1, job["fold_count"] + 1):
                if lineage_fingerprint:
                    fold_fingerprint = digest({"job": fingerprint, "fold": fold,
                                               "lineage": lineage_fingerprint})
                    if verified_completed(output / f"fold_{fold}", fold_fingerprint):
                        print(f"[resume] Verified completed fold {fold}; no retraining", flush=True)
                        continue
                command = [sys.executable, str(Path(__file__).resolve()), "--plan", str(plan_path),
                           "--job-id", job["id"], "--fold", str(fold)]
                run_fold_process(command)
                lineage_fingerprint = legacy.load_json(output / "job_state.json", {}).get("lineage_fingerprint")
        return train_locked(plan_path, plan, job, output)


def run_fold_process(command):
    """Own the worker lifetime: terminate/kill and reap it before releasing locks."""
    child = subprocess.Popen(command)
    previous = {}

    def stop_worker(signum, frame):
        child.terminate()
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        raise SystemExit(130)

    for sig in (signal.SIGTERM, signal.SIGINT):
        previous[sig] = signal.signal(sig, stop_worker)
    try:
        code = child.wait()
        if code:
            raise SystemExit(code if code > 0 else 1)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def train_locked(plan_path, frozen, job, output, only_fold=None):
    fingerprint = digest({"plan_sha256": sha256_file(plan_path), "job": job})
    state = legacy.load_json(output / "job_state.json", {})
    if state and state.get("fingerprint") != fingerprint:
        raise ValueError("Different job fingerprint; refusing overwrite")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    legacy.configure_tensorflow_runtime()
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("GPU required; no silent CPU fallback")
    legacy.save_json(output / "runtime_environment.json", legacy.runtime_environment_audit())
    root = Path(job["dataset_root"])
    records, runs, metadata = load_lineage_manifest(root / "lineage_manifest.json", root)
    records = attach_manifest_to_inventory(collect_dataset_inventory(root), records)
    classes = sorted(records[records.split == "train"].class_name.unique())
    if len(classes) != job["class_count"]:
        raise ValueError("Frozen class count changed")
    records = legacy.add_classification_columns(records, {name: index for index, name in enumerate(classes)})
    lineage = build_lineage_plan(records, runs, n_splits=5, seed=42,
                                 manifest_metadata=metadata, check_real_hashes=True)
    # Validate the original v4 condition contract as well as lineage provenance.
    legacy.validate_manifest_dataset_condition(records, runs, metadata, job["dataset"], job["cell_id"])
    old_cell = next(cell for dataset in frozen["source_plan"]["datasets"]
                    if dataset["dataset_id"] == job["dataset"]
                    for cell in dataset["cells"] if cell["cell_id"] == job["cell_id"])
    actual_condition = legacy.derive_condition_audit(records, runs, job["augmentation_mode"])
    # Bind data to v4, but do not pretend the new architecture/linear-head recipe
    # is the old seven-head EfficientNet classifier protocol.
    real_counts = {
            split: {legacy.clean_class_name(name): int(count) for name, count in
                    records[(records.split == split) & (records.role == "real")]
                    .groupby("class_name").source_id.nunique().items()}
            for split in ("train", "val", "test")}
    old_dataset = next(item for item in frozen["source_plan"]["datasets"]
                       if item["dataset_id"] == job["dataset"])
    if (Path(old_cell["dataset_root"]).resolve() != root.resolve()
            or real_counts != old_dataset["expected_real_source_counts_by_split_class"]
            or any(str(actual_condition.get(key)) != str(value)
                   for key, value in old_cell["factors"].items())):
        raise ValueError("Original data/factor/count contract changed")
    persist_lineage_plan(lineage, output)
    external = records[records.split == "val"].reset_index(drop=True)
    external_images, external_labels = legacy.load_images_to_numpy(external, 224)
    stop = {"requested": False}
    callback = None

    def interrupted(signum, frame):
        stop["requested"] = True
        if callback is not None:
            callback.interrupted = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    summaries = []
    predictions = []
    config = legacy.PipelineConfig(dataset_root=str(root), output_dir=str(output),
        batch_size=job["microbatch"], epochs=job["epochs"], dense_units=(), dropout_rate=0,
        augmentation_mode=job["augmentation_mode"], dataset_num_parallel_calls=1,
        dataset_prefetch_buffer=1)
    legacy.save_json(output / "job_state.json", {
        "status": "running", "fingerprint": fingerprint, "job": job,
        "lineage_fingerprint": lineage.fingerprint, "test_evaluation": False,
    })
    for fold in lineage.folds[:job["fold_count"]]:
        if only_fold is not None and fold.fold != only_fold:
            continue
        if stop["requested"]:
            raise SystemExit(130)
        fold_dir = output / f"fold_{fold.fold}"
        fold_dir.mkdir(exist_ok=True)
        fold_fingerprint = digest({"job": fingerprint, "fold": fold.fold, "lineage": lineage.fingerprint})
        completed = verified_completed(fold_dir, fold_fingerprint)
        if completed:
            print(f"[resume] Verified fold {fold.fold}: checkpoint, history and predictions", flush=True)
            summaries.append(completed)
            with np.load(fold_dir / "predictions_val.npz", allow_pickle=False) as saved:
                if not np.array_equal(saved["source_ids"], external.source_id.astype(str).to_numpy()):
                    raise ValueError("Saved prediction ordering changed")
                probabilities = saved["probabilities"]
                validate_probabilities(probabilities)
                predictions.append(probabilities)
            continue
        tf.keras.backend.clear_session()
        legacy.set_global_seed(42)
        train_records = records.loc[list(fold.train_positions)].reset_index(drop=True)
        internal = records.loc[list(fold.validation_positions)].reset_index(drop=True)
        if set(train_records.source_id) & set(internal.source_id) or set(internal.role) != {"real"}:
            raise ValueError("Invalid source-grouped fold")
        print(f"[training] {job['id']} fold={fold.fold}/{job['fold_count']} seed=42", flush=True)
        train_images, train_labels = legacy.load_images_to_numpy(train_records, 224)
        val_images, val_labels = legacy.load_images_to_numpy(internal, 224)
        train_data = (legacy.build_numpy_image_data_generator(train_images, train_labels, config=config, training=True)
                      if job["augmentation_mode"] == "traditional" else
                      legacy.build_tf_dataset_from_arrays(train_images, train_labels, config=config, training=True))
        val_data = legacy.build_tf_dataset_from_arrays(val_images, val_labels, config=config, training=False)
        model = build_classifier(job["backbone"], len(classes), microbatch=job["microbatch"])
        callback = TrainingCheckpoint(fold_dir, fold_fingerprint, job)
        legacy.save_json(fold_dir / "state.json", {"status": "running", "fingerprint": fold_fingerprint})
        callbacks = [Warmup(job["warmup_epochs"]), callback,
            tf.keras.callbacks.TerminateOnNaN(),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=50, min_delta=1e-4),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=15,
                                               min_lr=1e-6, min_delta=1e-4),
            legacy.StopOnMinLRStagnation("val_loss", 1e-6, 1e-4, 15)]
        model.fit(train_data, validation_data=val_data, epochs=job["epochs"], verbose=2, callbacks=callbacks)
        if callback.interrupted:
            legacy.save_json(fold_dir / "state.json", {"status": "interrupted", "fingerprint": fold_fingerprint})
            raise SystemExit(130)
        if not (fold_dir / "best_weights.h5").exists():
            raise RuntimeError("No finite checkpoint was produced")
        load_weights(model, fold_dir / "best_weights.h5", fold_fingerprint)
        probabilities = model.predict(external_images, batch_size=job["microbatch"], verbose=0)
        validate_probabilities(probabilities)
        atomic_predictions(fold_dir / "predictions_val.npz", probabilities, external_labels, external.source_id)
        predicted = probabilities.argmax(axis=1)
        summary = {"status": "completed", "fingerprint": fold_fingerprint, "fold": fold.fold,
            "validation_accuracy": accuracy_score(external_labels, predicted),
            "validation_macro_f1": f1_score(external_labels, predicted, average="macro", zero_division=0),
            "artifact_hashes": {name: sha256_file(fold_dir / name) for name in
                                ("best_weights.h5", "predictions_val.npz", "history.json")},
            "epochs_completed": len(callback.history),
            "gpu_peak_bytes": tf.config.experimental.get_memory_info("GPU:0")["peak"],
            "host_max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "test_evaluation": False}
        legacy.save_json(fold_dir / "state.json", summary)
        summaries.append(summary)
        predictions.append(probabilities)
        del model, train_data, val_data, train_images, train_labels, val_images, val_labels
        callback = None
        tf.keras.backend.clear_session()
        import gc
        gc.collect()
    if only_fold is not None:
        # Worker exits here: TensorFlow allocator, graphs and optimizer slots
        # are released by the OS before the next fold starts.
        return summaries
    if len(predictions) != job["fold_count"]:
        raise ValueError("Cannot complete an ensemble with missing folds")
    probabilities = np.mean(predictions, axis=0)
    validate_probabilities(probabilities)
    atomic_predictions(output / "predictions_val.npz", probabilities, external_labels, external.source_id)
    result = {"status": "completed", "fingerprint": fingerprint, "job": job, "folds": summaries,
        "validation_accuracy": accuracy_score(external_labels, probabilities.argmax(axis=1)),
        "validation_macro_f1": f1_score(external_labels, probabilities.argmax(axis=1), average="macro", zero_division=0),
        "ensemble_rule": "arithmetic_mean_probabilities", "classes": classes,
        "predictions_sha256": sha256_file(output / "predictions_val.npz"),
        "lineage_fingerprint": lineage.fingerprint,
        "cv_interpretation": lineage.audit["cv_interpretation"], "test_evaluation": False}
    legacy.save_json(output / "job_state.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--isolate-folds", action="store_true")
    parser.add_argument("--fold", type=int)
    run(parser.parse_args())
