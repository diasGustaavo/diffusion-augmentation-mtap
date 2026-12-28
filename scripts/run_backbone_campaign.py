"""Calibrate, freeze and supervise the new 108-cell/540-fold campaign.

Calibration compares 0/5 warm-up epochs on real-only data, one fold, 30
epochs, for all three backbones and both datasets (12 balanced jobs).
Then one warm-up recipe per backbone is selected by mean external-validation
accuracy, macro-F1 and finally fewer warm-up epochs. No test is consulted.
Definitive output uses five folds and at most 300 epochs for all 108 jobs.
Test inference remains a separate post-training step, not performed here.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.run_publication_jobs import atomic_json, tensorflow_gpu_environment
from lineage_cv import sha256_file
from backbone_runtime_revision import validate_runtime

WORKSPACE = Path(__file__).resolve().parent.parent
CONTROL = Path("/home/guga/backbone_extension_plan")
SOURCE = Path("/home/guga/publication_v4_plan/selection_plan_v4.json")
PYTHON = Path("/home/guga/masters/.venv_tf/bin/python")
MODELS = ("efficientnetv2b0", "resnet50", "vit_b16")
ROOTS = {"a": Path("/mnt/a/backbone_extension_20261001"),
         "d": Path("/mnt/d/backbone_extension_20261001"),
         "c": Path("/mnt/c/Users/ghmd1/Documents/backbone_extension_20261001")}
CODE_FILES = ("backbone_training.py", "backbone_models.py", "backbone_pilot.py",
              "efficientnetv2b0_kfold_runner.py", "experiment_protocol.py", "lineage_cv.py",
              "select_global_head.py", "lineage_manifest.schema.json",
              "scripts/run_backbone_campaign.py", "scripts/run_publication_jobs.py")


def configuration_base(phase):
    import importlib.metadata
    packages = ("tensorflow", "keras", "scikit-learn", "numpy", "scipy", "pandas",
                "pillow", "matplotlib", "seaborn", "jsonschema", "PyYAML")
    source = json.loads(SOURCE.read_text())
    return {"phase": phase, "schema_version": 1, "source_plan_path": str(SOURCE),
        "source_plan_sha256": sha256_file(SOURCE), "source_plan": source,
        "code_hashes": {name: sha256_file(WORKSPACE / name) for name in CODE_FILES},
        "dependencies": {name: importlib.metadata.version(name) for name in packages},
        "head": "linear_fixed", "initialization": "random", "image_size": 224,
        "precision": "float32", "seed": 42, "effective_batch": 32,
        "learning_rate": 3e-4, "weight_decay": 1e-4, "optimizer": "adamw",
        "early_stopping_patience": 50, "reduce_lr_patience": 15, "minimum_lr": 1e-6,
        "test_evaluation": False, "partial_fold_resume_policy": "restart_fold",
        "accumulation_note": "ViT microbatch 4; incomplete accumulation can cross epochs",
        "selection_rule": "max mean validation accuracy; max mean macro-F1; min warmup",
        "jobs": []}


def job(model, dataset, cell, warmup, phase, output):
    return {"id": f"{model}__{dataset['dataset_id']}__{Path(cell['dataset_root']).name}"
                   + (f"__warmup{warmup}" if phase == "calibration" else ""),
        "backbone": model, "dataset": dataset["dataset_id"], "cell_id": cell["cell_id"],
        "dataset_root": cell["dataset_root"], "class_count": dataset["class_count"],
        "manifest_sha256": sha256_file(Path(cell["dataset_root"]) / "lineage_manifest.json"),
        "augmentation_mode": cell["expected_config"]["augmentation_mode"],
        "warmup_epochs": warmup, "epochs": 30 if phase == "calibration" else 300,
        "fold_count": 1 if phase == "calibration" else 5,
        "microbatch": 4 if model == "vit_b16" else 32,
        "physical_volume": str(next(Path("/mnt") / drive for drive, root in ROOTS.items()
                                    if output.is_relative_to(root))), "output_dir": str(output)}


def immutable_plan(path, payload):
    if path.exists():
        existing = json.loads(path.read_text())
        # Storage measurements are momentary; all scientific/code/job settings
        # remain immutable on a restart.
        for key in payload:
            if key != "storage_budget" and existing.get(key) != payload[key]:
                raise ValueError(f"Frozen plan changed at {path}: {key}")
        return existing
    atomic_json(path, payload)
    return payload


def calibration_plan():
    payload = configuration_base("calibration")
    for model in MODELS:
        for dataset in payload["source_plan"]["datasets"]:
            cell = next(cell for cell in dataset["cells"] if cell["factors"]["strategy"] == "real_only")
            for warmup in (0, 5):
                output = ROOTS["a"] / "calibration" / model / dataset["dataset_id"] / f"warmup{warmup}"
                payload["jobs"].append(job(model, dataset, cell, warmup, "calibration", output))
    return immutable_plan(CONTROL / "calibration_plan.json", payload)


def selected_recipes(calibration):
    scores, hashes = {}, {}
    for item in calibration["jobs"]:
        result_path = Path(item["output_dir"]) / "job_state.json"
        result = verified_job_result(result_path, CONTROL / "calibration_plan.json", item)
        if result is None:
            raise ValueError("Calibration is not complete")
        scores.setdefault((item["backbone"], item["warmup_epochs"]), []).append(result)
        hashes[item["id"]] = sha256_file(result_path)
    chosen, evidence = {}, {}
    for model in MODELS:
        alternatives = []
        for warmup in (0, 5):
            results = scores[(model, warmup)]
            if len(results) != 2:
                raise ValueError("Calibration must cover both datasets equally")
            alternatives.append({"warmup_epochs": warmup,
                "mean_validation_accuracy": sum(row["validation_accuracy"] for row in results) / 2,
                "mean_validation_macro_f1": sum(row["validation_macro_f1"] for row in results) / 2})
        winner = max(alternatives, key=lambda row: (row["mean_validation_accuracy"],
                     row["mean_validation_macro_f1"], -row["warmup_epochs"]))
        chosen[model] = winner["warmup_epochs"]
        evidence[model] = alternatives
    certificate = {"selected_warmup": chosen, "alternatives": evidence,
                   "calibration_plan_sha256": sha256_file(CONTROL / "calibration_plan.json"),
                   "calibration_result_hashes": hashes, "test_evaluation": False}
    immutable_plan(CONTROL / "recipe_selection.json", certificate)
    return chosen


def definitive_plan(calibration):
    chosen = selected_recipes(calibration)
    payload = configuration_base("definitive_training")
    payload["recipe_selection_sha256"] = sha256_file(CONTROL / "recipe_selection.json")
    # Always reuse explicit, frozen disk allocations on resumption.
    existing_path = CONTROL / "definitive_plan.json"
    if existing_path.exists():
        existing = json.loads(existing_path.read_text())
        for key in ("code_hashes", "dependencies", "source_plan_sha256", "recipe_selection_sha256"):
            if existing[key] != payload[key]:
                raise ValueError(f"Definitive plan changed: {key}")
        return existing
    sizes = {"efficientnetv2b0": 23_887_424, "resnet50": 94_572_840, "vit_b16": 343_316_264}
    available = {}
    for drive in ROOTS:
        volume = Path("/mnt") / drive
        if not volume.is_mount():
            raise ValueError(f"Missing physical volume: {volume}")
        available[drive] = shutil.disk_usage(volume).free - 12 * 1024**3
    original = available.copy()
    for model in ("vit_b16", "resnet50", "efficientnetv2b0"):
        for dataset in payload["source_plan"]["datasets"]:
            if len(dataset["cells"]) != 18:
                raise ValueError("Expected exactly 18 conditions per dataset")
            for cell in dataset["cells"]:
                # Includes history/prediction/log metadata margin per job.
                cost = 5 * sizes[model] + 16 * 1024**2
                drive = max(available, key=available.get)
                if available[drive] < cost:
                    raise ValueError("Insufficient physical disk budget for the entire campaign")
                available[drive] -= cost
                output = ROOTS[drive] / "definitive" / model / dataset["dataset_id"] / Path(cell["dataset_root"]).name
                payload["jobs"].append(job(model, dataset, cell, chosen[model], "definitive_training", output))
    payload["storage_budget"] = {drive: {"usable_bytes_before": original[drive],
        "estimated_bytes_allocated": original[drive] - available[drive],
        "reserve_gib": 12} for drive in available}
    if len(payload["jobs"]) != 108:
        raise ValueError("Expected 108 configurations / 540 folds")
    return immutable_plan(existing_path, payload)


def verified_job_result(path, plan_path, item):
    if not path.exists():
        return None
    state = json.loads(path.read_text())
    expected = hashlib.sha256(json.dumps({"plan_sha256": sha256_file(plan_path), "job": item}, sort_keys=True).encode()).hexdigest()
    if state.get("fingerprint") != expected:
        raise ValueError(f"Stale job state: {path}")
    if state.get("status") != "completed":
        return None
    if state.get("test_evaluation") is not False or len(state.get("folds", [])) != item["fold_count"]:
        raise ValueError("Incomplete or test-contaminated job result")
    if sorted(fold["fold"] for fold in state["folds"]) != list(range(1, item["fold_count"] + 1)):
        raise ValueError("Fold identifiers are incomplete or duplicated")
    predictions = path.parent / "predictions_val.npz"
    if sha256_file(predictions) != state["predictions_sha256"]:
        raise ValueError("Corrupt ensemble predictions")
    for fold in state["folds"]:
        fold_dir = path.parent / f"fold_{fold['fold']}"
        if fold.get("status") != "completed" or not {
                "best_weights.h5", "predictions_val.npz", "history.json"
                }.issubset(fold.get("artifact_hashes", {})):
            raise ValueError("Fold integrity certificate is incomplete")
        for name, expected_hash in fold["artifact_hashes"].items():
            if sha256_file(fold_dir / name) != expected_hash:
                raise ValueError(f"Corrupt fold artifact at {fold_dir / name}")
    return state


def execute(plan_path, payload):
    validate_runtime(plan_path, payload, WORKSPACE)
    stopping = False
    child = None

    def interrupted(signum, frame):
        nonlocal stopping
        stopping = True
        if child and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    logs = CONTROL / "campaign_logs"
    logs.mkdir(exist_ok=True)
    for index, item in enumerate(payload["jobs"]):
        if stopping:
            raise SystemExit(130)
        target = Path(item["output_dir"])
        volume = Path(item["physical_volume"])
        if verified_job_result(target / "job_state.json", plan_path, item):
            print(f"[resume] completed {item['id']}", flush=True)
            continue
        if not volume.is_mount() or shutil.disk_usage(volume).free < 12 * 1024**3:
            atomic_json(CONTROL / "campaign_status.json", {"status": "blocked_low_disk", "job": item})
            raise SystemExit(2)
        log_path = logs / f"{payload['phase']}__{item['id']}.log"
        command = [str(PYTHON), str(WORKSPACE / "backbone_training.py"),
                   "--plan", str(plan_path), "--job-id", item["id"], "--isolate-folds"]
        for attempt in range(3):
            started = time.time()
            log_offset = log_path.stat().st_size if log_path.exists() else 0
            with log_path.open("a") as log:
                environment = tensorflow_gpu_environment(PYTHON)
                environment["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
                child = subprocess.Popen(command, cwd=WORKSPACE, env=environment,
                                         stdout=log, stderr=subprocess.STDOUT)
                while child.poll() is None:
                    progress = max([started, log_path.stat().st_mtime] +
                                   [path.stat().st_mtime for path in target.glob("fold_*/heartbeat.json")])
                    atomic_json(CONTROL / "campaign_status.json", {
                        "status": "running", "phase": payload["phase"], "job": item,
                        "job_index": index + 1, "total_jobs": len(payload["jobs"]),
                        "pid": child.pid, "attempt": attempt + 1, "updated_at": time.time(),
                        "log": str(log_path), "test_evaluation": False,
                    })
                    if stopping or time.time() - progress > 900 or shutil.disk_usage(volume).free < 10 * 1024**3:
                        child.terminate()
                        try:
                            child.wait(timeout=45)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                        break
                    time.sleep(5)
            if stopping:
                atomic_json(CONTROL / "campaign_status.json", {"status": "interrupted", "job": item})
                raise SystemExit(130)
            if child.returncode == 0 and verified_job_result(target / "job_state.json", plan_path, item):
                break
            with log_path.open("rb") as handle:
                handle.seek(log_offset)
                text = handle.read().decode(errors="replace")[-24000:]
            permanent = any(marker in text for marker in (
                "ValueError:", "Frozen code changed", "Low disk", "Invalid source-grouped fold"))
            if permanent or attempt == 2:
                atomic_json(CONTROL / "campaign_status.json", {
                    "status": "failed", "phase": payload["phase"], "job": item,
                    "returncode": child.returncode, "log": str(log_path)})
                raise SystemExit(1)
            time.sleep(15 * (attempt + 1))
    atomic_json(CONTROL / "campaign_status.json", {"status": "completed", "phase": payload["phase"],
                "total_jobs": len(payload["jobs"]), "test_evaluation": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--calibration-only", action="store_true")
    parser.add_argument("--resume-frozen", action="store_true")
    args = parser.parse_args()
    CONTROL.mkdir(exist_ok=True)
    calibration = (json.loads((CONTROL / "calibration_plan.json").read_text())
                   if args.resume_frozen else calibration_plan())
    if args.prepare_only:
        print(f"Prepared {len(calibration['jobs'])} calibration jobs; final matrix: 108 jobs / 540 folds")
        return
    with (CONTROL / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(CONTROL / "calibration_plan.json", calibration)
        if args.calibration_only:
            return
        final = (json.loads((CONTROL / "definitive_plan.json").read_text())
                 if args.resume_frozen else definitive_plan(calibration))
        if args.resume_frozen:
            if final["recipe_selection_sha256"] != sha256_file(CONTROL / "recipe_selection.json"):
                raise ValueError("Frozen recipe selection changed")
        execute(CONTROL / "definitive_plan.json", final)


if __name__ == "__main__":
    main()
