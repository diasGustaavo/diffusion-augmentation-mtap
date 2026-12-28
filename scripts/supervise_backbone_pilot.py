"""Persistent, bounded pilot queue. Deliberately cannot start final training."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.run_publication_jobs import atomic_json, tensorflow_gpu_environment
from lineage_cv import sha256_file

WORKSPACE = Path(__file__).resolve().parent.parent
PLAN = Path("/home/guga/backbone_extension_plan")
PYTHON = Path("/home/guga/masters/.venv_tf/bin/python")
OUTPUT = Path("/mnt/a/backbone_extension_pilot_20261001")


def jobs():
    entries = []
    for backbone in ("efficientnetv2b0", "resnet50", "vit_b16"):
        for dataset in ("generalist", "architecture"):
            entries.append((backbone, dataset, "real_only", 3, "none"))
    # Worst-case data/augmentation volume, after the real-only calibration.
    for backbone in ("resnet50", "vit_b16"):
        entries.append((backbone, "architecture", "combined_lora_10to1", 1, "traditional"))
    return [
        {
            "id": f"{model}__{dataset}__{cell}", "backbone": model,
            "dataset": dataset, "cell": cell, "epochs": epochs,
            "augmentation": augmentation, "microbatch": 4 if model == "vit_b16" else 32,
            "manifest_sha256": sha256_file(Path("/home/guga/publication_v4_cells") / dataset / cell / "lineage_manifest.json"),
        }
        for model, dataset, cell, epochs, augmentation in entries
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    PLAN.mkdir(exist_ok=True)
    frozen = {"phase": "pilot_only", "jobs": jobs(), "test_evaluation": False}
    job_file = PLAN / "pilot_jobs.json"
    if job_file.exists() and json.loads(job_file.read_text()) != frozen:
        raise ValueError("Pilot inputs changed: use a new plan directory")
    atomic_json(job_file, frozen)
    if args.prepare_only:
        print(f"Prepared {len(frozen['jobs'])} test-blind pilot jobs: {job_file}")
        return
    if not Path("/mnt/a").is_mount():
        raise RuntimeError("A: is not mounted; refusing output on WSL fallback")
    OUTPUT.mkdir(exist_ok=True)
    with (PLAN / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(frozen["jobs"])


def execute(entries):
    stop = False
    process = None

    def interrupted(signum, frame):
        nonlocal stop
        stop = True
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    for index, job in enumerate(entries):
        target = OUTPUT / job["id"]
        log_path = PLAN / f"{job['id']}.log"
        if shutil.disk_usage(OUTPUT).free < 12 * 1024**3:
            atomic_json(PLAN / "status.json", {"status": "blocked_low_disk", "job": job})
            raise SystemExit(2)
        for attempt in range(3):
            command = [str(PYTHON), str(WORKSPACE / "backbone_pilot.py"),
                       "--backbone", job["backbone"], "--dataset-root",
                       str(Path("/home/guga/publication_v4_cells") / job["dataset"] / job["cell"]),
                       "--output-dir", str(target), "--epochs", str(job["epochs"]),
                       "--microbatch", str(job["microbatch"]), "--augmentation-mode", job["augmentation"]]
            started = time.time()
            with log_path.open("a") as log:
                environment = tensorflow_gpu_environment(PYTHON)
                environment["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
                process = subprocess.Popen(command, cwd=WORKSPACE, env=environment,
                                           stdout=log, stderr=subprocess.STDOUT)
                while process.poll() is None:
                    heartbeat = target / "heartbeat.json"
                    progress = max(started, log_path.stat().st_mtime,
                                   heartbeat.stat().st_mtime if heartbeat.exists() else started)
                    state = {"status": "running", "job_index": index + 1, "total": len(entries),
                             "job": job, "attempt": attempt + 1, "pid": process.pid,
                             "updated_at": time.time(), "log": str(log_path)}
                    atomic_json(PLAN / "status.json", state)
                    if stop or time.time() - progress > 900 or shutil.disk_usage(OUTPUT).free < 10 * 1024**3:
                        process.terminate()
                        try:
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        break
                    time.sleep(5)
            if stop:
                atomic_json(PLAN / "status.json", {"status": "interrupted", "job": job})
                return
            if process.returncode == 0:
                break
            # OOM, configuration and fast failures must not cause restart loops.
            text = log_path.read_text(errors="replace")[-20000:]
            if time.time() - started < 90 or "ResourceExhaustedError" in text or attempt == 2:
                atomic_json(PLAN / "status.json", {"status": "failed", "job": job,
                            "returncode": process.returncode, "log": str(log_path)})
                raise SystemExit(1)
            time.sleep(15 * (attempt + 1))
    atomic_json(PLAN / "status.json", {"status": "completed_pilot_only", "jobs": len(entries),
                "output": str(OUTPUT), "full_campaign_started": False})


if __name__ == "__main__":
    main()
