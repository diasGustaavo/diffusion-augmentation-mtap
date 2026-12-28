#!/usr/bin/env python3
"""Run a frozen publication job list sequentially with restart-safe status."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, indent=2, ensure_ascii=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def command_value(command: list[str], flag: str) -> str:
    positions = [index for index, value in enumerate(command) if value == flag]
    if len(positions) != 1 or positions[0] + 1 >= len(command):
        raise ValueError(f"Frozen job command must contain exactly one {flag} value.")
    return command[positions[0] + 1]


def job_identity(job: dict[str, Any]) -> str:
    payload = {
        "dataset_id": job.get("dataset_id"),
        "cell_id": job.get("cell_id"),
        "head": job.get("head"),
        "role": job.get("role"),
        "command": job.get("command"),
    }
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def completed_artifact(job: dict[str, Any]) -> Path | None:
    command = job.get("command")
    if not isinstance(command, list) or not all(isinstance(value, str) for value in command):
        raise ValueError("Every frozen job command must be a list of strings.")
    output_dir = Path(command_value(command, "--output-dir")).expanduser().resolve()
    evaluating_test = "--evaluate-test" in command
    artifact_path = output_dir / (
        "artifacts_summary_test.json" if evaluating_test else "artifacts_summary.json"
    )
    if not artifact_path.is_file():
        return None
    try:
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    metric_key = "test_metrics" if evaluating_test else "validation_metrics"
    if (
        artifact.get("interrupted") is not False
        or artifact.get(metric_key, {}).get("available") is not True
        or str(artifact.get("variant_name")) != str(job.get("head"))
        or Path(str(artifact.get("output_dir", ""))).expanduser().resolve() != output_dir
    ):
        return None
    if not evaluating_test and artifact.get("test_metrics", {}).get("available") is not False:
        return None
    return artifact_path


def load_jobs(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    jobs = payload.get("jobs")
    if (
        not isinstance(jobs, list)
        or payload.get("job_count") != len(jobs)
        or not jobs
    ):
        raise ValueError(f"Malformed or empty frozen job list: {path}")
    identities = [job_identity(job) for job in jobs]
    if len(identities) != len(set(identities)):
        raise ValueError("Frozen job list contains duplicate job identities.")
    return jobs


def tensorflow_gpu_environment(executable: Path) -> dict[str, str]:
    """Build an environment that exposes WSL and pip-installed CUDA libraries."""
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    candidates: list[Path] = []
    wsl_driver = Path("/usr/lib/wsl/lib")
    if wsl_driver.is_dir():
        candidates.append(wsl_driver)
    venv_root = executable.parent.parent
    for site_packages in sorted((venv_root / "lib").glob("python*/site-packages")):
        nvidia_root = site_packages / "nvidia"
        if not nvidia_root.is_dir():
            continue
        candidates.extend(
            sorted(path for path in nvidia_root.glob("*/lib") if path.is_dir())
        )
    inherited = environment.get("LD_LIBRARY_PATH", "")
    library_paths = [str(path.resolve()) for path in candidates]
    if inherited:
        library_paths.extend(value for value in inherited.split(":") if value)
    environment["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(library_paths))
    return environment


def frozen_executable_path(value: str, working_directory: Path) -> Path:
    """Return an absolute launcher path without dereferencing venv symlinks."""
    executable = Path(value).expanduser()
    if not executable.is_absolute():
        executable = working_directory / executable
    return executable.absolute()


def available_bytes(path: Path) -> int:
    """Return free bytes for the filesystem containing ``path``."""
    return int(shutil.disk_usage(path).free)


def existing_storage_path(path: Path) -> Path:
    """Return ``path`` or its nearest existing ancestor for disk-usage checks."""
    candidate = path.expanduser().absolute()
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            raise FileNotFoundError(f"No existing ancestor for output path: {path}")
        candidate = parent
    return candidate


def require_tensorflow_gpu(
    executable: Path, environment: dict[str, str], working_directory: Path
) -> None:
    """Fail before the campaign if TensorFlow cannot really execute on a GPU."""
    program = (
        "import tensorflow as tf; "
        "g=tf.config.list_physical_devices('GPU'); "
        "assert g, 'TensorFlow did not detect a GPU'; "
        "x=tf.ones((64,64)); y=tf.linalg.matmul(x,x); "
        "assert '/device:GPU:' in y.device, 'TensorFlow operation did not run on GPU'; "
        "print('GPU preflight OK:', g[0].name, y.device)"
    )
    completed = subprocess.run(
        [str(executable), "-c", program],
        cwd=str(working_directory),
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "TensorFlow GPU preflight failed; refusing to start a CPU-only campaign.\n"
            + completed.stdout
        )
    print(completed.stdout.strip().splitlines()[-1], flush=True)


def run_jobs(
    jobs_path: Path,
    status_path: Path,
    logs_dir: Path,
    max_jobs: int | None = None,
    disk_guard_path: Path | None = None,
    minimum_free_gib: float = 0.0,
    minimum_output_free_gib: float = 0.0,
    wait_for_disk_space: bool = False,
    disk_retry_seconds: float = 60.0,
    resume_margin_gib: float = 5.0,
) -> dict[str, Any]:
    jobs_path = jobs_path.expanduser().resolve()
    status_path = status_path.expanduser().resolve()
    logs_dir = logs_dir.expanduser().resolve()
    jobs = load_jobs(jobs_path)
    logs_dir.mkdir(parents=True, exist_ok=True)
    completed = 0
    skipped = 0
    launched = 0
    checked_executables: set[Path] = set()
    working_directory = Path(__file__).resolve().parent.parent
    guarded_path = disk_guard_path.expanduser().resolve() if disk_guard_path else None
    minimum_free_bytes = int(minimum_free_gib * 1024**3)
    minimum_output_free_bytes = int(minimum_output_free_gib * 1024**3)
    resume_margin_bytes = int(resume_margin_gib * 1024**3)
    for index, job in enumerate(jobs, start=1):
        identity = job_identity(job)
        artifact_path = completed_artifact(job)
        if artifact_path is not None:
            completed += 1
            skipped += 1
            continue
        if max_jobs is not None and launched >= max_jobs:
            break
        command = job["command"]
        if guarded_path is not None:
            free_bytes = available_bytes(guarded_path)
            if free_bytes < minimum_free_bytes:
                if wait_for_disk_space:
                    resume_bytes = minimum_free_bytes + resume_margin_bytes
                    while free_bytes < resume_bytes:
                        atomic_json(status_path, {
                            "schema_version": 1,
                            "status": "waiting_low_disk_space",
                            "updated_at": utc_now(),
                            "jobs_path": str(jobs_path),
                            "job_count": len(jobs),
                            "completed_jobs": completed,
                            "pending_jobs": len(jobs) - completed,
                            "next_index": index,
                            "disk_guard_path": str(guarded_path),
                            "available_bytes": free_bytes,
                            "minimum_free_bytes": minimum_free_bytes,
                            "resume_free_bytes": resume_bytes,
                        })
                        print(f"[disk-guard] Waiting for {resume_bytes / 1024**3:.2f} GiB "
                              f"at {guarded_path}; currently {free_bytes / 1024**3:.2f} GiB.", flush=True)
                        time.sleep(disk_retry_seconds)
                        free_bytes = available_bytes(guarded_path)
                    print(f"[disk-guard] Space recovered; resuming job {index}.", flush=True)
                else:
                    result = {
                        "schema_version": 1,
                        "status": "stopped_low_disk_space",
                        "updated_at": utc_now(),
                        "jobs_path": str(jobs_path),
                        "job_count": len(jobs),
                        "completed_jobs": completed,
                        "pending_jobs": len(jobs) - completed,
                        "next_index": index,
                        "disk_guard_path": str(guarded_path),
                        "available_bytes": free_bytes,
                        "minimum_free_bytes": minimum_free_bytes,
                    }
                    atomic_json(status_path, result)
                    print(
                        f"[disk-guard] Refusing job {index}: {free_bytes / 1024**3:.2f} GiB "
                        f"free at {guarded_path}; minimum is {minimum_free_gib:.2f} GiB.",
                        flush=True,
                    )
                    return result
        if minimum_output_free_bytes > 0:
            output_dir = Path(command_value(command, "--output-dir")).expanduser().absolute()
            output_storage_path = existing_storage_path(output_dir)
            free_bytes = available_bytes(output_storage_path)
            if free_bytes < minimum_output_free_bytes:
                if wait_for_disk_space:
                    resume_bytes = minimum_output_free_bytes + resume_margin_bytes
                    while free_bytes < resume_bytes:
                        atomic_json(status_path, {
                            "schema_version": 1,
                            "status": "waiting_low_output_disk_space",
                            "updated_at": utc_now(),
                            "jobs_path": str(jobs_path),
                            "job_count": len(jobs),
                            "completed_jobs": completed,
                            "pending_jobs": len(jobs) - completed,
                            "next_index": index,
                            "output_dir": str(output_dir),
                            "disk_guard_path": str(output_storage_path),
                            "disk_guard_mode": "job_output_filesystem",
                            "available_bytes": free_bytes,
                            "minimum_free_bytes": minimum_output_free_bytes,
                            "resume_free_bytes": resume_bytes,
                        })
                        print(f"[output-disk-guard] Waiting for {resume_bytes / 1024**3:.2f} "
                              f"GiB at {output_storage_path}; currently "
                              f"{free_bytes / 1024**3:.2f} GiB.", flush=True)
                        time.sleep(disk_retry_seconds)
                        free_bytes = available_bytes(output_storage_path)
                    print(f"[output-disk-guard] Space recovered; resuming job {index}.", flush=True)
                else:
                    result = {
                        "schema_version": 1,
                        "status": "stopped_low_output_disk_space",
                        "updated_at": utc_now(),
                        "jobs_path": str(jobs_path),
                        "job_count": len(jobs),
                        "completed_jobs": completed,
                        "pending_jobs": len(jobs) - completed,
                        "next_index": index,
                        "output_dir": str(output_dir),
                        "disk_guard_path": str(output_storage_path),
                        "disk_guard_mode": "job_output_filesystem",
                        "available_bytes": free_bytes,
                        "minimum_free_bytes": minimum_output_free_bytes,
                    }
                    atomic_json(status_path, result)
                    print(
                        f"[output-disk-guard] Refusing job {index}: "
                        f"{free_bytes / 1024**3:.2f} GiB free on the filesystem for "
                        f"{output_dir}; minimum is {minimum_output_free_gib:.2f} GiB.",
                        flush=True,
                    )
                    return result
        # Keep the frozen virtual-environment launcher path intact.  Calling
        # ``resolve()`` here follows ``venv/bin/python -> /usr/bin/python3``
        # and makes the GPU preflight run outside the virtual environment.
        executable = frozen_executable_path(command[0], working_directory)
        if not executable.is_file():
            raise FileNotFoundError(f"Frozen Python executable is missing: {executable}")
        environment = tensorflow_gpu_environment(executable)
        if executable not in checked_executables:
            require_tensorflow_gpu(executable, environment, working_directory)
            checked_executables.add(executable)
        log_path = logs_dir / (
            f"{index:03d}_{job['dataset_id']}__{job['cell_id']}__{job['head']}__{identity[:12]}.log"
        )
        state = {
            "schema_version": 1,
            "status": "running",
            "updated_at": utc_now(),
            "jobs_path": str(jobs_path),
            "job_count": len(jobs),
            "current_index": index,
            "current_identity": identity,
            "current_job": job,
            "current_log": str(log_path),
            "completed_before_current_run": completed,
        }
        atomic_json(status_path, state)
        print(
            f"[job {index}/{len(jobs)}] {job['dataset_id']} {job['cell_id']} {job['head']}",
            flush=True,
        )
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n=== launch {utc_now()} identity={identity} ===\n")
            log.flush()
            return_code = subprocess.run(
                command,
                cwd=str(working_directory),
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
        launched += 1
        if return_code != 0 or completed_artifact(job) is None:
            state.update(
                {
                    "status": "failed",
                    "updated_at": utc_now(),
                    "return_code": return_code,
                }
            )
            atomic_json(status_path, state)
            raise SystemExit(return_code or 1)
        completed += 1
        atomic_json(
            status_path,
            {
                **state,
                "status": "job_completed",
                "updated_at": utc_now(),
                "return_code": 0,
                "completed_jobs": completed,
            },
        )

    pending = len(jobs) - completed
    final_status = "completed" if pending == 0 else "stopped_at_requested_limit"
    result = {
        "schema_version": 1,
        "status": final_status,
        "updated_at": utc_now(),
        "jobs_path": str(jobs_path),
        "job_count": len(jobs),
        "completed_jobs": completed,
        "pending_jobs": pending,
        "launched_this_run": launched,
        "already_complete_skipped": skipped,
    }
    atomic_json(status_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--status", required=True)
    parser.add_argument("--logs-dir", required=True)
    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--disk-guard-path", default="")
    parser.add_argument("--minimum-free-gib", type=float, default=0.0)
    parser.add_argument("--minimum-output-free-gib", type=float, default=0.0)
    parser.add_argument("--wait-for-disk-space", action="store_true")
    parser.add_argument("--disk-retry-seconds", type=float, default=60.0)
    parser.add_argument("--resume-margin-gib", type=float, default=5.0)
    args = parser.parse_args()
    if args.max_jobs is not None and args.max_jobs < 1:
        raise ValueError("--max-jobs must be at least 1 when supplied.")
    if args.minimum_free_gib < 0:
        raise ValueError("--minimum-free-gib cannot be negative.")
    if args.minimum_output_free_gib < 0:
        raise ValueError("--minimum-output-free-gib cannot be negative.")
    if args.disk_retry_seconds <= 0:
        raise ValueError("--disk-retry-seconds must be positive.")
    if args.resume_margin_gib < 0:
        raise ValueError("--resume-margin-gib cannot be negative.")
    if bool(args.disk_guard_path) != (args.minimum_free_gib > 0):
        raise ValueError(
            "--disk-guard-path and a positive --minimum-free-gib must be supplied together."
        )
    print(
        json.dumps(
            run_jobs(
                Path(args.jobs),
                Path(args.status),
                Path(args.logs_dir),
                args.max_jobs,
                Path(args.disk_guard_path) if args.disk_guard_path else None,
                args.minimum_free_gib,
                args.minimum_output_free_gib,
                args.wait_for_disk_space,
                args.disk_retry_seconds,
                args.resume_margin_gib,
            ),
            indent=2,
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
