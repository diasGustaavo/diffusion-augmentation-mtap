"""Bounded recovery around the unchanged frozen seed-study supervisor.

Only recognized CUDA context/device failures may trigger a retry. Disk reserve
stops wait for actual space; protocol/data failures and user pauses never retry.
"""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from seed_robustness_protocol import CONTROL, read, sha, validate_plan
from scripts.run_publication_jobs import atomic_json

PYTHON = '/home/guga/masters/.venv_tf/bin/python'
CUDA_ERRORS = ('CUDA_ERROR_UNKNOWN', 'CUDA_ERROR_CONTEXT_IS_DESTROYED',
               'CUDA_ERROR_DEVICE_UNAVAILABLE', 'CUDA_ERROR_NOT_INITIALIZED')
RETRY_LIMIT = 3


def retryable(status, attempt_log):
    if status.get('status') != 'failed' or status.get('returncode') != 1:
        return False
    if any(marker in attempt_log for marker in ('ValueError:', 'Frozen code changed',
                                               'Corrupt completed', 'fingerprint mismatch')):
        return False
    return any(marker in attempt_log for marker in CUDA_ERRORS)


def tail_since(path, offset=0):
    path = Path(path)
    if not path.is_file():
        return ''
    with path.open('rb') as handle:
        handle.seek(max(offset, path.stat().st_size - 64000))
        return handle.read().decode(errors='replace')


def enough_space():
    # Small hysteresis after a disk pause, above the frozen 12/10 GiB stop limits.
    return all(Path(volume).is_mount() and shutil.disk_usage(volume).free >= reserve * 1024**3
               for volume, reserve in (('/mnt/a', 13), ('/mnt/c', 11)))


def supervise():
    plan_path = CONTROL / 'plan.json'
    plan = read(plan_path)
    validate_plan(plan_path, plan)
    policy = read(CONTROL / 'recovery_policy.json')
    if (policy['scientific_changes'] is not False or policy['plan_sha256'] != sha(plan_path)
            or policy['recovery_code_sha256'] != sha(__file__) or policy['retry_limit'] != RETRY_LIMIT):
        raise ValueError('Recovery policy fingerprint changed')
    state_path = CONTROL / 'recovery_state.json'
    prior = read(state_path) if state_path.exists() else {}
    retries = prior.get('retries_by_fold', {})
    stopped = False
    child = None

    def stop(signum, frame):
        nonlocal stopped
        stopped = True
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    def record(status, **details):
        atomic_json(state_path, {'status': status, 'retries_by_fold': retries,
                                'updated_at': time.time(), **details})

    while not stopped:
        status_path = CONTROL / 'status.json'
        status = read(status_path) if status_path.exists() else {}
        if status.get('status') == 'completed':
            record('completed')
            return
        if status.get('status') == 'blocked_low_disk':
            while not stopped and not enough_space():
                record('waiting_for_disk', free_gib={v: round(shutil.disk_usage(v).free / 1024**3, 2)
                                                      for v in ('/mnt/a', '/mnt/c')})
                time.sleep(30)
            if stopped:
                break
        offsets = {str(path): path.stat().st_size for path in (CONTROL / 'logs').glob('*.log')}
        started = time.time()
        with (CONTROL / 'supervisor.log').open('a') as log:
            child = subprocess.Popen([PYTHON, str(ROOT / 'scripts/run_seed_robustness.py')],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            record('supervising', supervisor_pid=child.pid)
            while child.poll() is None and not stopped:
                time.sleep(5)
            if stopped:
                child.terminate()
                try:
                    child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                break
        status = read(status_path) if status_path.exists() else {}
        if status.get('updated_at', 0) < started:
            record('stopped_stale_status', returncode=child.returncode)
            return
        if child.returncode == 0:
            record('completed' if status.get('status') == 'completed' else 'paused')
            return
        if status.get('status') == 'blocked_low_disk':
            continue
        log_path = status.get('log')
        new_log = tail_since(log_path, offsets.get(log_path, 0)) if log_path else ''
        key = f"{status.get('job')}__fold{status.get('fold')}"
        if not retryable(status, new_log) or retries.get(key, 0) >= RETRY_LIMIT:
            record('stopped_requires_diagnosis', failure=status)
            return
        retries[key] = retries.get(key, 0) + 1
        record('cuda_retry_pending', job=status.get('job'), fold=status.get('fold'),
               attempt=retries[key], previous_failure=status)
        print(f'[recovery] CUDA failure; retry {retries[key]}/{RETRY_LIMIT}: {key}', flush=True)
        # New process, fresh CUDA context, same seed; completed folds stay verified.
        for _ in range(6):
            if stopped:
                break
            time.sleep(5)
    record('paused')


if __name__ == '__main__':
    with (CONTROL / '.recovery.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise()
