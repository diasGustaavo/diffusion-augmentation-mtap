"""Supervise the MTAP R2 revision queue: one process per fold, resumable, retrying."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from revision_protocol import CONTROL, OUTPUT, completed_fold, fingerprint, prepare, read, sha, validate_plan
from scripts.run_publication_jobs import atomic_json, tensorflow_gpu_environment

PYTHON = Path('/home/guga/masters/.venv_tf/bin/python')
RESERVES_GIB = ((Path('/mnt/a'), 8), (Path('/mnt/c'), 10))
MAX_ATTEMPTS = 3


def disk_problems():
    return {str(volume): round(shutil.disk_usage(volume).free / 1024**3, 2)
            for volume, reserve in RESERVES_GIB
            if not volume.is_mount() or shutil.disk_usage(volume).free < reserve * 1024**3}


def completed_job(plan_path, job):
    path = Path(job['output_dir']) / 'job_state.json'
    if not path.exists():
        return False
    state = read(path)
    if state.get('fingerprint') != fingerprint(plan_path, job) or state.get('status') != 'completed':
        return False
    if sha(path.parent / 'predictions_val.npz') != state['predictions_sha256']:
        raise ValueError('Corrupt ensemble prediction artifact')
    return all(completed_fold(plan_path, job, fold) for fold in range(1, 6))


def execute(plan):
    plan_path = CONTROL / 'plan.json'
    validate_plan(plan_path, plan)
    status_path = CONTROL / 'status.json'
    total = len(plan['jobs'])
    stopped = False
    child = None

    def stop(signum, frame):
        nonlocal stopped
        stopped = True
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    logs = CONTROL / 'logs'
    logs.mkdir(exist_ok=True)
    OUTPUT.mkdir(exist_ok=True)
    done = 0
    for index, job in enumerate(plan['jobs'], 1):
        if stopped:
            break
        if completed_job(plan_path, job):
            done += 1
            continue
        for fold in range(1, 7):
            if stopped:
                break
            if fold <= 5 and completed_fold(plan_path, job, fold):
                continue
            attempt = 0
            while not stopped:
                attempt += 1
                while disk_problems() and not stopped:
                    atomic_json(status_path, {'status': 'paused_low_disk', 'free_gib': disk_problems(),
                        'job_index': index, 'job': job['id'], 'fold': fold, 'updated_at': time.time()})
                    time.sleep(60)
                command = [str(PYTHON), str(ROOT / 'revision_training.py'), '--plan', str(plan_path),
                           '--job-id', job['id']]
                command += ['--fold', str(fold)] if fold <= 5 else ['--aggregate']
                log_path = logs / f"{job['id']}.log"
                started = time.time()
                environment = tensorflow_gpu_environment(PYTHON)
                environment['PYTHONHASHSEED'] = str(job['training_seed'])
                environment['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
                with log_path.open('a') as handle:
                    print(f"[start] {index}/{total} {job['id']} fold={fold} attempt={attempt}", flush=True)
                    child = subprocess.Popen(command, cwd=ROOT, env=environment,
                                             stdout=handle, stderr=subprocess.STDOUT)
                    failure = None
                    while child.poll() is None:
                        atomic_json(status_path, {'status': 'running' if fold <= 5 else 'aggregating',
                            'job_index': index, 'total_jobs': total, 'completed_jobs': done,
                            'job': job['id'], 'fold': fold, 'attempt': attempt, 'pid': child.pid,
                            'supervisor_pid': os.getpid(), 'log': str(log_path), 'updated_at': time.time()})
                        if time.time() - max(started, log_path.stat().st_mtime) > 1800:
                            failure = 'stalled_no_log_30min'
                        if stopped or failure:
                            child.terminate()
                            try:
                                child.wait(timeout=45)
                            except subprocess.TimeoutExpired:
                                child.kill()
                                child.wait()
                            break
                        time.sleep(10)
                if stopped:
                    break
                ok = not failure and child.returncode == 0 and (
                    fold == 6 or completed_fold(plan_path, job, fold))
                if ok:
                    break
                print(f"[failure] {job['id']} fold={fold} attempt={attempt} rc={child.returncode} {failure}", flush=True)
                if attempt >= MAX_ATTEMPTS:
                    atomic_json(status_path, {'status': 'failed', 'returncode': child.returncode,
                        'reason': failure, 'job_index': index, 'job': job['id'], 'fold': fold,
                        'log': str(log_path), 'updated_at': time.time()})
                    raise SystemExit(1)
                time.sleep(30)
        if not stopped:
            if not completed_job(plan_path, job):
                raise ValueError(f"Ensemble did not complete: {job['id']}")
            done += 1
    atomic_json(status_path, {'status': 'paused' if stopped else 'completed', 'completed_jobs': done,
                              'total_jobs': total, 'test_evaluation': False, 'updated_at': time.time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    plan = prepare()
    if args.prepare_only:
        groups = {}
        for job in plan['jobs']:
            groups[job['group']] = groups.get(job['group'], 0) + 1
        print(f'Frozen plan: {CONTROL / "plan.json"}; {len(plan["jobs"])} jobs; {groups}; output {OUTPUT}')
        return
    with (CONTROL / '.lock').open('a') as lock, Path('/home/guga/backbone_extension_plan/.campaign.lock').open('a') as other:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(plan)


if __name__ == '__main__':
    main()
