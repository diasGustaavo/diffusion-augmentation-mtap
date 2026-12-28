"""Prepare/start/resume the 12-configuration ResNet-only supplementary study."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from resnet_extension_protocol import (CONTROL, OUTPUT, completed_fold, disk_problems,
                                      prepare, read, sha, validate_plan)
from scripts.run_seed_robustness import completed_job
from scripts.supervise_seed_recovery import retryable, tail_since
from scripts.run_publication_jobs import atomic_json, tensorflow_gpu_environment

PYTHON = Path('/home/guga/masters/.venv_tf/bin/python')


def summarize(plan):
    rows = []
    for job in plan['jobs']:
        result = read(Path(job['output_dir']) / 'job_state.json')
        rows.append({'dataset': job['dataset'], 'cell_id': job['cell_id'],
            'backbone': 'resnet50', 'head': job['head'], 'seed': job['training_seed'],
            'accuracy': result['validation_accuracy'], 'macro_f1': result['validation_macro_f1']})
    gains = []
    for dataset in ('architecture', 'generalist'):
        for contrast in plan['analysis']['contrasts']:
            left, right = contrast.split(' - ')
            a = next(row for row in rows if row['cell_id'] == f'{dataset}__{left}')
            b = next(row for row in rows if row['cell_id'] == f'{dataset}__{right}')
            gains.append({'dataset': dataset, 'contrast': contrast,
                          **{metric: a[metric] - b[metric] for metric in ('accuracy', 'macro_f1')}})
    atomic_json(CONTROL / 'validation_summary.json', {'rows': rows, 'within_resnet_gains': gains,
        'interpretation': plan['analysis'], 'test_evaluation': False})


def execute(plan):
    plan_path = CONTROL / 'plan.json'
    validate_plan(plan_path, plan)
    status_path = CONTROL / 'status.json'
    retry_path = CONTROL / 'retries.json'
    retries = read(retry_path) if retry_path.exists() else {}
    stopped = False
    child = None

    def stop(signum, frame):
        nonlocal stopped
        stopped = True
        if child is not None and child.poll() is None:
            child.terminate()

    def record(status, **details):
        atomic_json(status_path, {'status': status, 'total_jobs': len(plan['jobs']),
            'total_folds': len(plan['jobs']) * 5, 'supervisor_pid': os.getpid(),
            'updated_at': time.time(), 'test_evaluation': False, **details})

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    (CONTROL / 'logs').mkdir(exist_ok=True)
    OUTPUT.mkdir(exist_ok=True)
    for index, job in enumerate(plan['jobs'], 1):
        if stopped:
            break
        record('checking_completed_results', job_index=index, job=job['id'])
        if completed_job(plan_path, job):
            print(f"[resume] verified complete {job['id']}", flush=True)
            continue
        for fold in range(1, 7):
            if stopped:
                break
            if fold <= 5 and completed_fold(plan_path, job, fold):
                print(f"[resume] verified complete {job['id']} fold={fold}", flush=True)
                continue
            key = f"{job['id']}__fold{fold}"
            command = [str(PYTHON), str(ROOT / 'resnet_extension_training.py'),
                       '--plan', str(plan_path), '--job-id', job['id']]
            command += ['--fold', str(fold)] if fold <= 5 else ['--aggregate']
            log_path = CONTROL / 'logs' / f"{job['id']}.log"
            heartbeat = Path(job['output_dir']) / f'fold_{fold}' / 'heartbeat.json'
            while not stopped:
                if disk_problems():
                    while not stopped and disk_problems(reserve_a=13, reserve_c=11):
                        record('waiting_for_disk', job_index=index, job=job['id'], fold=fold,
                               free_gib=disk_problems(reserve_a=13, reserve_c=11))
                        time.sleep(5)
                    if stopped:
                        break
                validate_plan(plan_path, plan)
                environment = tensorflow_gpu_environment(PYTHON)
                environment.update(PYTHONHASHSEED='42', TF_FORCE_GPU_ALLOW_GROWTH='true')
                offset = log_path.stat().st_size if log_path.exists() else 0
                started = time.time()
                with log_path.open('a') as handle:
                    print(f"[start] {job['id']} fold={fold}; CUDA retries={retries.get(key, 0)}", flush=True)
                    child = subprocess.Popen(command, cwd=ROOT, env=environment,
                        stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                    failure = None
                    while child.poll() is None:
                        record('running' if fold <= 5 else 'aggregating', job_index=index,
                            job=job['id'], fold=fold, pid=child.pid, log=str(log_path),
                            output_dir=job['output_dir'])
                        progress = max(started, log_path.stat().st_mtime,
                            heartbeat.stat().st_mtime if heartbeat.exists() else started)
                        if disk_problems():
                            failure = 'blocked_low_disk'
                        elif time.time() - progress > 900:
                            failure = 'stalled_no_progress_15min'
                        if stopped or failure:
                            child.terminate()
                            try:
                                child.wait(timeout=45)
                            except subprocess.TimeoutExpired:
                                child.kill()
                                child.wait()
                            break
                        time.sleep(5)
                if stopped:
                    break
                if failure == 'blocked_low_disk':
                    continue
                if failure or child.returncode:
                    status = {'status': failure or 'failed', 'returncode': child.returncode}
                    if retryable(status, tail_since(log_path, offset)) and retries.get(key, 0) < 3:
                        retries[key] = retries.get(key, 0) + 1
                        atomic_json(retry_path, retries)
                        record('cuda_retry_pending', job_index=index, job=job['id'], fold=fold,
                               attempt=retries[key], log=str(log_path))
                        for _ in range(6):
                            if stopped:
                                break
                            time.sleep(5)
                        continue
                    record(status['status'], job_index=index, job=job['id'], fold=fold,
                           returncode=child.returncode, log=str(log_path))
                    raise SystemExit(1)
                if fold <= 5 and not completed_fold(plan_path, job, fold):
                    raise ValueError('Worker exited without complete fold evidence')
                break
        if not stopped and not completed_job(plan_path, job):
            raise ValueError('Ensemble did not complete')
    if stopped:
        record('paused')
        return
    summarize(plan)
    record('completed', completed_folds=len(plan['jobs']) * 5,
           next_step='Review all ResNet results; separate frozen test evaluation; update article')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    plan = prepare()
    if args.prepare_only:
        print(f"Frozen ResNet plan: {CONTROL / 'plan.json'}; 12 jobs / 60 folds; output {OUTPUT}")
        return
    # Probe/acquire every training lock before launch; old campaigns stay paused.
    paths = (CONTROL / '.lock', Path('/home/guga/backbone_extension_plan/.campaign.lock'),
             Path('/home/guga/backbone_extension_plan/.queue.lock'),
             Path('/home/guga/seed_robustness_20261009/.lock'))
    with ExitStack() as stack:
        locks = [stack.enter_context(path.open('a')) for path in paths]
        for lock in locks:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.detach:
            # Release probe locks; the detached process acquires them atomically.
            for lock in locks:
                fcntl.flock(lock, fcntl.LOCK_UN)
            with (CONTROL / 'supervisor.log').open('a') as handle:
                process = subprocess.Popen([str(PYTHON), str(Path(__file__).resolve())],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=handle,
                    stderr=subprocess.STDOUT, start_new_session=True)
            print(f"ResNet supervisor PID: {process.pid}; status: {CONTROL / 'status.json'}")
            return
        try:
            execute(plan)
        except Exception as error:
            atomic_json(CONTROL / 'status.json', {'status': 'stopped_requires_diagnosis',
                'error': f'{type(error).__name__}: {error}', 'updated_at': time.time(),
                'test_evaluation': False})
            raise


if __name__ == '__main__':
    main()
