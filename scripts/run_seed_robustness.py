"""Supervise 24 fixed-head, fixed-split EfficientNet seed replications."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from seed_robustness_protocol import (CONTROL, OUTPUT, completed_fold, fingerprint,
                                      prepare, read, sha, validate_plan)
from scripts.run_publication_jobs import atomic_json, tensorflow_gpu_environment

PYTHON = Path('/home/guga/masters/.venv_tf/bin/python')


def disk_problems():
    return {str(volume): round(shutil.disk_usage(volume).free / 1024**3, 2)
            for volume, reserve in ((Path('/mnt/a'), 12), (Path('/mnt/c'), 10))
            if not volume.is_mount() or shutil.disk_usage(volume).free < reserve * 1024**3}


def completed_job(plan_path, job):
    path = Path(job['output_dir']) / 'job_state.json'
    if not path.exists():
        return False
    state = read(path)
    if state.get('fingerprint') != fingerprint(plan_path, job):
        raise ValueError('Job fingerprint changed')
    if state.get('status') != 'completed':
        return False
    if state.get('test_evaluation') is not False:
        raise ValueError('Unexpected test evaluation')
    if sha(path.parent / 'predictions_val.npz') != state['predictions_sha256']:
        raise ValueError('Corrupt ensemble prediction artifact')
    return all(completed_fold(plan_path, job, fold) for fold in range(1, 6))


def summarize(plan):
    rows = []
    for job in plan['jobs']:
        if job['training_seed'] == 43:
            rows.append({'dataset': job['dataset'], 'cell_id': job['cell_id'], 'seed': 42,
                'accuracy': job['validation_accuracy_seed42'],
                'macro_f1': job['validation_macro_f1_seed42'], 'role': 'original_head_selection_seed'})
        result = read(Path(job['output_dir']) / 'job_state.json')
        rows.append({'dataset': job['dataset'], 'cell_id': job['cell_id'], 'seed': job['training_seed'],
            'accuracy': result['validation_accuracy'], 'macro_f1': result['validation_macro_f1'],
            'role': 'additional_training_seed'})
    summaries = []
    for dataset, cell in sorted({(row['dataset'], row['cell_id']) for row in rows}):
        sample = [row for row in rows if row['dataset'] == dataset and row['cell_id'] == cell]
        summaries.append({'dataset': dataset, 'cell_id': cell,
            **{f'{metric}_{stat}': function([row[metric] for row in sample])
               for metric in ('accuracy', 'macro_f1')
               for stat, function in (('mean', statistics.mean), ('sample_sd', statistics.stdev))}})
    contrasts = []
    for dataset in ('architecture', 'generalist'):
        for contrast in plan['analysis']['contrasts']:
            left, right = contrast.split(' - ')
            for seed in (42, 43, 44):
                a = next(row for row in rows if row['cell_id'] == f'{dataset}__{left}' and row['seed'] == seed)
                b = next(row for row in rows if row['cell_id'] == f'{dataset}__{right}' and row['seed'] == seed)
                contrasts.append({'dataset': dataset, 'contrast': contrast, 'seed': seed,
                                  **{metric: a[metric] - b[metric] for metric in ('accuracy', 'macro_f1')}})
    atomic_json(CONTROL / 'validation_seed_summary.json', {'rows': rows, 'summaries': summaries,
        'paired_gains': contrasts, 'interpretation': plan['analysis'], 'test_evaluation': False})


def execute(plan):
    plan_path = CONTROL / 'plan.json'
    validate_plan(plan_path, plan)
    status_path = CONTROL / 'status.json'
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
    for index, job in enumerate(plan['jobs'], 1):
        if stopped:
            break
        atomic_json(status_path, {'status': 'checking_completed_results', 'job_index': index,
            'total_jobs': len(plan['jobs']), 'job': job['id'], 'updated_at': time.time()})
        if completed_job(plan_path, job):
            print(f"[resume] complete {job['id']}", flush=True)
            continue
        for fold in range(1, 7):
            if stopped:
                break
            if fold <= 5 and completed_fold(plan_path, job, fold):
                print(f"[resume] complete {job['id']} fold={fold}", flush=True)
                continue
            problem = disk_problems()
            if problem:
                atomic_json(status_path, {'status': 'blocked_low_disk', 'free_gib': problem,
                    'job_index': index, 'job': job['id'], 'fold': fold, 'updated_at': time.time()})
                raise SystemExit(2)
            command = [str(PYTHON), str(ROOT / 'seed_robustness_training.py'), '--plan', str(plan_path),
                       '--job-id', job['id']]
            command += ['--fold', str(fold)] if fold <= 5 else ['--aggregate']
            log_path = logs / f"{job['id']}.log"
            heartbeat = Path(job['output_dir']) / f'fold_{fold}' / 'heartbeat.json'
            started = time.time()
            environment = tensorflow_gpu_environment(PYTHON)
            environment['PYTHONHASHSEED'] = str(job['training_seed'])
            environment['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
            with log_path.open('a') as handle:
                print(f"[start] {job['id']} fold={fold}", flush=True)
                child = subprocess.Popen(command, cwd=ROOT, env=environment,
                                         stdout=handle, stderr=subprocess.STDOUT)
                failure = None
                while child.poll() is None:
                    atomic_json(status_path, {'status': 'running' if fold <= 5 else 'aggregating',
                        'job_index': index, 'total_jobs': 24, 'job': job['id'], 'fold': fold,
                        'pid': child.pid, 'supervisor_pid': os.getpid(), 'log': str(log_path),
                        'output_dir': job['output_dir'], 'updated_at': time.time(), 'test_evaluation': False})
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
            if failure or child.returncode:
                atomic_json(status_path, {'status': failure or 'failed', 'returncode': child.returncode,
                    'job_index': index, 'job': job['id'], 'fold': fold, 'log': str(log_path),
                    'updated_at': time.time()})
                raise SystemExit(1)
            if fold <= 5 and not completed_fold(plan_path, job, fold):
                raise ValueError('Worker exited without verified completed fold')
        if not stopped and not completed_job(plan_path, job):
            raise ValueError('Ensemble did not complete')
    if stopped:
        atomic_json(status_path, {'status': 'paused', 'updated_at': time.time()})
        return
    summarize(plan)
    atomic_json(status_path, {'status': 'completed', 'total_jobs': 24, 'completed_folds': 120,
        'test_evaluation': False, 'next_step': 'review seed sensitivity and freeze supplementary test inference',
        'updated_at': time.time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    plan = prepare()
    if args.prepare_only:
        print(f'Frozen plan: {CONTROL / "plan.json"}; 24 jobs / 120 folds; seeds 43 and 44; output {OUTPUT}')
        return
    with (CONTROL / '.lock').open('a') as lock, Path('/home/guga/backbone_extension_plan/.campaign.lock').open('a') as old_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Prevent the paused backbone campaign from competing for the same GPU.
        fcntl.flock(old_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(plan)


if __name__ == '__main__':
    main()
