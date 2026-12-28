"""Operational replacement supervisor: keep live folds across disk-pressure pauses.

No frozen code or plan is edited. Can adopt the existing worker after replacing
the stopped old supervisor, preserving its live optimizer and current epoch.
"""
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
from resnet_extension_protocol import CONTROL, OUTPUT, completed_fold, prepare, read, sha, validate_plan
from resnet_runtime_safety import (DiskGuard, RESUME_RESERVES, append_event, problems,
    process_identity, same_process, sample_disks, signal_process)
from scripts.run_resnet_extension import summarize
from scripts.run_seed_robustness import completed_job
from scripts.run_publication_jobs import atomic_json, tensorflow_gpu_environment
from scripts.supervise_seed_recovery import retryable, tail_since

PYTHON = Path('/home/guga/masters/.venv_tf/bin/python')
PLAN = CONTROL / 'plan.json'
POLICY = CONTROL / 'resilient_policy.json'
EVENTS = CONTROL / 'runtime_events.jsonl'
TELEMETRY = CONTROL / 'disk_telemetry.jsonl'
CODE = ('resnet_runtime_safety.py', 'scripts/run_resnet_resilient.py')
LOCKS = (CONTROL / '.lock', Path('/home/guga/backbone_extension_plan/.campaign.lock'),
         Path('/home/guga/backbone_extension_plan/.queue.lock'),
         Path('/home/guga/seed_robustness_20261009/.lock'))


def prepare_policy():
    prepare()
    policy = {'revision': '2026-10-13-preserve-live-fold-on-disk-pressure',
        'scientific_changes': False, 'plan_sha256': sha(PLAN),
        'support_code_hashes': {name: sha(ROOT / name) for name in CODE},
        'normal_low_space_confirmation': '3 consecutive samples over at least 10 seconds',
        'critical_low_space': 'below 4 GiB or mount/read unavailable: immediate process pause',
        'disk_action': 'SIGSTOP live worker, never terminate/restart due to disk pressure',
        'resume': 'A >= 13 GiB and C >= 11 GiB continuously for 60 seconds',
        'unchanged_stop_reserves': {'A_GiB': 12, 'C_GiB': 10},
        'cuda_retry_limit': 3, 'disk_restarts': 0,
        'telemetry_interval_seconds': 60, 'sample_interval_seconds': 5}
    if POLICY.exists() and read(POLICY) != policy:
        raise ValueError('Operational policy changed; an explicit new amendment is required')
    if not POLICY.exists():
        atomic_json(POLICY, policy)
    return policy


def validate_policy():
    plan = read(PLAN)
    validate_plan(PLAN, plan)
    policy = read(POLICY)
    if policy.get('scientific_changes') is not False or policy['plan_sha256'] != sha(PLAN):
        raise ValueError('Operational amendment changed the scientific plan')
    if set(policy['support_code_hashes']) != set(CODE):
        raise ValueError('Missing operational code certificate')
    amendment_path = CONTROL / 'resilient_amendment_20261016.json'
    if not amendment_path.exists():
        amendment_path = CONTROL / 'resilient_amendment_20261014.json'
    amendment = read(amendment_path) if amendment_path.exists() else {}
    for name, expected in policy['support_code_hashes'].items():
        actual = sha(ROOT / name)
        if actual == expected:
            continue
        change = amendment.get('changes', {}).get(name, {})
        if (name != 'scripts/run_resnet_resilient.py'
                or amendment.get('scientific_changes') is not False
                or amendment.get('plan_sha256') != sha(PLAN)
                or amendment.get('original_policy_sha256') != sha(POLICY)
                or change.get('original_sha256') != expected
                or change.get('current_sha256') != actual
                or sha(change.get('archive_path', '/nonexistent')) != expected):
            raise ValueError(f'Operational code changed without valid amendment: {name}')
    return plan


def progress_mtime(path):
    """One stat avoids the exists/stat race on atomically replaced DrvFs files."""
    try:
        return path.stat().st_mtime
    except FileNotFoundError:
        # A heartbeat is optional during startup/replacement. The last known
        # progress and the 15-minute stall limit still protect against hangs.
        return 0


def retryable_worker(status, attempt_log):
    if retryable(status, attempt_log):
        return True
    # TensorFlow's native event polling can abort the process before Python
    # can report a CUDA exception. Match this observed signature narrowly;
    # arbitrary SIGABRT/OOM/data errors must still stop for diagnosis.
    excluded = ('ValueError:', 'InvalidArgumentError:', 'ResourceExhaustedError:',
                'OOM', 'Frozen code changed', 'Corrupt completed', 'fingerprint mismatch')
    return (status.get('status') == 'failed' and status.get('returncode') == -6
            and 'device_event_mgr.cc' in attempt_log
            and 'Unexpected Event status: 1' in attempt_log
            and 'tensorflow::EventMgr::PollEvents' in attempt_log
            and not any(marker in attempt_log for marker in excluded))


def worker_command(job, fold):
    command = [str(PYTHON), str(ROOT / 'resnet_extension_training.py'),
               '--plan', str(PLAN), '--job-id', job['id']]
    return command + (['--fold', str(fold)] if fold <= 5 else ['--aggregate'])


def takeover(old_pid, plan):
    """The old supervisor must be stopped; only it is killed, NOT its worker."""
    old = process_identity(old_pid)
    expected = [str(PYTHON), str(ROOT / 'scripts/run_resnet_extension.py')]
    if not old or old['argv'] != expected or old['state'] not in ('T', 't'):
        raise ValueError('Old supervisor identity/state changed; refusing takeover')
    status = read(CONTROL / 'status.json')
    if status.get('supervisor_pid') != old_pid or status.get('status') not in ('running', 'aggregating'):
        raise ValueError('Old supervisor status does not identify an active worker')
    matches = [job for job in plan['jobs'] if job['id'] == status['job']]
    if len(matches) != 1:
        raise ValueError('Unknown active condition')
    job, fold = matches[0], status['fold']
    worker = process_identity(status['pid'])
    if worker and worker['state'] not in ('Z', 'X'):
        if worker['argv'] != worker_command(job, fold) or worker['ppid'] != old_pid:
            raise ValueError('Worker identity changed; refusing adoption')
    elif not (completed_fold(PLAN, job, fold) if fold <= 5 else completed_job(PLAN, job)):
        raise ValueError('Old worker missing without a completed result')
    append_event(EVENTS, 'supervisor_takeover', previous_supervisor=old, worker=worker,
                 job=job['id'], fold=fold, scientific_changes=False, plan_sha256=sha(PLAN))
    # SIGTERM would invoke the old handler and kill the active fold; SIGKILL
    # releases only the stopped supervisor's locks, while the worker keeps running.
    signal_process(old, signal.SIGKILL)
    for _ in range(50):
        if not same_process(old):
            break
        time.sleep(.1)
    if same_process(old):
        raise RuntimeError('Old supervisor did not exit')
    return (job['id'], fold, worker) if worker and same_process(worker) else None


class Supervisor:
    def __init__(self, plan):
        self.plan = plan
        self.stopped = False
        self.active = None
        self.telemetry_at = 0
        self.retries_path = CONTROL / 'retries.json'
        self.retries = read(self.retries_path) if self.retries_path.exists() else {}
        self.index = 0

    def stop(self, signum, frame):
        self.stopped = True
        if self.active:
            signal_process(self.active, signal.SIGTERM)
            # A pending SIGTERM needs a stopped worker to continue before its
            # normal interrupt handler can run; this is only for a user stop.
            signal_process(self.active, signal.SIGCONT)

    def record(self, status, job, fold, snapshot, **extra):
        atomic_json(CONTROL / 'status.json', {'status': status, 'total_jobs': len(self.plan['jobs']),
            'total_folds': 60, 'supervisor_pid': os.getpid(), 'updated_at': time.time(),
            'test_evaluation': False, 'job_index': self.index, 'job': job['id'], 'fold': fold,
            'pid': self.active['pid'] if self.active else None,
            'output_dir': job['output_dir'], 'log': str(CONTROL / 'logs' / f"{job['id']}.log"),
            'runtime_guard': 'resilient_preserve_live_fold', 'disks': snapshot, **extra})

    def snapshot(self):
        snapshot = sample_disks()
        if time.monotonic() - self.telemetry_at >= 60:
            append_event(TELEMETRY, 'disk_sample', snapshot=snapshot)
            self.telemetry_at = time.monotonic()
        return snapshot

    def wait_for_space(self, job, fold):
        snapshot = self.snapshot()
        if not problems(snapshot):
            return not self.stopped
        append_event(EVENTS, 'waiting_before_launch', job=job['id'], fold=fold, snapshot=snapshot)
        good_since = None
        while not self.stopped:
            snapshot = self.snapshot()
            if not problems(snapshot, RESUME_RESERVES):
                good_since = good_since if good_since is not None else time.monotonic()
                if time.monotonic() - good_since >= 60:
                    return True
            else:
                good_since = None
            self.record('waiting_for_disk', job, fold, snapshot)
            time.sleep(5)
        return False

    def monitor(self, job, fold, identity, child=None):
        self.active = identity
        guard = DiskGuard()
        log = CONTROL / 'logs' / f"{job['id']}.log"
        heartbeat = Path(job['output_dir']) / f'fold_{fold}' / 'heartbeat.json'
        progress_floor = time.time()
        stop_started = None
        while same_process(identity):
            snapshot = self.snapshot()
            if self.stopped:
                stop_started = stop_started or time.monotonic()
                if time.monotonic() - stop_started > 45:
                    signal_process(identity, signal.SIGKILL)
                time.sleep(1)
                continue
            action = guard.observe(snapshot, time.monotonic())
            if action == 'pause':
                signal_process(identity, signal.SIGSTOP)
                append_event(EVENTS, 'disk_pause_preserving_worker', job=job['id'], fold=fold,
                    worker=identity, reason=problems(snapshot), snapshot=snapshot)
            elif action == 'resume':
                signal_process(identity, signal.SIGCONT)
                progress_floor = time.time()
                append_event(EVENTS, 'disk_resume_same_worker', job=job['id'], fold=fold,
                             worker=identity, snapshot=snapshot)
            elif action == 'suspect':
                append_event(EVENTS, 'disk_read_under_confirmation', job=job['id'], fold=fold,
                             reason=problems(snapshot), snapshot=snapshot)
            self.record('paused_for_disk_preserving_fold' if guard.paused else
                        ('running' if fold <= 5 else 'aggregating'), job, fold, snapshot,
                        disk_action=action, worker_start_ticks=identity['start_ticks'])
            if not guard.paused:
                progress = max(progress_floor, progress_mtime(log), progress_mtime(heartbeat))
                if time.time() - progress > 900:
                    append_event(EVENTS, 'stalled_no_progress_15min', job=job['id'], fold=fold,
                                 worker=identity, snapshot=snapshot)
                    signal_process(identity, signal.SIGTERM)
                    for _ in range(45):
                        if not same_process(identity):
                            break
                        time.sleep(1)
                    signal_process(identity, signal.SIGKILL)
                    if child:
                        child.wait()
                    raise RuntimeError('Worker stalled for 15 minutes; no automatic restart')
            time.sleep(5)
        code = child.wait() if child else None
        self.active = None
        append_event(EVENTS, 'worker_exited', job=job['id'], fold=fold,
                     worker=identity, returncode=code, adopted=child is None)
        return code

    def run(self, adopted=None):
        (CONTROL / 'logs').mkdir(exist_ok=True)
        OUTPUT.mkdir(exist_ok=True)
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        for index, job in enumerate(self.plan['jobs'], 1):
            self.index = index
            if self.stopped:
                break
            if completed_job(PLAN, job):
                continue
            for fold in range(1, 7):
                if self.stopped:
                    break
                if fold <= 5 and completed_fold(PLAN, job, fold):
                    continue
                key = f"{job['id']}__fold{fold}"
                log = CONTROL / 'logs' / f"{job['id']}.log"
                while not self.stopped:
                    validate_policy()
                    offset = log.stat().st_size if log.exists() else 0
                    if adopted and adopted[:2] == (job['id'], fold):
                        identity = adopted[2]
                        adopted = None
                        code = self.monitor(job, fold, identity)
                    else:
                        if not self.wait_for_space(job, fold):
                            break
                        environment = tensorflow_gpu_environment(PYTHON)
                        environment.update(PYTHONHASHSEED='42', TF_FORCE_GPU_ALLOW_GROWTH='true')
                        with log.open('a') as handle:
                            child = subprocess.Popen(worker_command(job, fold), cwd=ROOT,
                                env=environment, stdout=handle, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL)
                            identity = process_identity(child.pid)
                            if identity is None:
                                child.wait()
                                raise RuntimeError('Worker exited before process identification')
                            append_event(EVENTS, 'worker_started', job=job['id'], fold=fold,
                                         worker=identity, snapshot=self.snapshot())
                            code = self.monitor(job, fold, identity, child)
                    if self.stopped:
                        break
                    complete = completed_fold(PLAN, job, fold) if fold <= 5 else completed_job(PLAN, job)
                    if complete and code in (None, 0):
                        break
                    # Adopted process exit codes are not available to this parent.
                    # A missing integrity certificate never counts as success.
                    failure = {'status': 'failed', 'returncode': code if code is not None else 1}
                    if retryable_worker(failure, tail_since(log, offset)) and self.retries.get(key, 0) < 3:
                        self.retries[key] = self.retries.get(key, 0) + 1
                        atomic_json(self.retries_path, self.retries)
                        append_event(EVENTS, 'cuda_retry', job=job['id'], fold=fold,
                                     attempt=self.retries[key], failure=failure)
                        for _ in range(6):
                            if self.stopped:
                                break
                            time.sleep(5)
                        continue
                    raise RuntimeError(f'Incomplete worker: {job["id"]} fold={fold}, exit={code}')
            if not self.stopped and not completed_job(PLAN, job):
                raise ValueError('Incomplete ensemble')
        if not self.stopped:
            summarize(self.plan)
        atomic_json(CONTROL / 'status.json', {'status': 'paused' if self.stopped else 'completed',
            'supervisor_pid': os.getpid(), 'updated_at': time.time(), 'total_jobs': 12,
            'total_folds': 60, 'test_evaluation': False,
            'runtime_guard': 'resilient_preserve_live_fold'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--detach', action='store_true')
    parser.add_argument('--replace-supervisor', type=int)
    args = parser.parse_args()
    if args.prepare_only:
        prepare_policy()
        print(f'Operational policy frozen: {POLICY}; scientific plan unchanged')
        return
    plan = validate_policy()
    if args.detach:
        command = [str(PYTHON), str(Path(__file__).resolve())]
        if args.replace_supervisor:
            command += ['--replace-supervisor', str(args.replace_supervisor)]
        with (CONTROL / 'resilient_supervisor.log').open('a') as handle:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        print(f'Resilient supervisor PID: {child.pid}; status: {CONTROL / "status.json"}')
        return
    with ExitStack() as stack:
        guard_lock = stack.enter_context((CONTROL / '.resilient.lock').open('a'))
        fcntl.flock(guard_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        adopted = takeover(args.replace_supervisor, plan) if args.replace_supervisor else None
        for path in LOCKS:
            handle = stack.enter_context(path.open('a'))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            Supervisor(plan).run(adopted)
        except Exception as error:
            append_event(EVENTS, 'stopped_requires_diagnosis', error=f'{type(error).__name__}: {error}')
            atomic_json(CONTROL / 'status.json', {'status': 'stopped_requires_diagnosis',
                'error': str(error), 'updated_at': time.time(), 'test_evaluation': False})
            raise


if __name__ == '__main__':
    main()
