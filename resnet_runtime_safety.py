"""Operational disk guards; never change scientific plans or training settings."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

GIB = 1024**3
STOP_RESERVES = {'/mnt/a': 12, '/mnt/c': 10}
RESUME_RESERVES = {'/mnt/a': 13, '/mnt/c': 11}


def sample_disks():
    rows = {}
    for name in STOP_RESERVES:
        row = {'reserve_gib': STOP_RESERVES[name], 'resume_gib': RESUME_RESERVES[name]}
        try:
            row['mounted'] = Path(name).is_mount()
            stats = os.statvfs(name)
            row.update(free_bytes=stats.f_bavail * stats.f_frsize,
                       total_bytes=stats.f_blocks * stats.f_frsize,
                       free_gib=round(stats.f_bavail * stats.f_frsize / GIB, 3))
        except OSError as error:
            row['error'] = f'{type(error).__name__}: {error}'
        rows[name] = row
    return {'at': time.time(), 'volumes': rows}


def problems(snapshot, reserves=STOP_RESERVES):
    result = {}
    for name, reserve in reserves.items():
        row = snapshot['volumes'].get(name, {})
        if row.get('error') or row.get('mounted') is not True:
            result[name] = row.get('error', 'mount_unavailable')
        elif row.get('free_bytes', 0) < reserve * GIB:
            result[name] = f"below_{reserve}_GiB"
    return result


class DiskGuard:
    """Confirm ordinary low space; pause immediately if a volume is unavailable.

    Pausing means SIGSTOP, not killing/restarting a fold. Recovery requires
    60 continuously healthy seconds above the original hysteresis reserves.
    All decision clocks are monotonic and do not depend on system-clock jumps.
    """
    def __init__(self, recovery_seconds=60, confirmation_seconds=10):
        self.paused = False
        self.bad_since = None
        self.bad_samples = 0
        self.good_since = None
        self.recovery_seconds = recovery_seconds
        self.confirmation_seconds = confirmation_seconds

    def observe(self, snapshot, now):
        bad = problems(snapshot)
        critical = any(row.get('error') or row.get('mounted') is not True
                       or row.get('free_bytes', 0) < 4 * GIB
                       for row in (snapshot['volumes'].get(name, {}) for name in STOP_RESERVES))
        if not self.paused:
            if not bad:
                self.bad_since, self.bad_samples = None, 0
                return 'continue'
            if self.bad_since is None:
                self.bad_since = now
            self.bad_samples += 1
            if critical or (self.bad_samples >= 3 and now - self.bad_since >= self.confirmation_seconds):
                self.paused, self.good_since = True, None
                return 'pause'
            return 'suspect'
        if problems(snapshot, RESUME_RESERVES):
            self.good_since = None
            return 'wait'
        if self.good_since is None:
            self.good_since = now
        if now - self.good_since >= self.recovery_seconds:
            self.paused = False
            self.bad_since, self.bad_samples, self.good_since = None, 0, None
            return 'resume'
        return 'wait'


def append_event(path, event, **details):
    path = Path(path)
    with path.open('a') as handle:
        handle.write(json.dumps({'at': time.time(), 'event': event, **details}, sort_keys=True) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def process_identity(pid):
    """Capture start ticks as well as PID to reject PID recycling."""
    try:
        root = Path('/proc') / str(pid)
        fields = (root / 'stat').read_text().rsplit(')', 1)[1].split()
        args = (root / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    except (FileNotFoundError, ProcessLookupError):
        return None
    return {'pid': pid, 'start_ticks': fields[19], 'state': fields[0],
            'ppid': int(fields[1]), 'argv': [value.decode() for value in args]}


def same_process(identity):
    current = process_identity(identity['pid'])
    return bool(current and current['start_ticks'] == identity['start_ticks']
                and current['state'] not in ('Z', 'X'))


def signal_process(identity, sig):
    """Never signal a recycled PID. Workers are single processes with TF threads."""
    if same_process(identity):
        try:
            os.kill(identity['pid'], sig)
        except ProcessLookupError:
            return False
        return True
    return False
