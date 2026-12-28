import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from resnet_runtime_safety import DiskGuard, GIB, append_event, problems, same_process


def snapshot(a=25, c=16, mounted=True):
    return {'volumes': {name: {'mounted': mounted, 'free_bytes': value * GIB}
                        for name, value in (('/mnt/a', a), ('/mnt/c', c))}}


class RuntimeSafetyTests(unittest.TestCase):
    def test_native_event_abort_recovers_only_the_observed_gpu_signature(self):
        from scripts.run_resnet_resilient import retryable_worker
        log = 'device_event_mgr.cc:228] Unexpected Event status: 1\ntensorflow::EventMgr::PollEvents()'
        status = {'status': 'failed', 'returncode': -6}
        self.assertTrue(retryable_worker(status, log))
        self.assertFalse(retryable_worker(status, 'unrelated SIGABRT'))
        for marker in ('ValueError:', 'ResourceExhaustedError: OOM', 'fingerprint mismatch'):
            self.assertFalse(retryable_worker(status, log + '\n' + marker))
        self.assertFalse(retryable_worker({'status': 'paused', 'returncode': -6}, log))
        self.assertFalse(retryable_worker({'status': 'failed', 'returncode': -9}, log))
        self.assertTrue(retryable_worker({'status': 'failed', 'returncode': 1}, 'CUDA_ERROR_UNKNOWN'))

    def test_disappearing_heartbeat_is_optional_and_never_checked_twice(self):
        from unittest.mock import Mock
        from scripts.run_resnet_resilient import progress_mtime
        path = Mock()
        path.stat.side_effect = FileNotFoundError('heartbeat replaced between reads')
        self.assertEqual(progress_mtime(path), 0)
        path.stat.assert_called_once_with()
        path.exists.assert_not_called()
        path.stat.side_effect = PermissionError('unexpected access failure')
        with self.assertRaises(PermissionError):
            progress_mtime(path)

    def test_single_low_read_never_kills_or_restarts(self):
        guard = DiskGuard()
        self.assertEqual(guard.observe(snapshot(c=9), 0), 'suspect')
        self.assertEqual(guard.observe(snapshot(), 5), 'continue')
        self.assertFalse(guard.paused)

    def test_three_consecutive_reads_and_ten_seconds(self):
        guard = DiskGuard()
        self.assertEqual(guard.observe(snapshot(a=11), 0), 'suspect')
        self.assertEqual(guard.observe(snapshot(a=11), 5), 'suspect')
        self.assertEqual(guard.observe(snapshot(a=11), 10), 'pause')
        self.assertTrue(guard.paused)

    def test_critical_or_unknown_disk_pauses_without_wait(self):
        for data in (snapshot(c=3), snapshot(mounted=False), {'volumes': {}}):
            guard = DiskGuard()
            self.assertEqual(guard.observe(data, 0), 'pause')
        guard = DiskGuard()
        data = snapshot()
        data['volumes']['/mnt/a'] = {'error': 'OSError'}
        self.assertEqual(guard.observe(data, 0), 'pause')

    def test_recovery_requires_hysteresis_and_continuous_healthy_minute(self):
        guard = DiskGuard()
        self.assertEqual(guard.observe(snapshot(c=3), 0), 'pause')
        self.assertEqual(guard.observe(snapshot(c=10.5), 70), 'wait')
        self.assertEqual(guard.observe(snapshot(), 80), 'wait')
        self.assertEqual(guard.observe(snapshot(), 139), 'wait')
        self.assertEqual(guard.observe(snapshot(c=10.5), 140), 'wait')
        self.assertEqual(guard.observe(snapshot(), 150), 'wait')
        self.assertEqual(guard.observe(snapshot(), 210), 'resume')
        self.assertFalse(guard.paused)

    def test_repeated_low_space_remains_paused_not_restarting(self):
        guard = DiskGuard()
        self.assertEqual(guard.observe(snapshot(c=3), 0), 'pause')
        for now in range(5, 1000, 5):
            self.assertEqual(guard.observe(snapshot(c=9), now), 'wait')

    def test_exact_original_thresholds_and_missing_volumes(self):
        self.assertEqual(problems(snapshot(a=12, c=10)), {})
        self.assertEqual(problems(snapshot(a=11.99)), {'/mnt/a': 'below_12_GiB'})
        self.assertIn('/mnt/c', problems({'volumes': {}}))

    def test_pid_recycling_and_zombies_rejected(self):
        identity = {'pid': 1, 'start_ticks': '123'}
        for current in (None, {'start_ticks': '456', 'state': 'R'}, {'start_ticks': '123', 'state': 'Z'}):
            with patch('resnet_runtime_safety.process_identity', return_value=current):
                self.assertFalse(same_process(identity))
        with patch('resnet_runtime_safety.process_identity', return_value={'start_ticks': '123', 'state': 'R'}):
            self.assertTrue(same_process(identity))

    def test_append_only_events_keep_reason_and_previous_entries(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'events.jsonl'
            append_event(path, 'disk_pause', reason='low_space', snapshot=snapshot(c=9))
            append_event(path, 'disk_resume', snapshot=snapshot())
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row['event'] for row in rows], ['disk_pause', 'disk_resume'])
            self.assertEqual(rows[0]['reason'], 'low_space')

    def test_supervisor_takeover_signals_only_old_supervisor(self):
        import signal
        from scripts import run_resnet_resilient as runtime
        job = {'id': 'fixture-job'}
        old = {'pid': 101, 'state': 'T', 'start_ticks': '1',
               'argv': [str(runtime.PYTHON), str(runtime.ROOT / 'scripts/run_resnet_extension.py')]}
        worker = {'pid': 102, 'state': 'R', 'start_ticks': '2', 'ppid': 101,
                  'argv': runtime.worker_command(job, 3)}
        status = {'supervisor_pid': 101, 'status': 'running', 'job': job['id'], 'fold': 3, 'pid': 102}
        with patch.object(runtime, 'process_identity', side_effect=[old, worker]), \
             patch.object(runtime, 'read', return_value=status), \
             patch.object(runtime, 'append_event') as events, \
             patch.object(runtime, 'sha', return_value='fixture-hash'), \
             patch.object(runtime, 'same_process', side_effect=[False, False, True]), \
             patch.object(runtime, 'signal_process') as signals:
            result = runtime.takeover(101, {'jobs': [job]})
            self.assertEqual(result, ('fixture-job', 3, worker))
            signals.assert_called_once_with(old, signal.SIGKILL)
            self.assertFalse(events.call_args.kwargs['scientific_changes'])

    def test_takeover_rejects_running_or_recycled_supervisor(self):
        from scripts import run_resnet_resilient as runtime
        for old in (None, {'pid': 101, 'state': 'R', 'argv': ['wrong-process']}):
            with patch.object(runtime, 'process_identity', return_value=old), \
                 patch.object(runtime, 'signal_process') as signals:
                with self.assertRaisesRegex(ValueError, 'identity/state'):
                    runtime.takeover(101, {})
                signals.assert_not_called()

    def test_live_monitor_disk_pause_does_not_terminate_worker(self):
        import signal
        import json
        from scripts import run_resnet_resilient as runtime
        job = {'id': 'fixture-job', 'output_dir': '/nonexistent-fixture-output'}
        identity = {'pid': 102, 'start_ticks': '2'}

        class Guard:
            paused = False
            actions = iter(('pause', 'wait', 'resume', 'continue'))
            def observe(self, sample, now):
                action = next(self.actions)
                if action == 'pause': self.paused = True
                if action == 'resume': self.paused = False
                return action

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(runtime, 'CONTROL', root), \
                 patch.object(runtime, 'EVENTS', root / 'events.jsonl'), \
                 patch.object(runtime, 'same_process', side_effect=[True, True, True, True, False]), \
                 patch.object(runtime, 'signal_process') as signals, \
                 patch.object(runtime, 'DiskGuard', Guard), \
                 patch.object(runtime.Supervisor, 'snapshot', return_value=snapshot()), \
                 patch.object(runtime.time, 'sleep'):
                supervisor = runtime.Supervisor({'jobs': [job]})
                self.assertIsNone(supervisor.monitor(job, 3, identity))
                self.assertEqual([call.args[1] for call in signals.call_args_list], [signal.SIGSTOP, signal.SIGCONT])
                rows = [json.loads(line) for line in (root / 'events.jsonl').read_text().splitlines()]
                self.assertEqual([row['event'] for row in rows],
                    ['disk_pause_preserving_worker', 'disk_resume_same_worker', 'worker_exited'])


if __name__ == '__main__':
    unittest.main()
