import tempfile
import unittest
from pathlib import Path

from scripts.supervise_seed_recovery import retryable, tail_since


class RecoveryTests(unittest.TestCase):
    def test_only_context_failure_retries(self):
        self.assertTrue(retryable({'status': 'failed', 'returncode': 1}, 'CUDA_ERROR_UNKNOWN'))
        for status in ('paused', 'completed', 'blocked_low_disk', 'stalled_no_progress_15min'):
            self.assertFalse(retryable({'status': status, 'returncode': 1}, 'CUDA_ERROR_UNKNOWN'))
        self.assertFalse(retryable({'status': 'failed', 'returncode': 1},
                                   'CUDA_ERROR_UNKNOWN\nValueError: Frozen code changed'))
        self.assertFalse(retryable({'status': 'failed', 'returncode': 1}, 'ResourceExhaustedError: OOM'))

    def test_old_cuda_message_does_not_retry_a_new_unrelated_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.log'
            path.write_text('CUDA_ERROR_UNKNOWN\n')
            offset = path.stat().st_size
            with path.open('a') as log:
                log.write('TypeError: unrelated new failure\n')
            self.assertFalse(retryable({'status': 'failed', 'returncode': 1}, tail_since(path, offset)))


if __name__ == '__main__':
    unittest.main()
