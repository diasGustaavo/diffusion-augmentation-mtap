"""Check scientific invariants and restart/integrity gates of the seed study."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import seed_robustness_protocol as protocol


class SeedStudyTests(unittest.TestCase):
    def test_fixed_scope(self):
        self.assertEqual(protocol.SEEDS, (43, 44))
        self.assertEqual(len(protocol.CELLS), 6)
        self.assertEqual(protocol.CELLS[0], 'real_only')
        self.assertTrue(all(x.endswith('10to1') for x in protocol.CELLS[1:]))
        self.assertEqual(len(set(protocol.CELLS)), 6)

    def test_same_protocol_except_training_seed(self):
        from experiment_protocol import CANONICAL_PROTOCOL
        job = {'dataset_root': '/tmp/data', 'expected_config': dict(CANONICAL_PROTOCOL),
               'training_seed': 43, 'split_seed': 42, 'dense_units': [512, 256],
               'dropout_rate': 0.2, 'head': 'Variant_A'}
        config = protocol.make_config(job, '/tmp/output')
        protocol.validate_config(config, job)
        self.assertEqual(config.seed, 43)
        self.assertEqual(config.batch_size, 32)
        self.assertEqual(config.dense_units, (512, 256))
        config.early_stopping_patience = 30
        with self.assertRaisesRegex(ValueError, 'Canonical'):
            protocol.validate_config(config, job)
        config.early_stopping_patience = 50
        job['split_seed'] = 43
        with self.assertRaisesRegex(ValueError, 'Seed/head/test'):
            protocol.validate_config(config, job)

    def test_completion_requires_artifact_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan_path = root / 'plan.json'
            plan_path.write_text('{}')
            job = {'output_dir': str(root / 'job'), 'training_seed': 43, 'split_seed': 42}
            folder = root / 'job' / 'fold_1'
            folder.mkdir(parents=True)
            identity = protocol.fingerprint(plan_path, job, 1)
            state = {'status': 'running', 'fingerprint': identity}
            (folder / 'state.json').write_text(json.dumps(state))
            self.assertIsNone(protocol.completed_fold(plan_path, job, 1))
            state.update(status='completed', fold=1, test_evaluation=False)
            hashes = {}
            for name in ('best_weights.h5', 'predictions_val.npz', 'history.json'):
                (folder / name).write_text('fixture')
                hashes[name] = protocol.sha(folder / name)
            state['artifact_hashes'] = hashes
            (folder / 'state.json').write_text(json.dumps(state))
            self.assertEqual(protocol.completed_fold(plan_path, job, 1), state)
            (folder / 'best_weights.h5').write_text('corrupt')
            with self.assertRaisesRegex(ValueError, 'Corrupt'):
                protocol.completed_fold(plan_path, job, 1)

    def test_seed_and_fold_change_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'plan.json'
            path.write_text('{}')
            first = protocol.fingerprint(path, {'training_seed': 43}, 1)
            self.assertNotEqual(first, protocol.fingerprint(path, {'training_seed': 44}, 1))
            self.assertNotEqual(first, protocol.fingerprint(path, {'training_seed': 43}, 2))

    def test_windows_volume_guard_uses_physical_reserve(self):
        from scripts.run_seed_robustness import disk_problems
        from collections import namedtuple
        Usage = namedtuple('Usage', 'total used free')
        with patch('pathlib.Path.is_mount', return_value=True), patch('shutil.disk_usage') as disk:
            disk.side_effect = lambda p: Usage(100, 0, (20 if str(p) == '/mnt/a' else 9) * 1024**3)
            self.assertEqual(disk_problems(), {'/mnt/c': 9.0})

    def test_ensemble_preserves_probability_mean_and_source_order(self):
        import numpy as np
        from backbone_training import atomic_predictions
        from seed_robustness_training import aggregate
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = root / 'plan.json'
            plan.write_text('{}')
            job = {'output_dir': str(root / 'job')}
            identifiers = np.array(['source-a', 'source-b'])
            labels = np.array([0, 1])
            matrices = []
            for fold in range(1, 6):
                folder = root / 'job' / f'fold_{fold}'
                folder.mkdir(parents=True)
                matrix = np.array([[0.5 + fold * 0.05, 0.5 - fold * 0.05], [0.1, 0.9]])
                matrices.append(matrix)
                atomic_predictions(folder / 'predictions_val.npz', matrix, labels, identifiers)
            with patch('seed_robustness_training.completed_fold', return_value={'status': 'completed'}):
                aggregate(plan, job)
                result = np.load(root / 'job' / 'predictions_val.npz')
                np.testing.assert_allclose(result['probabilities'], np.mean(matrices, axis=0))
                np.testing.assert_array_equal(result['source_ids'], identifiers)
                state = json.loads((root / 'job' / 'job_state.json').read_text())
                self.assertEqual(state['validation_accuracy'], 1.0)
                self.assertIs(state['test_evaluation'], False)
                atomic_predictions(root / 'job' / 'fold_3' / 'predictions_val.npz',
                                   matrices[2], labels, identifiers[::-1])
                with self.assertRaisesRegex(ValueError, 'Prediction order'):
                    aggregate(plan, job)


if __name__ == '__main__':
    unittest.main()
