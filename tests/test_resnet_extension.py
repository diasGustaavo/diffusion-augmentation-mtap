"""Scope, matched-head model, preprocessing, and physical-storage invariants."""
from copy import deepcopy
from collections import namedtuple
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import resnet_extension_protocol as protocol


class ResNetExtensionTests(unittest.TestCase):
    def test_exact_scope_and_no_reference_mutation(self):
        reference = {'jobs': []}
        for cell in protocol.CELLS:
            for dataset, head in (('architecture', 'Variant_A'), ('generalist', 'Variant_G')):
                reference['jobs'].append({'training_seed': 43, 'cell_id': f'{dataset}__{cell}',
                    'head': head, 'validation_accuracy_seed42': 0.5,
                    'validation_macro_f1_seed42': 0.4})
        before = deepcopy(reference)
        jobs = protocol.expected_jobs(reference)
        self.assertEqual(reference, before)
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({j['id'] for j in jobs}), 12)
        self.assertEqual(sum(j['fold_count'] for j in jobs), 60)
        for job in jobs:
            self.assertEqual(job['backbone'], 'resnet50')
            self.assertEqual(job['training_seed'], 42)
            self.assertEqual(job['warmup_epochs'], 0)
            self.assertNotIn('validation_accuracy_seed42', job)
            self.assertTrue(Path(job['output_dir']).is_relative_to(protocol.OUTPUT))

    def test_duplicate_or_missing_reference_rejected(self):
        with self.assertRaisesRegex(ValueError, 'exactly once'):
            protocol.expected_jobs({'jobs': []})

    def test_physical_disk_and_missing_mount(self):
        Usage = namedtuple('Usage', 'total used free')
        with patch('pathlib.Path.is_mount', return_value=True), patch('shutil.disk_usage') as disk:
            disk.side_effect = lambda p: Usage(100, 0, (11 if str(p) == '/mnt/a' else 20) * 1024**3)
            self.assertEqual(protocol.disk_problems(), {'/mnt/a': 11.0})
        with patch('pathlib.Path.is_mount', return_value=False):
            self.assertEqual(protocol.disk_problems(), {'/mnt/a': 'not_mounted', '/mnt/c': 'not_mounted'})

    def test_real_model_heads_and_preprocessing(self):
        import numpy as np
        import tensorflow as tf
        from efficientnetv2b0_kfold_runner import PipelineConfig
        from resnet_extension_training import build_resnet_model
        for units, dropout, classes in (((512, 256), 0.2, 5), ((64,), 0.0, 10)):
            tf.keras.backend.clear_session()
            config = PipelineConfig(dataset_root='/tmp/data', output_dir='/tmp/output',
                                    dense_units=units, dropout_rate=dropout)
            model = build_resnet_model(config, classes)
            self.assertEqual(model.output_shape, (None, classes))
            self.assertEqual(model.get_layer('avg_pool').output.shape[-1], 2048)
            self.assertEqual([x.units for x in model.layers if x.name.startswith('dense_')], list(units))
            self.assertEqual([x.rate for x in model.layers if x.name.startswith('dropout_')], [dropout] * len(units))
            self.assertIsInstance(model.optimizer, tf.keras.optimizers.AdamW)
            self.assertAlmostEqual(float(model.optimizer.learning_rate.numpy()), 3e-4, places=9)
            self.assertEqual(model.optimizer.weight_decay, 1e-4)
            self.assertFalse(model.jit_compile)
            base = next(x for x in model.layers if isinstance(x, tf.keras.Model))
            self.assertTrue(base.trainable)
            self.assertEqual(base.name, 'resnet50')
            pixels = np.array([[[[10., 20., 30.]]]], dtype=np.float32)
            actual = model.get_layer('resnet_pixel_normalization')(pixels).numpy()
            np.testing.assert_allclose(actual, [[[[30-103.939, 20-116.779, 10-123.68]]]], atol=1e-5)
            before = base.get_layer('conv1_bn').moving_mean.numpy().copy()
            predicted = model(np.zeros((1, 224, 224, 3), dtype=np.float32), training=False).numpy()
            np.testing.assert_allclose(predicted.sum(axis=1), 1, atol=1e-5)
            np.testing.assert_array_equal(before, base.get_layer('conv1_bn').moving_mean.numpy())

    def test_factory_restored_even_after_exception(self):
        import efficientnetv2b0_kfold_runner as legacy
        from resnet_extension_training import resnet_factory
        old = legacy.build_model
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, 'fixture'):
                with resnet_factory({}, Path(folder)):
                    self.assertIsNot(legacy.build_model, old)
                    raise RuntimeError('fixture')
        self.assertIs(legacy.build_model, old)


if __name__ == '__main__':
    unittest.main()
