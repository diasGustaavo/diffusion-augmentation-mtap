import unittest

import numpy as np

from paired_prediction_statistics import ensemble_mean_matches


class EnsemblePrecisionTests(unittest.TestCase):
    def test_float32_producer_promoted_for_storage(self):
        folds = np.random.default_rng(42).random((5, 190, 5)).astype(np.float32)
        mean = folds.mean(axis=0).astype(np.float64)
        self.assertTrue(ensemble_mean_matches(mean, folds.astype(np.float64)))
        changed = mean.copy()
        changed[0, 0] += 1e-8
        self.assertFalse(ensemble_mean_matches(changed, folds.astype(np.float64)))

    def test_float64_producer(self):
        folds = np.random.default_rng(42).random((5, 190, 5))
        self.assertTrue(ensemble_mean_matches(folds.mean(axis=0), folds))
        self.assertFalse(ensemble_mean_matches(folds.astype(np.float32).mean(axis=0), folds))


if __name__ == '__main__':
    unittest.main()
