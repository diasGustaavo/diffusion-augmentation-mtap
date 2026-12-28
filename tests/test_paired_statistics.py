from __future__ import annotations

import unittest

from paired_prediction_statistics import benjamini_hochberg, exact_mcnemar_p_value


class PairedStatisticsTests(unittest.TestCase):
    def test_exact_two_sided_mcnemar(self) -> None:
        result = exact_mcnemar_p_value(
            [True, True, True, False],
            [False, False, False, False],
        )
        self.assertEqual(result["discordant_pairs"], 3)
        self.assertEqual(result["exact_two_sided_p_value"], 0.25)

    def test_benjamini_hochberg_is_monotone_in_rank(self) -> None:
        adjusted = benjamini_hochberg([0.01, 0.04, 0.03])
        self.assertEqual(adjusted, [0.03, 0.04, 0.04])


if __name__ == "__main__":
    unittest.main()
