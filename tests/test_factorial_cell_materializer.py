from __future__ import annotations

import unittest

from scripts.materialize_factorial_cells import factorial_cell_arguments
from select_global_head import canonical_factor_matrix


class FactorialCellMaterializerTests(unittest.TestCase):
    def test_arguments_cover_the_frozen_matrix_with_exact_ratios(self) -> None:
        arguments = factorial_cell_arguments()
        factors = canonical_factor_matrix()
        self.assertEqual(set(arguments), set(factors))
        for semantic, cell_factors in factors.items():
            args = arguments[semantic]
            ratio = int(cell_factors["ratio"].split(":", 1)[0])
            if semantic == "real_only":
                self.assertEqual(args["synthetic_per_source"], 0)
                self.assertEqual(args["traditional_per_source"], 0)
            elif semantic.startswith("traditional_"):
                self.assertEqual(args["synthetic_per_source"], 0)
                self.assertEqual(args["traditional_per_source"], ratio)
            elif semantic.startswith("control_50_50_"):
                self.assertEqual(args["total_added_per_source"], ratio)
                self.assertEqual(args["synthetic_fraction"], 0.5)
                self.assertEqual(args["adapter_condition"], "lora")
            else:
                self.assertEqual(args["synthetic_per_source"], ratio)
                self.assertEqual(
                    args["adapter_condition"], cell_factors["adapter_condition"]
                )
                self.assertEqual(args["generation_ratio"], "10:1")


if __name__ == "__main__":
    unittest.main()
