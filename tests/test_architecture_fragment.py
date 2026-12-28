from __future__ import annotations

import unittest

from materialize_architecture_lora_fragment import validate_eclectic_retry_allow_list


class ArchitectureFragmentTests(unittest.TestCase):
    def test_eclectic_retry_allow_list_is_explicit(self) -> None:
        valid = {
            "eclectic_00001_.png",
            "eclectic_01141_.png",
            "eclectic_01142_.png",
        }
        validate_eclectic_retry_allow_list(valid)
        with self.assertRaisesRegex(ValueError, "Eclectic deduplication changed"):
            validate_eclectic_retry_allow_list(valid | {"eclectic_01023_.png"})
        with self.assertRaisesRegex(ValueError, "Eclectic deduplication changed"):
            validate_eclectic_retry_allow_list(valid - {"eclectic_01142_.png"})


if __name__ == "__main__":
    unittest.main()
