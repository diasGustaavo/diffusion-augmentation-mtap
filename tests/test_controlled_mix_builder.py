from __future__ import annotations

import unittest

from build_controlled_mix_dataset import optional_identifier, resolve_traditional_campaign


class TraditionalCampaignGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.recipe = "1" * 64
        self.implementation = "2" * 64
        common = {
            "recipe_sha256": self.recipe,
            "implementation_sha256": self.implementation,
            "implementation_revision": "traditional-materializer-v1",
            "base_seed": 42,
            "seed_derivation_revision": "sha256-base-source-index-v1",
            "software_versions": {"Pillow": "12.0.0", "numpy": "2.4.3"},
            "parameters": {
                "rotation_range_degrees": 5.0,
                "width_shift_range_fraction": 0.1,
                "height_shift_range_fraction": 0.1,
                "shear_range": 0.1,
                "zoom_range": 0.1,
                "horizontal_flip": True,
                "fill_mode": "nearest",
                "brightness_range": None,
                "contrast_range": None,
            },
        }
        self.registry = {"t0": dict(common), "t1": dict(common)}

    def test_hashes_are_required_and_exact_pair_is_the_only_selection(self) -> None:
        for recipe, implementation in (
            ("", self.implementation),
            (self.recipe, "bad"),
        ):
            with self.subTest(recipe=recipe, implementation=implementation):
                with self.assertRaisesRegex(ValueError, "64-character SHA-256"):
                    resolve_traditional_campaign(
                        self.registry,
                        requested=True,
                        recipe_sha256=recipe,
                        implementation_sha256=implementation,
                    )

        for recipe, implementation in (
            ("3" * 64, self.implementation),
            (self.recipe, "4" * 64),
        ):
            with self.subTest(recipe=recipe, implementation=implementation):
                with self.assertRaisesRegex(ValueError, "No materialized traditional descendants"):
                    resolve_traditional_campaign(
                        self.registry,
                        requested=True,
                        recipe_sha256=recipe,
                        implementation_sha256=implementation,
                    )

        selected, audit = resolve_traditional_campaign(
            self.registry,
            requested=True,
            recipe_sha256=self.recipe,
            implementation_sha256=self.implementation,
        )
        self.assertEqual(selected, {"t0", "t1"})
        self.assertEqual(audit["recipe_sha256"], self.recipe)
        self.assertEqual(audit["implementation_sha256"], self.implementation)
        self.assertIsNone(audit["parameters"]["brightness_range"])
        self.assertIsNone(audit["parameters"]["contrast_range"])

    def test_same_hash_pair_with_multiple_campaign_tuples_is_rejected(self) -> None:
        self.registry["t1"]["implementation_revision"] = "different-revision"
        with self.assertRaisesRegex(ValueError, "one unique"):
            resolve_traditional_campaign(
                self.registry,
                requested=True,
                recipe_sha256=self.recipe,
                implementation_sha256=self.implementation,
            )


class OptionalIdentifierTests(unittest.TestCase):
    def test_none_and_nan_are_normalized_to_none(self) -> None:
        self.assertIsNone(optional_identifier(None))
        self.assertIsNone(optional_identifier(float("nan")))

    def test_real_identifier_is_preserved_as_text(self) -> None:
        self.assertEqual(optional_identifier("generation:one"), "generation:one")


if __name__ == "__main__":
    unittest.main()
