from __future__ import annotations

import unittest
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from scripts.generation_diagnostics import (
    SyntheticGroup, coalesce_execution_cohorts, main, validate_full_pool_contract,
)


def make_group(adapter_condition: str) -> SyntheticGroup:
    source_ids = tuple(source for source in ("s0", "s1") for _ in range(10))
    slots = tuple(f"{source}:slot:{slot:02d}" for source in ("s0", "s1") for slot in range(10))
    seeds = tuple(1000 + index for index in range(20))
    return SyntheticGroup(
        adapter_condition=adapter_condition,
        pool_id=f"pool-{adapter_condition}",
        pool_ratio="10:1",
        base_model_sha256="1" * 64,
        text_encoder_sha256="2" * 64,
        vae_sha256="3" * 64,
        paths=tuple(Path(f"/{adapter_condition}/{index}.png") for index in range(20)),
        source_ids=source_ids,
        generation_ids=tuple(f"{adapter_condition}:{index}" for index in range(20)),
        generation_seeds=seeds,
        caption_seeds=tuple(seed + 100 for seed in seeds),
        generation_slot_ids=slots,
        generation_intent_sha256s=tuple(
            f"{index:064x}" for index in range(20)
        ),
        guidances=(3.5,) * 20,
        steps=(20,) * 20,
        samplers=("euler",) * 20,
        schedulers=("simple",) * 20,
    )


class GenerationDiagnosticsContractTests(unittest.TestCase):
    def test_retry_cohorts_form_one_condition_without_losing_provenance(self) -> None:
        components = ("10:1", "base", "text", "vae")
        inputs = {
            ("lora", "lora-full", *components): ["l0", "l1"],
            ("no_lora", "first-controller", *components): ["n0"],
            ("no_lora", "retry-controller", *components): ["n1"],
        }
        merged, audit = coalesce_execution_cohorts(inputs)
        self.assertEqual(len(merged), 2)
        no_lora_key = next(key for key in merged if key[0] == "no_lora")
        self.assertEqual(merged[no_lora_key], ["n0", "n1"])
        self.assertEqual(audit[f"no_lora:{no_lora_key[1]}"], {
            "first-controller": 1, "retry-controller": 1,
        })
        self.assertEqual(coalesce_execution_cohorts(dict(reversed(list(inputs.items())))),
                         (merged, audit))
        changed = dict(inputs)
        changed[("no_lora", "different-model", "10:1", "other-base", "text", "vae")] = ["bad"]
        self.assertEqual(len(coalesce_execution_cohorts(changed)[0]), 3)

    def test_exact_two_pool_pairing_contract_and_negative_mutations(self) -> None:
        lora = make_group("lora")
        no_lora = make_group("no_lora")
        expected = {lora.key: 20, no_lora.key: 20}
        audit = validate_full_pool_contract((lora, no_lora), expected)
        self.assertEqual(audit["full_pool_ratio"], "10:1")
        self.assertTrue(audit["source_slot_noise_caption_intent_settings_equal"])
        self.assertEqual(audit["pairing_record_count"], 20)
        self.assertEqual(len(audit["pairing_inventory_sha256"]), 64)

        paired_mutations = {
            "source_ids": ("different-source", *no_lora.source_ids[1:]),
            "generation_slot_ids": ("different-slot", *no_lora.generation_slot_ids[1:]),
            "generation_seeds": (no_lora.generation_seeds[0] + 1, *no_lora.generation_seeds[1:]),
            "caption_seeds": (no_lora.caption_seeds[0] + 1, *no_lora.caption_seeds[1:]),
            "generation_intent_sha256s": ("f" * 64, *no_lora.generation_intent_sha256s[1:]),
            "guidances": (4.0, *no_lora.guidances[1:]),
            "steps": (21, *no_lora.steps[1:]),
            "samplers": ("heun", *no_lora.samplers[1:]),
            "schedulers": ("normal", *no_lora.schedulers[1:]),
        }
        for field, values in paired_mutations.items():
            with self.subTest(paired_field=field):
                changed = replace(no_lora, **{field: values})
                with self.assertRaisesRegex(ValueError, "noise/caption seed"):
                    validate_full_pool_contract((lora, changed), {lora.key: 20, changed.key: 20})

        for component in ("base_model_sha256", "text_encoder_sha256", "vae_sha256"):
            with self.subTest(component=component):
                changed = replace(no_lora, **{component: "9" * 64})
                with self.assertRaisesRegex(ValueError, "base-model"):
                    validate_full_pool_contract((lora, changed), {lora.key: 20, changed.key: 20})

        with self.subTest("missing predeclaration"):
            with self.assertRaisesRegex(ValueError, "predeclared full pools"):
                validate_full_pool_contract((lora, no_lora), {lora.key: 20})

        with self.subTest("single condition"):
            with self.assertRaisesRegex(ValueError, "exactly two full pools"):
                validate_full_pool_contract((lora,), {lora.key: 20})

        with self.subTest("unequal synthetic N"):
            truncated = replace(
                no_lora,
                **{
                    field: getattr(no_lora, field)[:-1]
                    for field in (
                        "paths",
                        "source_ids",
                        "generation_ids",
                        "generation_seeds",
                        "caption_seeds",
                        "generation_slot_ids",
                        "generation_intent_sha256s",
                        "guidances",
                        "steps",
                        "samplers",
                        "schedulers",
                    )
                },
            )
            with self.assertRaisesRegex(ValueError, "identical synthetic N"):
                validate_full_pool_contract((lora, truncated), {lora.key: 20, truncated.key: 19})

        with self.subTest("non-full ratio"):
            changed = replace(no_lora, pool_ratio="5:1")
            with self.assertRaisesRegex(ValueError, "complete 10:1"):
                validate_full_pool_contract((lora, changed), {lora.key: 20, changed.key: 20})

        with self.subTest("invalid adapter set"):
            changed = replace(no_lora, adapter_condition="lora")
            with self.assertRaisesRegex(ValueError, "exactly two full pools"):
                validate_full_pool_contract((lora, changed), {lora.key: 20, changed.key: 20})

    def test_inception_weight_sha_is_validated_before_model_construction(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest = root / "lineage_manifest.json"
            manifest.write_text("{}", encoding="utf-8")
            weights = root / "weights.h5"
            weights.write_bytes(b"weights")
            common_args = [
                "generation_diagnostics.py",
                "--manifest",
                str(manifest),
                "--dataset-root",
                str(root),
                "--output-dir",
                str(root / "output"),
                "--inception-weights",
                str(weights),
                "--expected-group",
                "lora:pool-lora=20",
                "--expected-group",
                "no_lora:pool-no_lora=20",
            ]
            with patch.object(sys, "argv", [*common_args, "--expected-inception-sha256", "bad"]):
                with self.assertRaisesRegex(ValueError, "64 hexadecimal"):
                    main()
            with patch.object(
                sys,
                "argv",
                [*common_args, "--expected-inception-sha256", "0" * 64],
            ):
                with self.assertRaisesRegex(ValueError, "weights bytes do not match"):
                    main()


if __name__ == "__main__":
    unittest.main()
