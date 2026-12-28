from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from paired_prediction_statistics import load_test_predictions
from scripts.aggregate_authorized_results import wilson_interval
from select_global_head import (
    canonical_payload_sha256,
    current_classifier_code_fingerprint,
    load_selection_certificate,
)
from variant_protocol import VARIANT_SPECS_BY_NAME


class PublicationAggregationTests(unittest.TestCase):
    def test_wilson_interval_contains_observed_accuracy(self) -> None:
        lower, upper = wilson_interval(84, 100)
        self.assertLess(lower, 0.84)
        self.assertGreater(upper, 0.84)

    def test_v3_or_incomplete_test_artifact_is_rejected_before_publication(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            artifact = root / "artifacts_summary_test.json"
            artifact.write_text(
                json.dumps(
                    {
                        "interrupted": False,
                        "config": {"protocol_revision": "2026-08-25-lineage-safe-v3"},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "incomplete, stale, or not current"):
                load_test_predictions(artifact, root / "missing-selection.json", "dataset")

    def test_certificate_that_used_test_metrics_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            import select_global_head

            payload = {
                "schema_version": 2,
                "selection_uses_test_metrics": True,
                "classifier_code_fingerprint": current_classifier_code_fingerprint(),
                "selector_code_sha256": hashlib.sha256(
                    Path(select_global_head.__file__).read_bytes()
                ).hexdigest(),
                "plan_path": str(root / "plan.json"),
                "plan_sha256": "0" * 64,
                "head_order": list(VARIANT_SPECS_BY_NAME),
                "datasets": [],
            }
            payload["certificate_payload_sha256"] = canonical_payload_sha256(payload)
            selection = root / "selection.json"
            selection.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not certified test-blind"):
                load_selection_certificate(selection)


if __name__ == "__main__":
    unittest.main()
