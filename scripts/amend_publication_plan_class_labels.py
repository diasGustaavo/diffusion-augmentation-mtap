#!/usr/bin/env python3
"""Audit and apply the v4 generalist class-label clerical amendment.

Only the numeric directory prefixes in the frozen generalist count keys are
removed. Original metadata are archived before the plan and the already
completed architecture runs are rebound to the amended plan hash. Model files,
predictions, metrics, and experimental factors are never rewritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import zipfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from experiment_protocol import classifier_code_fingerprint, dependency_versions

PLAN_DIR = Path("/home/guga/publication_v4_plan")
PLAN_PATH = PLAN_DIR / "selection_plan_v4.json"
AUDIT_PATH = PLAN_DIR / "campaign_audit.json"
ARCH_ROOT = Path("/home/guga/publication_v4_checkpoints/dissertation-corrected-v4/architecture")
GENERALIST_ROOT = ARCH_ROOT.parent / "generalist"
ORIGINAL_PLAN_SHA256 = "28342541bfd793c019a0cb6bff8360e548db18ba60658ebe8461c1b5c3d25123"
ARCHIVE_PATH = PLAN_DIR / "generalist_class_label_amendment_original_metadata.zip"
AMENDMENT_PATH = PLAN_DIR / "generalist_class_label_amendment.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def encoded_json(payload) -> bytes:
    return json.dumps(payload, indent=2, ensure_ascii=True).encode("utf-8")


def write_bytes_atomic(path: Path, content: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def run_fingerprint(artifact: dict, plan_hash: str, versions: dict, code_hash: str) -> str:
    config = dict(artifact["config"])
    for key in ("output_dir", "evaluate_test", "post_selection_sensitivity", "global_head_selection_path"):
        config.pop(key, None)
    assert Path(config.pop("selection_plan_path")).resolve() == PLAN_PATH
    config["selection_plan_sha256"] = plan_hash
    config["lineage_fingerprint"] = artifact["lineage_audit_fingerprint"]
    config["classifier_code_fingerprint"] = code_hash
    config["dependency_versions"] = versions
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_bytes(canonical.encode("utf-8"))


def prepare() -> tuple[dict[Path, bytes], dict]:
    old_plan_bytes = PLAN_PATH.read_bytes()
    old_plan_hash = sha256_bytes(old_plan_bytes)
    if old_plan_hash != ORIGINAL_PLAN_SHA256:
        raise RuntimeError(f"Frozen plan hash changed: {old_plan_hash}")
    if ARCHIVE_PATH.exists() or AMENDMENT_PATH.exists():
        raise RuntimeError("An amendment archive or record already exists; inspect it before retrying.")
    if list(GENERALIST_ROOT.rglob("artifacts_summary.json")):
        raise RuntimeError("Generalist validation artifacts already exist; amendment is no longer pre-validation.")
    if list(ARCH_ROOT.rglob("artifacts_summary_test.json")):
        raise RuntimeError("Architecture test inference already exists; amendment is no longer pre-test.")

    plan = json.loads(old_plan_bytes)
    generalist = [item for item in plan["datasets"] if item["dataset_id"] == "generalist"]
    if len(generalist) != 1:
        raise RuntimeError("Expected exactly one generalist dataset in the frozen plan.")
    counts = generalist[0]["expected_real_source_counts_by_split_class"]
    mapping: dict[str, str] = {}
    for split, by_class in counts.items():
        for old_name in by_class:
            new_name = re.sub(r"^\s*\d+\s*-\s*", "", old_name).strip()
            if old_name == new_name or not new_name:
                raise RuntimeError(f"Unexpected class label in {split}: {old_name!r}")
            if old_name in mapping and mapping[old_name] != new_name:
                raise RuntimeError("Class-name normalization is inconsistent between splits.")
            mapping[old_name] = new_name
    if len(mapping) != 10 or len(set(mapping.values())) != 10:
        raise RuntimeError("Expected ten distinct generalist class labels after normalization.")
    if set(counts) != {"train", "val", "test"}:
        raise RuntimeError("Unexpected real-source split keys.")
    for split, by_class in counts.items():
        if set(by_class) != set(mapping):
            raise RuntimeError(f"Class universe differs in split {split}.")
        if set(by_class.values()) != {dict(train=25, val=17, test=8)[split]}:
            raise RuntimeError(f"Unexpected class counts in split {split}.")
    generalist[0]["expected_real_source_counts_by_split_class"] = {
        split: {mapping[name]: count for name, count in by_class.items()}
        for split, by_class in counts.items()
    }
    new_plan_bytes = encoded_json(plan)
    new_plan_hash = sha256_bytes(new_plan_bytes)
    if new_plan_hash == old_plan_hash:
        raise RuntimeError("Amended plan hash did not change.")

    updates: dict[Path, bytes] = {PLAN_PATH: new_plan_bytes}
    campaign_audit = read_json(AUDIT_PATH)
    if campaign_audit["selection_plan_sha256"] != old_plan_hash:
        raise RuntimeError("Campaign audit does not match the original plan.")
    campaign_audit["selection_plan_sha256"] = new_plan_hash
    campaign_audit["class_label_amendment_record"] = str(AMENDMENT_PATH)
    updates[AUDIT_PATH] = encoded_json(campaign_audit)

    artifacts = sorted(ARCH_ROOT.rglob("artifacts_summary.json"))
    if len(artifacts) != 126:
        raise RuntimeError(f"Expected 126 completed architecture artifacts; found {len(artifacts)}.")
    versions = dependency_versions()
    code_hash = classifier_code_fingerprint()
    checkpoint_count = 0
    for artifact_path in artifacts:
        artifact = read_json(artifact_path)
        old_fingerprint = run_fingerprint(artifact, old_plan_hash, versions, code_hash)
        if artifact.get("interrupted") is not False or artifact["run_fingerprint"] != old_fingerprint:
            raise RuntimeError(f"Original run fingerprint/completion invalid: {artifact_path}")
        predeclaration = artifact["selection_predeclaration"]
        if predeclaration["plan_sha256"] != old_plan_hash or predeclaration["dataset_id"] != "architecture":
            raise RuntimeError(f"Unexpected predeclaration: {artifact_path}")
        new_fingerprint = run_fingerprint(artifact, new_plan_hash, versions, code_hash)
        fold_results_path = artifact_path.parent / "fold_results.json"
        fold_results = read_json(fold_results_path)
        if fold_results != artifact["fold_summaries"] or len(fold_results) != 5:
            raise RuntimeError(f"Fold results disagree with artifact: {artifact_path}")
        for fold in range(1, 6):
            fold_summary = artifact["fold_summaries"][fold - 1]
            if fold_summary["fold"] != fold or fold_summary["run_fingerprint"] != old_fingerprint:
                raise RuntimeError(f"Fold summary mismatch: {artifact_path} fold {fold}")
            checkpoint_path = artifact_path.parent / f"fold_{fold}" / "best_model.keras"
            if (str(checkpoint_path) != fold_summary["model_path"]
                or checkpoint_path.stat().st_size != fold_summary["checkpoint_size_bytes"]
                or sha256_file(checkpoint_path) != fold_summary["checkpoint_sha256"]):
                raise RuntimeError(f"Checkpoint evidence mismatch: {checkpoint_path}")
            checkpoint_count += 1
            state_path = checkpoint_path.parent / "fold_state.json"
            state = read_json(state_path)
            if (state["status"] != "completed" or state["run_fingerprint"] != old_fingerprint
                or state["summary"] != fold_summary):
                raise RuntimeError(f"Original fold state mismatch: {state_path}")
            state["run_fingerprint"] = new_fingerprint
            state["summary"]["run_fingerprint"] = new_fingerprint
            updates[state_path] = encoded_json(state)
            fold_summary["run_fingerprint"] = new_fingerprint
            fold_results[fold - 1]["run_fingerprint"] = new_fingerprint
        artifact["run_fingerprint"] = new_fingerprint
        predeclaration["original_plan_sha256"] = old_plan_hash
        predeclaration["plan_sha256"] = new_plan_hash
        predeclaration["clerical_amendment_record"] = str(AMENDMENT_PATH)
        updates[artifact_path] = encoded_json(artifact)
        updates[fold_results_path] = encoded_json(fold_results)

    details = {
        "schema_version": 1,
        "amendment_type": "clerical_generalist_class_display_labels_only",
        "reason": "Generalist manifest directory labels contain numeric prefixes, while the frozen classifier reports display labels without those prefixes.",
        "original_plan_sha256": old_plan_hash,
        "amended_plan_sha256": new_plan_hash,
        "class_label_mapping": mapping,
        "architecture_validation_artifact_count": len(artifacts),
        "architecture_checkpoint_count_verified": checkpoint_count,
        "generalist_validation_artifact_count_before_amendment": 0,
        "test_artifact_count_before_amendment": 0,
        "metadata_file_count": len(updates),
        "model_predictions_metrics_factors_and_hyperparameters_changed": False,
    }
    return updates, details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Archive originals and apply the checked amendment")
    args = parser.parse_args()
    updates, details = prepare()
    print(json.dumps({**details, "mode": "apply" if args.apply else "dry_run"}, indent=2))
    if not args.apply:
        return

    original_hashes = {}
    with zipfile.ZipFile(ARCHIVE_PATH, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(updates):
            original = path.read_bytes()
            original_hashes[str(path)] = sha256_bytes(original)
            archive.writestr(str(path.relative_to(Path("/home/guga"))), original)
    amendment = {
        **details,
        "applied_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_metadata_archive": str(ARCHIVE_PATH),
        "original_metadata_archive_sha256": sha256_file(ARCHIVE_PATH),
        "original_file_sha256_by_path": original_hashes,
        "amended_file_sha256_by_path": {str(path): sha256_bytes(content) for path, content in updates.items()},
    }
    for path, content in updates.items():
        if sha256_file(path) != original_hashes[str(path)]:
            raise RuntimeError(f"Metadata changed during amendment: {path}")
        write_bytes_atomic(path, content)
    write_bytes_atomic(AMENDMENT_PATH, encoded_json(amendment))
    for path, digest in amendment["amended_file_sha256_by_path"].items():
        if sha256_file(Path(path)) != digest:
            raise RuntimeError(f"Post-amendment verification failed: {path}")
    print(f"Applied and verified amendment: {AMENDMENT_PATH}")


if __name__ == "__main__":
    main()
