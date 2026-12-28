"""Explicit operational amendments; frozen scientific plans remain untouched."""
import hashlib
import json
from pathlib import Path

ALLOWED = {"backbone_training.py", "scripts/run_backbone_campaign.py"}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_runtime(plan_path, plan, workspace):
    revision_path = Path(plan_path).parent / "runtime_revision.json"
    revision = json.loads(revision_path.read_text()) if revision_path.exists() else {}
    for name, expected in plan["code_hashes"].items():
        actual = file_hash(Path(workspace) / name)
        if actual == expected:
            continue
        change = revision.get("changes", {}).get(name, {})
        if (name not in ALLOWED or revision.get("scientific_changes") is not False
                or file_hash(plan_path) not in revision.get("plan_hashes", [])
                or change.get("original_sha256") != expected
                or change.get("current_sha256") != actual
                or file_hash(change.get("archive_path", "/nonexistent")) != expected):
            raise ValueError(f"Frozen code changed without valid operational amendment: {name}")
    if revision:
        for name, expected in revision.get("support_code_hashes", {}).items():
            if file_hash(Path(workspace) / name) != expected:
                raise ValueError(f"Operational support code changed: {name}")
