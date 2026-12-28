"""Materialize one complete schema-v2 lineage manifest from audited fragments.

The real-only source manifest is authoritative for source IDs.  Real files are
matched into the target dataset by split-relative path and byte hash; every
non-real target file must be explicitly present in one generation fragment.
No filename heuristic is used to infer descendant ancestry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from typing import Any

from lineage_cv import (
    attach_manifest_to_inventory,
    collect_dataset_inventory,
    load_lineage_manifest,
    resolve_split_directories,
    sha256_file,
    validate_lineage,
)


_WINDOWS_DRIVE_PATH = re.compile(r"^([A-Za-z]):[\\\\/](.*)$")
_WSL_UNC_PATH = re.compile(
    r"^\\\\wsl(?:\.localhost|\$)\\[^\\]+\\(.*)$", re.IGNORECASE
)


def portable_path(raw_path: str) -> Path:
    """Resolve paths emitted on Windows when the audit runs inside WSL.

    Generation fragments are written by the native Windows ComfyUI process, so
    their evidence paths legitimately use drive letters.  Treating those
    strings as ordinary relative POSIX paths silently points inside the
    fragment directory.  Drive paths are mapped to WSL's standard ``/mnt/x``
    mount and ``\\\\wsl.localhost\\Distro`` paths are mapped back to ``/``.
    """

    raw = str(raw_path).strip()
    drive_match = _WINDOWS_DRIVE_PATH.fullmatch(raw)
    if os.name != "nt" and drive_match is not None:
        drive, remainder = drive_match.groups()
        windows_parts = PureWindowsPath(remainder).parts
        return Path("/mnt") / drive.lower() / Path(*windows_parts)
    unc_match = _WSL_UNC_PATH.fullmatch(raw)
    if os.name != "nt" and unc_match is not None:
        windows_parts = PureWindowsPath(unc_match.group(1)).parts
        return Path("/") / Path(*windows_parts)
    return Path(raw).expanduser()


@lru_cache(maxsize=None)
def _resolved_parent(raw_parent: str) -> Path:
    return Path(raw_parent).resolve()


def _resolve_with_cached_parent(path: Path) -> Path:
    """Resolve shared directory junctions once while retaining the file leaf."""

    return _resolved_parent(str(path.parent)) / path.name


def resolve_fragment_path(fragment_path: Path, dataset_root: Path, raw_path: str) -> Path:
    path = portable_path(raw_path)
    if path.is_absolute():
        return _resolve_with_cached_parent(path)
    dataset_candidate = _resolve_with_cached_parent(dataset_root / path)
    fragment_candidate = _resolve_with_cached_parent(fragment_path.parent / path)
    if dataset_candidate.exists() or not fragment_candidate.exists():
        return dataset_candidate
    return fragment_candidate


def canonical_object(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def merge_named_objects(
    destination: dict[str, dict[str, Any]],
    values: object,
    id_key: str,
    fragment_path: Path,
) -> None:
    if not isinstance(values, list):
        raise ValueError(f"Fragment {fragment_path} field must be a list: {id_key}")
    for value in values:
        if not isinstance(value, dict) or not str(value.get(id_key, "")).strip():
            raise ValueError(f"Fragment {fragment_path} has an invalid {id_key} object.")
        identifier = str(value[id_key])
        prior = destination.get(identifier)
        if prior is not None and canonical_object(prior) != canonical_object(value):
            raise ValueError(f"Conflicting {id_key}={identifier!r} across fragments.")
        destination[identifier] = dict(value)


def materialize_manifest(
    dataset_root: Path,
    real_root: Path,
    real_manifest_path: Path,
    fragment_paths: list[Path],
    output_path: Path,
) -> dict[str, Any]:
    dataset_root = dataset_root.expanduser().resolve()
    real_root = real_root.expanduser().resolve()
    real_manifest_path = real_manifest_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if not fragment_paths:
        fragment_paths = []

    real_inventory = collect_dataset_inventory(real_root)
    real_manifest_records, real_runs, real_metadata = load_lineage_manifest(real_manifest_path, real_root)
    if real_runs:
        raise ValueError("The authoritative real manifest must not contain generation runs.")
    real_records = attach_manifest_to_inventory(real_inventory, real_manifest_records)
    if set(real_records["role"].astype(str)) != {"real"}:
        raise ValueError("The authoritative real manifest must contain only real records.")

    target_inventory = collect_dataset_inventory(dataset_root)
    target_by_path = target_inventory.set_index("path", drop=False)
    real_splits = resolve_split_directories(real_root)
    target_splits = resolve_split_directories(dataset_root)
    combined_records: dict[str, dict[str, Any]] = {}
    real_target_paths: dict[str, str] = {}
    for row in real_records.itertuples(index=False):
        relative_in_split = Path(str(row.path)).relative_to(real_splits[str(row.split)])
        target_path = (target_splits[str(row.split)] / relative_in_split).resolve()
        if str(target_path) not in target_by_path.index:
            raise ValueError(f"Target dataset lacks authoritative real file: {target_path}")
        if sha256_file(Path(str(row.path))) != sha256_file(target_path):
            raise ValueError(f"Target real file bytes differ from authoritative source: {target_path}")
        relative_target_path = target_path.relative_to(dataset_root).as_posix()
        record = {
            "path": relative_target_path,
            "split": str(row.split),
            "class_name": str(row.class_name),
            "source_id": str(row.source_id),
            "role": "real",
            "source_path": relative_target_path,
            "generation_id": None,
            "traditional_id": None,
        }
        combined_records[str(target_path)] = record
        real_target_paths[str(row.source_id)] = relative_target_path

    target_hash_to_path: dict[str, Path] = {}
    target_content_rows: list[dict[str, str]] = []
    for target_path_raw in sorted(target_by_path.index.astype(str)):
        target_path = Path(target_path_raw)
        digest = sha256_file(target_path)
        if digest in target_hash_to_path:
            raise ValueError(
                f"Target contains byte-identical files and cannot be mapped uniquely: "
                f"{target_hash_to_path[digest]}, {target_path}"
            )
        target_hash_to_path[digest] = target_path
        target_content_rows.append(
            {"path": target_path.relative_to(dataset_root).as_posix(), "sha256": digest}
        )

    loaded_fragments: list[tuple[Path, dict[str, Any]]] = []
    fragment_hashes: list[dict[str, str]] = []
    for raw_fragment_path in fragment_paths:
        fragment_path = raw_fragment_path.expanduser().resolve()
        fragment = json.loads(fragment_path.read_text(encoding="utf-8"))
        if not isinstance(fragment, dict) or fragment.get("schema_version") != 2:
            raise ValueError(f"Fragment must be an object with schema_version=2: {fragment_path}")
        if set(fragment) - {
            "schema_version",
            "records",
            "adapters",
            "generation_runs",
            "traditional_runs",
            "dataset_condition",
        }:
            raise ValueError(f"Fragment contains unsupported top-level fields: {fragment_path}")
        loaded_fragments.append((fragment_path, fragment))
        fragment_hashes.append({"path": str(fragment_path), "sha256": sha256_file(fragment_path)})

    def record_digest(fragment_path: Path, raw_record: dict[str, Any]) -> str:
        declared = raw_record.get("target_sha256")
        declared_digest = None
        if declared is not None:
            if (
                not isinstance(declared, str)
                or len(declared) != 64
                or any(character not in "0123456789abcdefABCDEF" for character in declared)
            ):
                raise ValueError(f"Invalid target_sha256 in fragment record: {raw_record}")
            declared_digest = declared.lower()
        for key in ("path", "source_path"):
            raw_path = raw_record.get(key)
            if not isinstance(raw_path, str) or not raw_path:
                continue
            candidate = resolve_fragment_path(fragment_path, dataset_root, raw_path)
            if candidate.is_file():
                actual_digest = sha256_file(candidate)
                if declared_digest is not None and declared_digest != actual_digest:
                    raise ValueError(
                        f"Fragment target_sha256 disagrees with resolvable {key} bytes: {candidate}"
                    )
                return actual_digest
        raise ValueError(
            "Cannot independently hash fragment record source/target bytes; a declared hash alone "
            f"is not accepted: {raw_record}"
        )

    real_by_target_hash: dict[str, dict[str, Any]] = {
        sha256_file(dataset_root / record["path"]): record
        for record in combined_records.values()
    }
    source_id_aliases: dict[str, str] = {}
    class_aliases: dict[str, str] = {}
    reverse_class_aliases: dict[str, str] = {}
    for fragment_path, fragment in loaded_fragments:
        raw_records = fragment.get("records")
        if not isinstance(raw_records, list):
            raise ValueError(f"Fragment records must be a list: {fragment_path}")
        for raw_record in raw_records:
            if not isinstance(raw_record, dict) or str(raw_record.get("role", "")) != "real":
                continue
            authoritative = real_by_target_hash.get(record_digest(fragment_path, raw_record))
            if authoritative is None:
                raise ValueError(
                    f"Fragment real assertion bytes are absent from authoritative real dataset: {fragment_path}"
                )
            raw_source_id = str(raw_record.get("source_id", "")).strip()
            raw_class = str(raw_record.get("class_name", "")).strip()
            authoritative_source_id = str(authoritative["source_id"])
            authoritative_class = str(authoritative["class_name"])
            if (
                not raw_source_id
                or raw_record.get("generation_id") is not None
                or source_id_aliases.get(raw_source_id, authoritative_source_id) != authoritative_source_id
            ):
                raise ValueError(f"Fragment real source mapping is ambiguous: {fragment_path}")
            if (
                class_aliases.get(raw_class, authoritative_class) != authoritative_class
                or reverse_class_aliases.get(authoritative_class, raw_class) != raw_class
            ):
                raise ValueError(f"Fragment-to-dataset class mapping is not bijective: {fragment_path}")
            source_id_aliases[raw_source_id] = authoritative_source_id
            class_aliases[raw_class] = authoritative_class
            reverse_class_aliases[authoritative_class] = raw_class

    def remap_source_id(raw_source_id: object) -> str:
        source_id = str(raw_source_id).strip()
        mapped = source_id_aliases.get(source_id, source_id)
        if mapped not in real_target_paths:
            raise ValueError(f"Fragment references unmapped real source_id={source_id!r}.")
        return mapped

    def remap_class(raw_class: object) -> str:
        class_name = str(raw_class).strip()
        return class_aliases.get(class_name, class_name)

    adapters: dict[str, dict[str, Any]] = {}
    generation_runs: dict[str, dict[str, Any]] = {}
    traditional_runs: dict[str, dict[str, Any]] = {}
    dataset_conditions: list[dict[str, Any]] = []
    for fragment_path, fragment in loaded_fragments:
        raw_adapters = fragment.get("adapters", [])
        if not isinstance(raw_adapters, list):
            raise ValueError(f"Fragment adapters must be a list: {fragment_path}")
        normalized_adapters: list[dict[str, Any]] = []
        for raw_adapter in raw_adapters:
            if not isinstance(raw_adapter, dict):
                raise ValueError(f"Fragment has a non-object adapter: {fragment_path}")
            adapter = dict(raw_adapter)
            adapter["class_name"] = remap_class(adapter.get("class_name"))
            adapter["fit_source_ids"] = [
                remap_source_id(source_id) for source_id in adapter.get("fit_source_ids", [])
            ]
            for path_key, hash_key in (
                ("checkpoint_path", "checkpoint_sha256"),
                ("training_config_path", "training_config_sha256"),
                ("training_dataset_inventory_path", "training_dataset_inventory_sha256"),
            ):
                evidence_path_raw = adapter.get(path_key)
                if not evidence_path_raw:
                    continue
                evidence_path = resolve_fragment_path(
                    fragment_path, fragment_path.parent, str(evidence_path_raw)
                )
                if (
                    not evidence_path.is_file()
                    or sha256_file(evidence_path)
                    != str(adapter.get(hash_key, "")).lower()
                ):
                    raise ValueError(
                        f"Fragment adapter {path_key} is missing/hash-mismatched: {evidence_path}"
                    )
                adapter[path_key] = str(evidence_path)
            normalized_adapters.append(adapter)
        merge_named_objects(adapters, normalized_adapters, "adapter_id", fragment_path)
        raw_runs = fragment.get("generation_runs", [])
        if not isinstance(raw_runs, list):
            raise ValueError(f"Fragment generation_runs must be a list: {fragment_path}")
        normalized_runs: list[dict[str, Any]] = []
        for raw_run in raw_runs:
            if not isinstance(raw_run, dict):
                raise ValueError(f"Fragment has a non-object generation run: {fragment_path}")
            run = dict(raw_run)
            run["generator_fit_source_ids"] = [
                remap_source_id(source_id) for source_id in run.get("generator_fit_source_ids", [])
            ]
            if run.get("adapter_class_name") is not None:
                run["adapter_class_name"] = remap_class(run["adapter_class_name"])
            normalized_runs.append(run)
        merge_named_objects(generation_runs, normalized_runs, "generation_id", fragment_path)
        raw_traditional_runs = fragment.get("traditional_runs", [])
        if not isinstance(raw_traditional_runs, list):
            raise ValueError(f"Fragment traditional_runs must be a list: {fragment_path}")
        normalized_traditional_runs: list[dict[str, Any]] = []
        for raw_traditional_run in raw_traditional_runs:
            if not isinstance(raw_traditional_run, dict):
                raise ValueError(f"Fragment has a non-object traditional run: {fragment_path}")
            traditional_run = dict(raw_traditional_run)
            traditional_run["source_id"] = remap_source_id(
                traditional_run.get("source_id")
            )
            traditional_run["class_name"] = remap_class(
                traditional_run.get("class_name")
            )
            implementation_path_raw = traditional_run.get("implementation_path")
            if implementation_path_raw:
                implementation_path = resolve_fragment_path(
                    fragment_path, fragment_path.parent, str(implementation_path_raw)
                )
                if (
                    not implementation_path.is_file()
                    or sha256_file(implementation_path)
                    != str(traditional_run.get("implementation_sha256", "")).lower()
                ):
                    raise ValueError(
                        "Fragment traditional implementation is missing/hash-mismatched: "
                        f"{implementation_path}"
                    )
                traditional_run["implementation_path"] = str(implementation_path)
            normalized_traditional_runs.append(traditional_run)
        merge_named_objects(
            traditional_runs,
            normalized_traditional_runs,
            "traditional_id",
            fragment_path,
        )
        if fragment.get("dataset_condition") is not None:
            if not isinstance(fragment["dataset_condition"], dict):
                raise ValueError(f"Fragment dataset_condition must be an object: {fragment_path}")
            dataset_conditions.append(dict(fragment["dataset_condition"]))
        raw_records = fragment.get("records")
        if not isinstance(raw_records, list):
            raise ValueError(f"Fragment records must be a list: {fragment_path}")
        for raw_record in raw_records:
            if not isinstance(raw_record, dict):
                raise ValueError(f"Fragment has a non-object record: {fragment_path}")
            role = str(raw_record.get("role", ""))
            if role not in {"real", "synthetic", "traditional"}:
                raise ValueError(
                    f"Fragment record has unsupported role={role!r}: {fragment_path}"
                )
            if role == "real":
                continue
            if role == "traditional" and raw_record.get("generation_id") is not None:
                raise ValueError("Traditional records must set generation_id=null.")
            if role == "traditional" and not str(raw_record.get("traditional_id", "")).strip():
                raise ValueError("Traditional records must provide a non-empty traditional_id.")
            if role == "synthetic" and not str(raw_record.get("generation_id", "")).strip():
                raise ValueError("Synthetic records must provide a non-empty generation_id.")
            if role != "traditional" and raw_record.get("traditional_id") is not None:
                raise ValueError("Non-traditional records must set traditional_id=null.")
            source_id = remap_source_id(raw_record.get("source_id"))
            authoritative_class = combined_records[
                str(dataset_root / real_target_paths[source_id])
            ]["class_name"]
            if remap_class(raw_record.get("class_name")) != authoritative_class:
                raise ValueError(
                    "Fragment descendant class disagrees with its authoritative real source "
                    f"(possible class-swapped generation): {fragment_path}"
                )
            digest = record_digest(fragment_path, raw_record)
            resolved_path = target_hash_to_path.get(digest)
            if resolved_path is None:
                raise ValueError(f"Fragment record bytes are absent from target dataset: {fragment_path}")
            relative_path = resolved_path.relative_to(dataset_root).as_posix()
            normalized = dict(raw_record)
            normalized.pop("target_sha256", None)
            normalized["path"] = relative_path
            normalized["source_path"] = real_target_paths[source_id]
            normalized["source_id"] = source_id
            normalized["class_name"] = authoritative_class
            if role == "traditional":
                normalized["generation_id"] = None
            prior = combined_records.get(str(resolved_path))
            if prior is not None and canonical_object(prior) != canonical_object(normalized):
                raise ValueError(f"Conflicting lineage records for target path: {resolved_path}")
            combined_records[str(resolved_path)] = normalized

    missing_paths = sorted(set(target_by_path.index.astype(str)) - set(combined_records))
    extra_paths = sorted(set(combined_records) - set(target_by_path.index.astype(str)))
    if missing_paths or extra_paths:
        raise ValueError(
            "Combined manifest does not exactly cover the target dataset; "
            f"missing={missing_paths[:5]}, extra={extra_paths[:5]}."
        )

    build_identity = {
        "real_manifest_sha256": real_metadata["manifest_sha256"],
        "fragment_sha256": [item["sha256"] for item in fragment_hashes],
        "target_content": target_content_rows,
        "source_id_aliases": source_id_aliases,
        "class_aliases": class_aliases,
    }
    dataset_build_fingerprint = hashlib.sha256(
        canonical_object(build_identity).encode("utf-8")
    ).hexdigest()
    if dataset_conditions and any(
        canonical_object(condition) != canonical_object(dataset_conditions[0])
        for condition in dataset_conditions[1:]
    ):
        raise ValueError("Fragments declare conflicting dataset_condition objects.")
    payload = {
        "schema_version": 2,
        "parent_manifest_sha256": real_metadata["manifest_sha256"],
        "dataset_build_fingerprint": dataset_build_fingerprint,
        "records": [combined_records[path] for path in sorted(combined_records)],
        "adapters": [adapters[key] for key in sorted(adapters)],
        "generation_runs": [generation_runs[key] for key in sorted(generation_runs)],
        "traditional_runs": [traditional_runs[key] for key in sorted(traditional_runs)],
        **({"dataset_condition": dataset_conditions[0]} if dataset_conditions else {}),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary_path = Path(handle.name)
        json.dump(payload, handle, indent=2, ensure_ascii=True)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        manifest_records, runs, metadata = load_lineage_manifest(temporary_path, dataset_root)
        records = attach_manifest_to_inventory(target_inventory, manifest_records)
        lineage_audit = validate_lineage(records, runs, check_real_hashes=True)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return {
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
        "real_manifest_path": str(real_manifest_path),
        "real_manifest_sha256": real_metadata["manifest_sha256"],
        "fragments": fragment_hashes,
        "record_count": len(payload["records"]),
        "adapter_count": len(payload["adapters"]),
        "generation_run_count": len(payload["generation_runs"]),
        "traditional_run_count": len(payload["traditional_runs"]),
        "dataset_content_fingerprint": lineage_audit["dataset_content_fingerprint"],
        "validated_manifest_sha256_before_atomic_publish": metadata["manifest_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--real-root", required=True)
    parser.add_argument("--real-manifest", required=True)
    parser.add_argument("--fragment", action="append", default=[])
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    dataset_root = Path(args.dataset_root)
    output = Path(args.output) if args.output else dataset_root / "lineage_manifest.json"
    audit = materialize_manifest(
        dataset_root=dataset_root,
        real_root=Path(args.real_root),
        real_manifest_path=Path(args.real_manifest),
        fragment_paths=[Path(path) for path in args.fragment],
        output_path=output,
    )
    print(json.dumps(audit, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
