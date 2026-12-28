#!/usr/bin/env python3
"""Assemble a complete real+synthetic publication pool using hardlinks.

The generator fragments contain paths written by native Windows ComfyUI while
the publication pipeline runs in WSL.  This builder resolves those paths,
matches every fragment root to the authoritative real-only dataset by content
hash, hardlinks every image into one normalized pool, and delegates the final
schema-v2 merge/audit to :mod:`materialize_lineage_manifest`.

No filename is used to infer class or ancestry.  The output directory must not
exist and is published by one same-volume atomic rename only after the complete
lineage audit succeeds.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from lineage_cv import (
    attach_manifest_to_inventory,
    cache_sha256_for_file,
    collect_dataset_inventory,
    load_lineage_manifest,
    resolve_split_directories,
    sha256_file,
)
from materialize_lineage_manifest import materialize_manifest, resolve_fragment_path


def hardlink(source: Path, destination: Path) -> None:
    source = source.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256_file(source)
    os.link(source, destination)
    source_stat = source.stat()
    destination_stat = destination.stat()
    if source_stat.st_dev != destination_stat.st_dev or source_stat.st_ino != destination_stat.st_ino:
        raise RuntimeError(f"Destination is not a hardlink of its source: {destination}")
    cache_sha256_for_file(source, digest, source_stat)
    cache_sha256_for_file(destination, digest, destination_stat)


def load_fragment(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 2 or not isinstance(payload.get("records"), list):
        raise ValueError(f"Invalid schema-v2 generation fragment: {path}")
    if any(record.get("role") not in {"real", "synthetic"} for record in payload["records"]):
        raise ValueError(f"Generation fragment contains a non-generation role: {path}")
    return payload


def assemble_pool(
    real_root: Path,
    real_manifest_path: Path,
    fragment_paths: list[Path],
    output_root: Path,
) -> dict[str, Any]:
    real_root = real_root.expanduser().resolve()
    real_manifest_path = real_manifest_path.expanduser().resolve()
    fragment_paths = [path.expanduser().resolve() for path in fragment_paths]
    output_root = output_root.expanduser().resolve()
    if output_root.exists():
        raise FileExistsError(f"Publication pool output already exists: {output_root}")
    if not fragment_paths:
        raise ValueError("At least one generation fragment is required.")

    real_inventory = collect_dataset_inventory(real_root)
    real_manifest, real_runs, real_metadata = load_lineage_manifest(real_manifest_path, real_root)
    if real_runs:
        raise ValueError("The authoritative source manifest must be real-only.")
    real_records = attach_manifest_to_inventory(real_inventory, real_manifest)
    if set(real_records["role"].astype(str)) != {"real"}:
        raise ValueError("The authoritative source manifest must contain only real records.")

    real_by_hash: dict[str, Any] = {}
    for row in real_records.itertuples(index=False):
        digest = sha256_file(Path(str(row.path)))
        if digest in real_by_hash:
            raise ValueError("Authoritative real dataset contains byte-identical images.")
        real_by_hash[digest] = row

    loaded_fragments = [(path, load_fragment(path)) for path in fragment_paths]
    source_mapping: dict[str, Any] = {}
    fragment_real_sets: list[set[str]] = []
    for fragment_path, fragment in loaded_fragments:
        asserted_sources: set[str] = set()
        for record in fragment["records"]:
            if record["role"] != "real":
                continue
            source_path = resolve_fragment_path(
                fragment_path, real_root, str(record.get("path") or record.get("source_path"))
            )
            if not source_path.is_file():
                raise FileNotFoundError(f"Fragment real evidence is missing: {source_path}")
            authoritative = real_by_hash.get(sha256_file(source_path))
            if authoritative is None or str(authoritative.split) != "train":
                raise ValueError(
                    f"Fragment root is absent from the authoritative outer training split: {source_path}"
                )
            source_id = str(record.get("source_id", "")).strip()
            prior = source_mapping.get(source_id)
            if not source_id or (prior is not None and str(prior.path) != str(authoritative.path)):
                raise ValueError(f"Ambiguous fragment source_id={source_id!r}")
            source_mapping[source_id] = authoritative
            asserted_sources.add(str(authoritative.source_id))
        fragment_real_sets.append(asserted_sources)
    if not fragment_real_sets or any(values != fragment_real_sets[0] for values in fragment_real_sets[1:]):
        raise ValueError("LoRA and no-LoRA fragments do not assert the same real training universe.")
    authoritative_train_ids = set(
        real_records.loc[real_records["split"] == "train", "source_id"].astype(str)
    )
    if fragment_real_sets[0] != authoritative_train_ids:
        raise ValueError("Generation fragments do not cover every authoritative training source exactly.")

    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.building.", dir=output_root.parent)
    )
    try:
        split_roots = resolve_split_directories(real_root)
        linked_real = 0
        for row in real_records.sort_values("path").itertuples(index=False):
            source = Path(str(row.path)).resolve()
            relative = source.relative_to(split_roots[str(row.split)])
            hardlink(source, temporary_root / str(row.split) / relative)
            linked_real += 1

        linked_synthetic = 0
        seen_synthetic_hashes: set[str] = set()
        for fragment_index, (fragment_path, fragment) in enumerate(loaded_fragments):
            for record in fragment["records"]:
                if record["role"] != "synthetic":
                    continue
                source_id = str(record.get("source_id", ""))
                authoritative = source_mapping.get(source_id)
                if authoritative is None:
                    raise ValueError(f"Synthetic record references an unknown root: {source_id}")
                source = resolve_fragment_path(
                    fragment_path, real_root, str(record.get("path") or record.get("source_path"))
                )
                if not source.is_file():
                    raise FileNotFoundError(f"Generated PNG is missing: {source}")
                digest = sha256_file(source)
                if digest in seen_synthetic_hashes:
                    raise ValueError(f"Byte-identical synthetic output appears twice: {source}")
                seen_synthetic_hashes.add(digest)
                destination_name = f"g{fragment_index:02d}_{source.name}"
                destination = (
                    temporary_root
                    / "train"
                    / str(authoritative.class_name)
                    / destination_name
                )
                hardlink(source, destination)
                linked_synthetic += 1

        lineage_path = temporary_root / "lineage_manifest.json"
        lineage_audit = materialize_manifest(
            dataset_root=temporary_root,
            real_root=real_root,
            real_manifest_path=real_manifest_path,
            fragment_paths=fragment_paths,
            output_path=lineage_path,
        )
        audit = {
            "schema_version": 1,
            "output_root": str(output_root),
            "real_root": str(real_root),
            "real_manifest_path": str(real_manifest_path),
            "real_manifest_sha256": real_metadata["manifest_sha256"],
            "fragments": [
                {"path": str(path), "sha256": sha256_file(path)} for path in fragment_paths
            ],
            "real_image_count": linked_real,
            "synthetic_image_count": linked_synthetic,
            "hardlinks_verified": True,
            "lineage_manifest_sha256": lineage_audit["output_sha256"],
            "dataset_content_fingerprint": lineage_audit["dataset_content_fingerprint"],
        }
        (temporary_root / "pool_build_audit.json").write_text(
            json.dumps(audit, indent=2, ensure_ascii=True), encoding="utf-8"
        )
        os.replace(temporary_root, output_root)
        return audit
    except BaseException:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-root", required=True)
    parser.add_argument("--real-manifest", required=True)
    parser.add_argument("--fragment", action="append", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            assemble_pool(
                Path(args.real_root),
                Path(args.real_manifest),
                [Path(value) for value in args.fragment],
                Path(args.output_root),
            ),
            indent=2,
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
