from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

from lineage_cv import (
    attach_manifest_to_inventory,
    cache_sha256_for_file,
    collect_dataset_inventory,
    load_lineage_manifest,
    resolve_split_directories,
    sha256_file,
    validate_lineage,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create an augmented dataset with a controlled mix of original and synthetic images."
    )
    parser.add_argument("--workspace-root", default=".")
    parser.add_argument("--original-root", default="datasets/original")
    parser.add_argument("--augmented-root", default="datasets/augmented")
    parser.add_argument("--output-root", default="datasets/augmented_controlled_mix")
    ratio_group = parser.add_mutually_exclusive_group()
    ratio_group.add_argument(
        "--synthetic-per-source",
        type=int,
        default=None,
        help="Select exactly this many synthetic descendants for every real training source.",
    )
    parser.add_argument("--traditional-per-source", type=int, default=0)
    parser.add_argument(
        "--traditional-recipe-sha256",
        default="",
        help="Required when selecting materialized traditional descendants; freezes the exact recipe.",
    )
    parser.add_argument(
        "--traditional-implementation-sha256",
        default="",
        help="Required with traditional descendants; freezes the materializer implementation bytes.",
    )
    parser.add_argument(
        "--total-added-per-source",
        type=int,
        default=None,
        help="Fix total materialized descendants per source; use with --synthetic-fraction for controls.",
    )
    parser.add_argument(
        "--materialization-mode",
        choices=["hardlink"],
        default="hardlink",
        help="Only hardlink is accepted: controlled cells must not duplicate image bytes.",
    )
    parser.add_argument("--synthetic-fraction", type=float, default=0.5)
    parser.add_argument(
        "--adapter-condition",
        default="",
        help="Required when augmented-root contains synthetic runs from more than one adapter condition.",
    )
    parser.add_argument(
        "--generation-id-prefix",
        default="",
        help="Optional explicit campaign/run prefix used to filter synthetic candidates.",
    )
    parser.add_argument(
        "--generation-ratio",
        default="",
        help="Optional generation pool_ratio required for selected synthetic runs (for example 10:1).",
    )
    parser.add_argument(
        "--cell-id",
        default="",
        help="Frozen factorial cell identifier; defaults deterministically to output-root basename.",
    )
    ratio_group.add_argument(
        "--synthetic-per-class",
        type=int,
        default=None,
        help="Deprecated compatibility input; must imply the same integer per-source ratio in every class.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--augmented-lineage-manifest",
        default="",
        help="Strict lineage manifest for augmented-root; defaults to augmented-root/lineage_manifest.json.",
    )
    return parser.parse_args()


def resolve_path(workspace_root: Path, raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = workspace_root / path
    return path.resolve()


def inventory_content_fingerprint(inventory) -> str:
    rows = [
        {
            "path": str(row.path),
            "split": str(row.split),
            "class_name": str(row.class_name),
            "sha256": sha256_file(row.path),
        }
        for row in inventory.sort_values("path").itertuples(index=False)
    ]
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def materialize_hardlink(src_path: Path, dst_path: Path) -> None:
    if dst_path.exists():
        raise ValueError(f"Hardlink destination already exists: {dst_path}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256_file(src_path)
    try:
        os.link(src_path, dst_path)
    except OSError as error:
        raise RuntimeError(
            f"Could not hardlink {src_path} -> {dst_path}; cross-volume copying is forbidden."
        ) from error
    source_stat = src_path.stat()
    destination_stat = dst_path.stat()
    if (
        source_stat.st_dev != destination_stat.st_dev
        or source_stat.st_ino != destination_stat.st_ino
    ):
        raise RuntimeError(f"Materialized file is not a byte-identical hardlink: {dst_path}")
    cache_sha256_for_file(src_path, digest, source_stat)
    cache_sha256_for_file(dst_path, digest, destination_stat)
    if sha256_file(src_path) != digest or sha256_file(dst_path) != digest:
        raise RuntimeError(f"Materialized hardlink digest changed unexpectedly: {dst_path}")


def write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, indent=2, ensure_ascii=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def copy_split(src_root: Path, dst_root: Path) -> None:
    for src_path in sorted(src_root.rglob("*")):
        if src_path.is_dir():
            continue
        relative = src_path.relative_to(src_root)
        dst_path = dst_root / relative
        materialize_hardlink(src_path, dst_path)


def ratio_string(numerator: int, denominator: int) -> str:
    if denominator <= 0 or numerator < 0:
        raise ValueError("A scientific ratio requires denominator > 0 and numerator >= 0.")
    if numerator % denominator == 0:
        return f"{numerator // denominator}:1"
    rendered = f"{numerator / denominator:.12f}".rstrip("0").rstrip(".")
    return f"{rendered}:1"


def optional_identifier(value: object) -> str | None:
    """Normalize optional identifiers after pandas has coerced None to float NaN."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return str(value)


def deterministic_candidate_order(
    candidates: list[Path],
    records_by_path,
    seed: int,
    source_id: str,
    role: str,
    generation_runs: dict[str, object] | None = None,
) -> list[Path]:
    def key(path: Path) -> tuple[str, str]:
        row = records_by_path.loc[str(path.resolve())]
        if role == "synthetic":
            generation_id = str(row["generation_id"])
            if generation_runs is None or generation_id not in generation_runs:
                raise ValueError(f"Synthetic candidate lacks generation metadata: {path}")
            run = generation_runs[generation_id]
            identity = json.dumps(
                {
                    "generation_slot_id": run.generation_slot_id,
                    "generation_intent_sha256": run.generation_intent_sha256,
                    "generation_seed": run.generation_seed,
                    "caption_seed": run.caption_seed,
                    "guidance": run.guidance,
                    "steps": run.steps,
                    "sampler": run.sampler,
                    "scheduler": run.scheduler,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        else:
            identity = str(row["traditional_id"])
        digest = hashlib.sha256(
            f"{seed}:{source_id}:{role}:{identity}".encode("utf-8")
        ).hexdigest()
        return digest, path.as_posix()

    ordered = sorted(candidates, key=key)
    ordering_keys = [key(path)[0] for path in ordered]
    if len(ordering_keys) != len(set(ordering_keys)):
        raise ValueError(f"{source_id}: duplicate {role} condition-independent selection slots.")
    if len(ordered) >= 10:
        prefixes = [set(ordered[:count]) for count in (2, 5, 10)]
        if not prefixes[0] < prefixes[1] < prefixes[2]:
            raise AssertionError(f"Deterministic {role} prefixes do not satisfy 2 subset 5 subset 10.")
    return ordered


def resolve_traditional_campaign(
    traditional_run_registry: dict[str, dict[str, object]],
    *,
    requested: bool,
    recipe_sha256: str,
    implementation_sha256: str,
) -> tuple[set[str], dict[str, object] | None]:
    recipe_sha256 = recipe_sha256.strip().lower()
    implementation_sha256 = implementation_sha256.strip().lower()
    if not requested:
        return set(), None
    for label, digest in (
        ("--traditional-recipe-sha256", recipe_sha256),
        ("--traditional-implementation-sha256", implementation_sha256),
    ):
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"{label} must freeze an explicit 64-character SHA-256 digest.")
    matching_ids = {
        traditional_id
        for traditional_id, run in traditional_run_registry.items()
        if str(run.get("recipe_sha256", "")).lower() == recipe_sha256
        and str(run.get("implementation_sha256", "")).lower() == implementation_sha256
    }
    if not matching_ids:
        raise ValueError(
            "No materialized traditional descendants match the explicitly frozen "
            "recipe+implementation campaign hashes."
        )
    campaign_tuples = {
        json.dumps(
            {
                "recipe_sha256": str(run["recipe_sha256"]).lower(),
                "implementation_sha256": str(run["implementation_sha256"]).lower(),
                "implementation_revision": str(run["implementation_revision"]),
                "base_seed": int(run["base_seed"]),
                "seed_derivation_revision": str(run["seed_derivation_revision"]),
                "software_versions": run["software_versions"],
                "parameters": run["parameters"],
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        for traditional_id, run in traditional_run_registry.items()
        if traditional_id in matching_ids
    }
    if len(campaign_tuples) != 1:
        raise ValueError(
            "Traditional candidates matching the requested hashes do not form one unique "
            "recipe/implementation/revision/software campaign."
        )
    return matching_ids, json.loads(next(iter(campaign_tuples)))


def build_controlled_mix_dataset(args: argparse.Namespace) -> dict[str, object]:
    workspace_root = Path(args.workspace_root).expanduser().resolve()
    original_root = resolve_path(workspace_root, args.original_root)
    augmented_root = resolve_path(workspace_root, args.augmented_root)
    output_root = resolve_path(workspace_root, args.output_root)

    augmented_lineage_manifest = getattr(args, "augmented_lineage_manifest", "")
    augmented_manifest_path = (
        resolve_path(workspace_root, augmented_lineage_manifest)
        if augmented_lineage_manifest
        else augmented_root / "lineage_manifest.json"
    )
    if not augmented_manifest_path.is_file():
        raise FileNotFoundError(
            "A strict augmented lineage manifest is required. Existing synthetic filenames do not encode "
            f"their real source or LoRA fit sources: {augmented_manifest_path}"
        )

    augmented_inventory = collect_dataset_inventory(augmented_root)
    augmented_manifest_records, generation_runs, manifest_metadata = load_lineage_manifest(
        augmented_manifest_path,
        augmented_root,
    )
    augmented_records = attach_manifest_to_inventory(augmented_inventory, augmented_manifest_records)
    augmented_audit = validate_lineage(augmented_records, generation_runs, check_real_hashes=True)
    traditional_run_registry = {
        str(run["traditional_id"]): run
        for run in manifest_metadata.get("traditional_runs", [])
    }
    traditional_per_source_requested = int(getattr(args, "traditional_per_source", 0))
    total_added_requested = getattr(args, "total_added_per_source", None)
    synthetic_fraction_requested = float(getattr(args, "synthetic_fraction", 0.5))
    traditional_requested = traditional_per_source_requested > 0 or (
        total_added_requested is not None
        and int(total_added_requested) > 0
        and synthetic_fraction_requested < 1.0
    )
    traditional_recipe_sha256 = str(
        getattr(args, "traditional_recipe_sha256", "")
    ).strip().lower()
    traditional_implementation_sha256 = str(
        getattr(args, "traditional_implementation_sha256", "")
    ).strip().lower()
    matching_traditional_runs, traditional_campaign_audit = resolve_traditional_campaign(
        traditional_run_registry,
        requested=traditional_requested,
        recipe_sha256=traditional_recipe_sha256,
        implementation_sha256=traditional_implementation_sha256,
    )
    synthetic_generation_ids = set(
        augmented_records.loc[augmented_records["role"] == "synthetic", "generation_id"]
        .dropna()
        .astype(str)
    )
    raw_synthetic_per_source = getattr(args, "synthetic_per_source", None)
    raw_synthetic_per_class = getattr(args, "synthetic_per_class", None)
    if total_added_requested is not None:
        synthetic_requested = (
            int(total_added_requested) > 0 and synthetic_fraction_requested > 0.0
        )
    elif raw_synthetic_per_class is not None:
        synthetic_requested = int(raw_synthetic_per_class) > 0
    elif raw_synthetic_per_source is not None:
        synthetic_requested = int(raw_synthetic_per_source) > 0
    else:
        synthetic_requested = True
    available_adapter_conditions = {
        str(generation_runs[generation_id].adapter_condition)
        for generation_id in synthetic_generation_ids
    }
    requested_adapter_condition = str(getattr(args, "adapter_condition", "")).strip()
    if requested_adapter_condition:
        if requested_adapter_condition not in available_adapter_conditions:
            raise ValueError(
                f"Requested adapter condition {requested_adapter_condition!r} is absent; "
                f"available={sorted(available_adapter_conditions)}"
            )
        resolved_adapter_condition = requested_adapter_condition
    elif len(available_adapter_conditions) == 1:
        resolved_adapter_condition = next(iter(available_adapter_conditions))
    elif available_adapter_conditions and synthetic_requested:
        raise ValueError(
            "augmented-root contains multiple adapter conditions; pass --adapter-condition explicitly: "
            + ", ".join(sorted(available_adapter_conditions))
        )
    else:
        resolved_adapter_condition = ""
    generation_id_prefix = str(getattr(args, "generation_id_prefix", "")).strip()
    requested_generation_ratio = str(getattr(args, "generation_ratio", "")).strip()
    eligible_generation_ids = {
        generation_id
        for generation_id in synthetic_generation_ids
        if str(generation_runs[generation_id].adapter_condition) == resolved_adapter_condition
        and (not generation_id_prefix or generation_id.startswith(generation_id_prefix))
    }
    available_generation_ratios = {
        str(generation_runs[generation_id].pool_ratio)
        for generation_id in eligible_generation_ids
    }
    if requested_generation_ratio:
        if requested_generation_ratio not in available_generation_ratios:
            raise ValueError(
                f"Requested generation ratio {requested_generation_ratio!r} is absent; "
                f"available={sorted(available_generation_ratios)}"
            )
        generation_ratio = requested_generation_ratio
    elif len(available_generation_ratios) == 1:
        generation_ratio = next(iter(available_generation_ratios))
    elif available_generation_ratios:
        raise ValueError(
            "Eligible synthetic pool mixes generation ratios; pass --generation-ratio explicitly: "
            + ", ".join(sorted(available_generation_ratios))
        )
    else:
        generation_ratio = ""
    augmented_by_path = augmented_records.set_index("path", drop=False)
    original_splits = resolve_split_directories(original_root)
    augmented_splits = resolve_split_directories(augmented_root)
    original_content_fingerprint = inventory_content_fingerprint(collect_dataset_inventory(original_root))
    builder_implementation_sha256 = sha256_file(Path(__file__).resolve())

    build_identity = {
        "schema_version": 2,
        "builder_implementation_sha256": builder_implementation_sha256,
        "original_root": str(original_root),
        "augmented_root": str(augmented_root),
        "input_lineage_manifest_sha256": manifest_metadata["manifest_sha256"],
        "augmented_content_fingerprint": augmented_audit["dataset_content_fingerprint"],
        "original_content_fingerprint": original_content_fingerprint,
        "synthetic_per_source": getattr(args, "synthetic_per_source", None),
        "legacy_synthetic_per_class": getattr(args, "synthetic_per_class", None),
        "traditional_per_source": int(getattr(args, "traditional_per_source", 0)),
        "traditional_recipe_sha256": traditional_recipe_sha256 or None,
        "traditional_implementation_sha256": traditional_implementation_sha256 or None,
        "traditional_campaign_audit": traditional_campaign_audit,
        "total_added_per_source": getattr(args, "total_added_per_source", None),
        "synthetic_fraction": float(getattr(args, "synthetic_fraction", 0.5)),
        "adapter_condition": resolved_adapter_condition,
        "generation_id_prefix": generation_id_prefix,
        "generation_ratio": generation_ratio,
        "seed": args.seed,
        "materialization_mode": str(getattr(args, "materialization_mode", "hardlink")),
        "cell_id": str(getattr(args, "cell_id", "")).strip() or output_root.name,
    }
    build_fingerprint = hashlib.sha256(
        json.dumps(build_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    manifest_path = output_root / "build_manifest.json"
    output_lineage_path = output_root / "lineage_manifest.json"
    if output_root.exists() and not manifest_path.exists():
        if any(output_root.iterdir()):
            raise RuntimeError(
                f"Output directory exists without a completed build manifest: {output_root}. "
                "This is treated as an interrupted/unaudited build; use a fresh output directory."
            )
    if manifest_path.exists():
        if not output_lineage_path.exists():
            raise RuntimeError(
                f"Legacy build exists without lineage manifest: {output_root}. Use a new output directory."
            )
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing_manifest.get("build_fingerprint") != build_fingerprint:
            raise RuntimeError(
                f"Existing controlled mix was built with different inputs/seed/ratio: {output_root}. "
                "Use a new output directory."
            )
        output_inventory = collect_dataset_inventory(output_root)
        current_output_fingerprint = inventory_content_fingerprint(output_inventory)
        if existing_manifest.get("output_content_fingerprint") != current_output_fingerprint:
            raise RuntimeError(
                f"Existing controlled mix content no longer matches its build manifest: {output_root}."
            )
        output_manifest_records, output_runs, _ = load_lineage_manifest(output_lineage_path, output_root)
        output_records = attach_manifest_to_inventory(output_inventory, output_manifest_records)
        output_audit = validate_lineage(output_records, output_runs, check_real_hashes=True)
        if output_audit["dataset_content_fingerprint"] != existing_manifest.get(
            "output_lineage_content_fingerprint"
        ):
            raise RuntimeError(f"Existing controlled mix lineage/content audit changed: {output_root}.")
        return existing_manifest

    output_root.mkdir(parents=True, exist_ok=True)

    for split_name in ("val", "test"):
        copy_split(original_splits[split_name], output_root / split_name)

    train_original_root = original_splits["train"]
    train_augmented_root = augmented_splits["train"]
    class_dirs = sorted([item for item in train_original_root.iterdir() if item.is_dir()], key=lambda item: item.name)
    total_added_per_source = getattr(args, "total_added_per_source", None)
    synthetic_quota_by_source: dict[str, int] | None = None
    traditional_quota_by_source: dict[str, int] | None = None
    if total_added_per_source is not None:
        if (
            getattr(args, "synthetic_per_source", None) is not None
            or getattr(args, "synthetic_per_class", None) is not None
            or int(getattr(args, "traditional_per_source", 0)) != 0
        ):
            raise ValueError(
                "--total-added-per-source cannot be combined with explicit synthetic/traditional counts."
            )
        if total_added_per_source < 0:
            raise ValueError("--total-added-per-source must be >= 0.")
        synthetic_fraction = float(getattr(args, "synthetic_fraction", 0.5))
        if not 0.0 <= synthetic_fraction <= 1.0:
            raise ValueError("--synthetic-fraction must be within [0, 1].")
        global_source_ids = sorted(
            augmented_records.loc[
                (augmented_records["split"] == "train") & (augmented_records["role"] == "real"),
                "source_id",
            ].astype(str)
        )
        exact_synthetic_total = len(global_source_ids) * total_added_per_source * synthetic_fraction
        target_synthetic_total = round(exact_synthetic_total)
        if not math.isclose(exact_synthetic_total, target_synthetic_total, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                "Requested fraction cannot be represented exactly for this source count and total ratio."
            )
        base_synthetic = math.floor(total_added_per_source * synthetic_fraction)
        extra_count = target_synthetic_total - base_synthetic * len(global_source_ids)
        allocation_order = sorted(
            global_source_ids,
            key=lambda source_id: hashlib.sha256(f"{args.seed}:{source_id}:50-50".encode()).hexdigest(),
        )
        extra_sources = set(allocation_order[:extra_count])
        synthetic_quota_by_source = {
            source_id: base_synthetic + int(source_id in extra_sources)
            for source_id in global_source_ids
        }
        traditional_quota_by_source = {
            source_id: total_added_per_source - synthetic_quota_by_source[source_id]
            for source_id in global_source_ids
        }

    manifest: dict[str, object] = {
        "workspace_root": str(workspace_root),
        "original_root": str(original_root),
        "augmented_root": str(augmented_root),
        "output_root": str(output_root),
        "synthetic_per_source": getattr(args, "synthetic_per_source", None),
        "legacy_synthetic_per_class": getattr(args, "synthetic_per_class", None),
        "traditional_per_source": int(getattr(args, "traditional_per_source", 0)),
        "traditional_recipe_sha256": traditional_recipe_sha256 or None,
        "traditional_implementation_sha256": traditional_implementation_sha256 or None,
        "traditional_campaign_audit": traditional_campaign_audit,
        "total_added_per_source": getattr(args, "total_added_per_source", None),
        "synthetic_fraction": float(getattr(args, "synthetic_fraction", 0.5)),
        "adapter_condition": resolved_adapter_condition,
        "generation_id_prefix": generation_id_prefix,
        "generation_ratio": generation_ratio,
        "seed": args.seed,
        "materialization_mode": "hardlink",
        "input_lineage_manifest": str(augmented_manifest_path),
        "input_lineage_manifest_sha256": manifest_metadata["manifest_sha256"],
        "augmented_content_fingerprint": augmented_audit["dataset_content_fingerprint"],
        "original_content_fingerprint": original_content_fingerprint,
        "build_fingerprint": build_fingerprint,
        "builder_implementation_sha256": builder_implementation_sha256,
        "classes": [],
    }
    selected_rows: list[dict[str, object]] = []

    def select_manifest_row(src_path: Path, output_relative_path: Path, expected_role: str) -> None:
        resolved_source_path = str(src_path.resolve())
        if resolved_source_path not in augmented_by_path.index:
            raise ValueError(f"Copied file has no augmented lineage record: {src_path}")
        row = augmented_by_path.loc[resolved_source_path]
        if row["role"] != expected_role:
            raise ValueError(
                f"Expected {expected_role} lineage for {src_path}, found role={row['role']}."
            )
        selected_rows.append(
            {
                "path": output_relative_path.as_posix(),
                "split": str(row["split"]),
                "class_name": str(row["class_name"]),
                "source_id": str(row["source_id"]),
                "role": str(row["role"]),
                "source_path": None,
                "generation_id": optional_identifier(row["generation_id"]),
                "traditional_id": optional_identifier(row["traditional_id"]),
            }
        )

    for split_name in ("val", "test"):
        for original_path in sorted(path for path in original_splits[split_name].rglob("*") if path.is_file()):
            relative_in_split = original_path.relative_to(original_splits[split_name])
            augmented_path = augmented_splits[split_name] / relative_in_split
            if not augmented_path.is_file() or sha256_file(original_path) != sha256_file(augmented_path):
                raise ValueError(f"Cannot prove external real-file identity in augmented root: {original_path}")
            select_manifest_row(augmented_path, Path(split_name) / relative_in_split, expected_role="real")

    for class_index, class_dir in enumerate(class_dirs):
        original_files = sorted([item for item in class_dir.iterdir() if item.is_file()], key=lambda item: item.name)
        if not original_files:
            raise ValueError(f"Training class has no real sources: {class_dir.name}")
        legacy_per_class = getattr(args, "synthetic_per_class", None)
        if synthetic_quota_by_source is not None:
            synthetic_per_source = None
        elif legacy_per_class is not None:
            if legacy_per_class < 0 or legacy_per_class % len(original_files) != 0:
                raise ValueError(
                    f"--synthetic-per-class={legacy_per_class} does not imply an exact integer "
                    f"per-source ratio for {class_dir.name} ({len(original_files)} real sources)."
                )
            synthetic_per_source = legacy_per_class // len(original_files)
        else:
            raw_synthetic_per_source = getattr(args, "synthetic_per_source", None)
            synthetic_per_source = int(1 if raw_synthetic_per_source is None else raw_synthetic_per_source)
        if synthetic_per_source is not None and synthetic_per_source < 0:
            raise ValueError("--synthetic-per-source must be >= 0.")
        traditional_per_source = (
            None if traditional_quota_by_source is not None else int(getattr(args, "traditional_per_source", 0))
        )
        if traditional_per_source is not None and traditional_per_source < 0:
            raise ValueError("--traditional-per-source must be >= 0.")

        augmented_class_root = train_augmented_root / class_dir.name
        augmented_files = sorted([item for item in augmented_class_root.iterdir() if item.is_file()], key=lambda item: item.name)

        dst_class_root = output_root / "train" / class_dir.name
        dst_class_root.mkdir(parents=True, exist_ok=True)

        source_ids: list[str] = []
        for src_path in original_files:
            augmented_original_path = augmented_class_root / src_path.name
            if not augmented_original_path.is_file() or sha256_file(src_path) != sha256_file(augmented_original_path):
                raise ValueError(f"Cannot prove real-file identity in augmented root: {src_path}")
            lineage_row = augmented_by_path.loc[str(augmented_original_path.resolve())]
            if lineage_row["role"] != "real":
                raise ValueError(f"Expected a real lineage root for {augmented_original_path}.")
            source_ids.append(str(lineage_row["source_id"]))
            materialize_hardlink(src_path, dst_class_root / src_path.name)
            select_manifest_row(
                augmented_original_path,
                Path("train") / class_dir.name / src_path.name,
                expected_role="real",
            )

        candidates_by_source: dict[str, list[Path]] = {source_id: [] for source_id in source_ids}
        traditional_candidates_by_source: dict[str, list[Path]] = {
            source_id: [] for source_id in source_ids
        }
        for candidate in augmented_files:
            resolved_candidate = str(candidate.resolve())
            if resolved_candidate not in augmented_by_path.index:
                raise ValueError(f"Augmented image has no lineage row: {candidate}")
            candidate_row = augmented_by_path.loc[resolved_candidate]
            candidate_source_id = str(candidate_row["source_id"])
            if candidate_source_id not in candidates_by_source:
                continue
            if candidate_row["role"] == "synthetic":
                generation_id = str(candidate_row["generation_id"])
                generation_run = generation_runs[generation_id]
                if str(generation_run.adapter_condition) != resolved_adapter_condition:
                    continue
                if generation_id_prefix and not generation_id.startswith(generation_id_prefix):
                    continue
                if generation_ratio and str(generation_run.pool_ratio) != generation_ratio:
                    continue
                candidates_by_source[candidate_source_id].append(candidate)
            elif candidate_row["role"] == "traditional":
                traditional_id = str(candidate_row["traditional_id"])
                if traditional_id in matching_traditional_runs:
                    traditional_candidates_by_source[candidate_source_id].append(candidate)

        selected_synthetic: list[Path] = []
        selected_traditional: list[Path] = []
        per_source_counts: dict[str, int] = {}
        per_source_traditional_counts: dict[str, int] = {}
        per_source_synthetic_order: dict[str, list[str]] = {}
        per_source_traditional_order: dict[str, list[str]] = {}
        for source_id in sorted(source_ids):
            requested_synthetic = (
                synthetic_quota_by_source[source_id]
                if synthetic_quota_by_source is not None
                else int(synthetic_per_source)
            )
            candidates = deterministic_candidate_order(
                candidates_by_source[source_id],
                augmented_by_path,
                args.seed,
                source_id,
                "synthetic",
                generation_runs,
            )
            if len(candidates) < requested_synthetic:
                raise ValueError(
                    f"Source {source_id} in {class_dir.name} has only {len(candidates)} synthetic "
                    f"descendants; exact allocation requires {requested_synthetic}."
                )
            chosen = candidates[:requested_synthetic]
            selected_synthetic.extend(chosen)
            per_source_counts[source_id] = len(chosen)
            per_source_synthetic_order[source_id] = [
                str(augmented_by_path.loc[str(path.resolve())]["generation_id"])
                for path in candidates
            ]

            traditional_candidates = deterministic_candidate_order(
                traditional_candidates_by_source[source_id],
                augmented_by_path,
                args.seed,
                source_id,
                "traditional",
            )
            requested_traditional = (
                traditional_quota_by_source[source_id]
                if traditional_quota_by_source is not None
                else int(traditional_per_source)
            )
            if len(traditional_candidates) < requested_traditional:
                raise ValueError(
                    f"Source {source_id} in {class_dir.name} has only {len(traditional_candidates)} "
                    f"traditional descendants; exact control requires {requested_traditional}."
                )
            chosen_traditional = traditional_candidates[:requested_traditional]
            selected_traditional.extend(chosen_traditional)
            per_source_traditional_counts[source_id] = len(chosen_traditional)
            per_source_traditional_order[source_id] = [
                str(augmented_by_path.loc[str(path.resolve())]["traditional_id"])
                for path in traditional_candidates
            ]

        selected_synthetic.sort(key=lambda item: item.name)
        for src_path in selected_synthetic:
            destination = dst_class_root / src_path.name
            if destination.exists():
                raise ValueError(f"Selected descendant filename collision: {destination}")
            materialize_hardlink(src_path, destination)
            select_manifest_row(
                src_path,
                Path("train") / class_dir.name / src_path.name,
                expected_role="synthetic",
            )
        selected_traditional.sort(key=lambda item: item.name)
        for src_path in selected_traditional:
            destination = dst_class_root / src_path.name
            if destination.exists():
                raise ValueError(f"Selected descendant filename collision: {destination}")
            materialize_hardlink(src_path, destination)
            select_manifest_row(
                src_path,
                Path("train") / class_dir.name / src_path.name,
                expected_role="traditional",
            )

        manifest["classes"].append(
            {
                "class_name": class_dir.name,
                "original_count": len(original_files),
                "synthetic_count": len(selected_synthetic),
                "synthetic_per_source": synthetic_per_source,
                "per_source_synthetic_counts": per_source_counts,
                "per_source_synthetic_selection_order": per_source_synthetic_order,
                "traditional_count": len(selected_traditional),
                "traditional_per_source": traditional_per_source,
                "per_source_traditional_counts": per_source_traditional_counts,
                "per_source_traditional_selection_order": per_source_traditional_order,
                "synthetic_files": [path.name for path in selected_synthetic],
            }
        )

    output_source_paths = {
        str(row["source_id"]): str(row["path"])
        for row in selected_rows
        if row["role"] == "real"
    }
    for row in selected_rows:
        source_id = str(row["source_id"])
        if source_id not in output_source_paths:
            raise ValueError(f"Selected descendant has no copied real root: {source_id}")
        row["source_path"] = output_source_paths[source_id]

    selected_train_descendants = [
        row for row in selected_rows if row["split"] == "train" and row["role"] in {"synthetic", "traditional"}
    ]
    selected_synthetic_total = sum(row["role"] == "synthetic" for row in selected_train_descendants)
    selected_traditional_total = sum(row["role"] == "traditional" for row in selected_train_descendants)
    per_source_total_counts = {
        source_id: sum(row["source_id"] == source_id for row in selected_train_descendants)
        for source_id in output_source_paths
        if str(source_id).startswith("train") or source_id in {
            str(row["source_id"])
            for row in selected_rows
            if row["split"] == "train" and row["role"] == "real"
        }
    }
    manifest["allocation_audit"] = {
        "synthetic_total": selected_synthetic_total,
        "traditional_total": selected_traditional_total,
        "added_total": selected_synthetic_total + selected_traditional_total,
        "synthetic_fraction": (
            selected_synthetic_total / (selected_synthetic_total + selected_traditional_total)
            if selected_synthetic_total + selected_traditional_total
            else 0.0
        ),
        "per_source_total_counts": per_source_total_counts,
        "uniform_total_per_source": len(set(per_source_total_counts.values())) <= 1,
    }
    if not manifest["allocation_audit"]["uniform_total_per_source"]:
        raise AssertionError("Controlled mix did not preserve the requested total descendants per source.")
    if total_added_per_source is not None and not math.isclose(
        manifest["allocation_audit"]["synthetic_fraction"],
        float(getattr(args, "synthetic_fraction", 0.5)),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise AssertionError("Controlled mix did not preserve the requested aggregate synthetic fraction.")

    train_real_count = sum(
        row["split"] == "train" and row["role"] == "real" for row in selected_rows
    )
    if selected_synthetic_total and selected_traditional_total:
        strategy = "combined"
    elif selected_synthetic_total:
        strategy = "generative"
    elif selected_traditional_total:
        strategy = "traditional"
    else:
        strategy = "real_only"
    dataset_condition = {
        "cell_id": str(getattr(args, "cell_id", "")).strip() or output_root.name,
        "strategy": strategy,
        "added_to_real_ratio": ratio_string(
            selected_synthetic_total + selected_traditional_total, train_real_count
        ),
        "synthetic_to_real_ratio": ratio_string(selected_synthetic_total, train_real_count),
        "traditional_to_real_ratio": ratio_string(selected_traditional_total, train_real_count),
        "adapter_condition": (
            resolved_adapter_condition if selected_synthetic_total else "none"
        ),
        "control_condition": (
            (
                "materialized_50_50"
                if selected_synthetic_total == selected_traditional_total
                and selected_synthetic_total > 0
                else "materialized_mixed_non_50_50"
            )
            if selected_synthetic_total and selected_traditional_total
            else ("materialized_traditional" if selected_traditional_total else "none")
        ),
    }
    manifest["dataset_condition"] = dataset_condition
    manifest["materialization_audit"] = {
        "mode": "hardlink",
        "same_device_and_inode_verified_per_file": True,
        "copied_image_bytes": 0,
        "builder_implementation_sha256": builder_implementation_sha256,
        "traditional_campaign": traditional_campaign_audit,
    }

    referenced_generation_ids = {
        str(row["generation_id"])
        for row in selected_rows
        if row["generation_id"] is not None
    }
    output_generation_runs = []
    for generation_id in sorted(referenced_generation_ids):
        generation_run = generation_runs[generation_id]
        missing_fit_sources = set(generation_run.generator_fit_source_ids) - set(output_source_paths)
        if missing_fit_sources:
            raise ValueError(
                f"Generation run {generation_id} depends on real sources absent from the controlled mix: "
                f"{sorted(missing_fit_sources)}"
            )
        output_generation_runs.append(
            {
                "generation_id": generation_id,
                "generator_fit_source_ids": list(generation_run.generator_fit_source_ids),
                "adapter_condition": generation_run.adapter_condition,
                "adapter_id": generation_run.adapter_id,
                "adapter_class_name": generation_run.adapter_class_name,
                "generation_slot_id": generation_run.generation_slot_id,
                "generation_intent_sha256": generation_run.generation_intent_sha256,
                "pool_id": generation_run.pool_id,
                "pool_ratio": generation_run.pool_ratio,
                "generation_seed": generation_run.generation_seed,
                "caption_seed": generation_run.caption_seed,
                "guidance": generation_run.guidance,
                "steps": generation_run.steps,
                "sampler": generation_run.sampler,
                "scheduler": generation_run.scheduler,
                "workflow_sha256": generation_run.workflow_sha256,
                "entrypoint_sha256": generation_run.entrypoint_sha256,
                **(
                    {
                        "runtime_stack_identity_sha256": generation_run.runtime_stack_identity_sha256
                    }
                    if generation_run.runtime_stack_identity_sha256 is not None
                    else {}
                ),
                "imported_core_sha256": generation_run.imported_core_sha256,
                "base_model_sha256": generation_run.base_model_sha256,
                "text_encoder_sha256": generation_run.text_encoder_sha256,
                "vae_sha256": generation_run.vae_sha256,
                "checkpoint_sha256": generation_run.checkpoint_sha256,
                **(
                    {"validation_fold": generation_run.validation_fold}
                    if generation_run.validation_fold is not None
                    else {}
                ),
            }
        )
    output_lineage = {
        "schema_version": 2,
        "parent_manifest_sha256": manifest_metadata["manifest_sha256"],
        "dataset_build_fingerprint": build_fingerprint,
        "dataset_condition": dataset_condition,
        "records": selected_rows,
        "adapters": [
            {
                "adapter_id": adapter["adapter_id"],
                "class_name": adapter["class_name"],
                "checkpoint_sha256": adapter["checkpoint_sha256"],
                "fit_source_ids": list(adapter["fit_source_ids"]),
                "training_config_sha256": adapter["training_config_sha256"],
                "training_dataset_inventory_sha256": adapter[
                    "training_dataset_inventory_sha256"
                ],
                "trainer_revision": adapter["trainer_revision"],
                "checkpoint_path": adapter["checkpoint_path"],
                "training_config_path": adapter["training_config_path"],
                "training_dataset_inventory_path": adapter[
                    "training_dataset_inventory_path"
                ],
            }
            for adapter in manifest_metadata.get("adapters", [])
            if adapter["adapter_id"]
            in {
                generation_runs[generation_id].adapter_id
                for generation_id in referenced_generation_ids
                if generation_runs[generation_id].adapter_id is not None
            }
        ],
        "generation_runs": output_generation_runs,
        "traditional_runs": [
            traditional_run
            for traditional_run in manifest_metadata.get("traditional_runs", [])
            if traditional_run["traditional_id"]
            in {
                str(row["traditional_id"])
                for row in selected_rows
                if row["traditional_id"] is not None
            }
        ],
    }
    write_json_atomic(output_lineage_path, output_lineage)
    output_inventory = collect_dataset_inventory(output_root)
    output_manifest_records, output_runs, output_metadata = load_lineage_manifest(
        output_lineage_path, output_root
    )
    output_records = attach_manifest_to_inventory(output_inventory, output_manifest_records)
    output_audit = validate_lineage(output_records, output_runs, check_real_hashes=True)
    manifest["output_content_fingerprint"] = inventory_content_fingerprint(output_inventory)
    manifest["output_lineage_content_fingerprint"] = output_audit["dataset_content_fingerprint"]
    manifest["output_lineage_manifest_sha256"] = output_metadata["manifest_sha256"]
    write_json_atomic(manifest_path, manifest)
    return manifest


def main() -> None:
    args = parse_args()
    manifest = build_controlled_mix_dataset(args)
    print(json.dumps(manifest, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
