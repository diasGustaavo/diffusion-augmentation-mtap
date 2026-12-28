#!/usr/bin/env python3
r"""Generate the paired, adapter-free architectural campaign in ComfyUI.

This is a thin, dataset-specific configuration of the hardened generation
engine in ``generalist_train25_generation_2026-08-25.py``.  It reads the API
prompt embedded in each validated with-LoRA PNG, removes every ``LoraLoader``,
reconnects FLUX.2 and Qwen3 directly, and preserves both random seeds and every
other workflow field.  Mutable workflow JSON files are never used.

The source set is deliberately closed:

* ``baroque_00001_`` through ``baroque_01140_``;
* the first complete 1,140-prompt LoRA sequence for eclectic (first occurrence
  of each embedded ``a=0..1139`` in files 00001--01142; two duplicate retries
  are excluded);
* ``modernist_00001_`` through ``modernist_01140_``;
* ``neogothic_00001_`` through ``neogothic_01140_``; and
* ``neoclassic_fixed_00001_`` through ``neoclassic_fixed_01140_``.

Later retries, legacy no-LoRA outputs, and every old ``neoclassic_*.png`` are
outside the allow-list.  Each class has 114 current real training references
and exactly ten derived prompts per reference (1,140/class; 5,700 total).

``--audit-source-only`` is strictly offline/read-only.  ``--preflight-only``
is intentionally online and cannot mark the campaign ready until all 5,700
derived graphs have passed the live ComfyUI node/model catalogs.  The shared
engine also supplies crash-safe pending reconciliation and incremental output
and lineage manifests.  No code runs merely by importing this module.
"""

from __future__ import annotations

import sys

# Preserve the shared core's strictly read-only source-audit contract.
sys.dont_write_bytecode = True

import importlib.util
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CORE_PATH = Path(__file__).with_name("generalist_train25_generation_2026-08-25.py")
if not CORE_PATH.is_file():
    raise RuntimeError(f"Hardened generation engine not found: {CORE_PATH}")
_core_spec = importlib.util.spec_from_file_location(
    "paired_generation_hardened_core_20260825", CORE_PATH
)
if _core_spec is None or _core_spec.loader is None:
    raise RuntimeError(f"Could not load generation engine: {CORE_PATH}")
core = importlib.util.module_from_spec(_core_spec)
sys.modules[_core_spec.name] = core
_core_spec.loader.exec_module(core)


if os.name == "nt":
    ARCHITECTURE_REFERENCE_ROOT = Path(
        r"D:\treinamento_backup\datasets\arquitetura_sem_generativa\treinamento"
    )
else:
    ARCHITECTURE_REFERENCE_ROOT = Path(
        "/mnt/d/treinamento_backup/datasets/arquitetura_sem_generativa/treinamento"
    )


@dataclass(frozen=True)
class ArchitectureClassSpec:
    slug: str
    label: str
    source_prefix: str
    source_lora: str
    reference_directory_name: str
    source_reference_prompt_dir: str
    source_scan_limit: int = 1_140
    deduplicate_by_math_a: bool = False

    @property
    def old_reference_prompt_dir(self) -> str:
        return self.source_reference_prompt_dir

    @property
    def train25_reference_dir(self) -> Path:
        return ARCHITECTURE_REFERENCE_ROOT / self.reference_directory_name

    @property
    def train25_reference_prompt_dir(self) -> str:
        return (
            r"D:\treinamento_backup\datasets\arquitetura_sem_generativa\treinamento"
            rf"\{self.reference_directory_name}"
        )

    @property
    def target_lora(self) -> str:
        # Never used by the adapter-free campaign, but retained so the shared
        # state/manifest structure stays schema-stable.
        return f"unused_{self.slug}.safetensors"

    @property
    def checkpoint_windows_path(self) -> None:
        return None


LEGACY_ARCHITECTURE_ROOT = (
    r"C:\Users\<USER>\Downloads\repo_com_generativa_2_val_certa_imagens_originais"
    r"\repo_com_generativa_2_val_certa_imagens_originais\train"
)

CLASSES = (
    ArchitectureClassSpec(
        slug="barroco",
        label="baroque",
        source_prefix="baroque",
        source_lora="baroque.safetensors",
        reference_directory_name="barroco",
        source_reference_prompt_dir=rf"{LEGACY_ARCHITECTURE_ROOT}\barroco",
    ),
    ArchitectureClassSpec(
        slug="ecleticos",
        label="eclectic",
        source_prefix="eclectic",
        source_lora="eclectic2.safetensors",
        reference_directory_name="ecleticos",
        source_reference_prompt_dir=rf"{LEGACY_ARCHITECTURE_ROOT}\ecleticos",
        source_scan_limit=1_142,
        deduplicate_by_math_a=True,
    ),
    ArchitectureClassSpec(
        slug="modernistas",
        label="modernist",
        source_prefix="modernist",
        source_lora="modernist.safetensors",
        reference_directory_name="modernistas",
        source_reference_prompt_dir=rf"{LEGACY_ARCHITECTURE_ROOT}\modernistas",
    ),
    ArchitectureClassSpec(
        slug="neoclassico",
        label="neoclassic",
        source_prefix="neoclassic_fixed",
        source_lora="neoclassic_fixed.safetensors",
        reference_directory_name="neoclassico",
        source_reference_prompt_dir=(
            r"C:\Users\<USER>\Documents\ai-toolkit\datasets\neoclassic"
        ),
    ),
    ArchitectureClassSpec(
        slug="neogotica",
        label="neogothic",
        source_prefix="neogothic",
        source_lora="neogothic.safetensors",
        reference_directory_name="neogotica",
        source_reference_prompt_dir=rf"{LEGACY_ARCHITECTURE_ROOT}\neogotica",
    ),
)


def architecture_source_id(
    spec: ArchitectureClassSpec, entry: core.SourceEntry
) -> str:
    return f"architecture:{spec.slug}:sha256:{entry.reference_sha256}"


def source_path(spec: ArchitectureClassSpec, file_number: int) -> Path:
    return core.OUTPUT_DIR / f"{spec.source_prefix}_{file_number:05d}_.png"


def discover_architecture_source_entries(
    spec: ArchitectureClassSpec,
) -> tuple[list[core.SourceEntry], list[str]]:
    references = core.image_files(spec.train25_reference_dir)
    core.require(
        len(references) == core.REFERENCES_PER_CLASS,
        f"{spec.slug}: expected 114 current training references; found {len(references)}",
    )
    reference_hashes = [core.sha256_file(path) for path in references]

    selected_by_a: dict[int, tuple[Path, dict[str, Any], int, int]] = {}
    discarded_duplicates: list[str] = []
    seen_seed_pairs: set[tuple[int, int]] = set()
    for file_number in range(1, spec.source_scan_limit + 1):
        path = source_path(spec, file_number)
        core.require(path.is_file(), f"Allow-listed source PNG missing: {path}")
        size, prompt = core.read_png_prompt(path)
        core.require(size == (1024, 1024), f"Unexpected source dimensions in {path}: {size}")
        math_a, noise_seed, caption_seed = core.validate_common_graph(
            spec,
            prompt,
            expected_lora=spec.source_lora,
            expected_reference_dir=spec.old_reference_prompt_dir,
            expected_prefix=spec.source_prefix,
        )
        core.require(
            0 <= math_a < core.IMAGES_PER_CLASS,
            f"{spec.slug}: embedded a={math_a} is outside 0..1139 in {path.name}",
        )
        if math_a in selected_by_a:
            core.require(
                spec.deduplicate_by_math_a,
                f"{spec.slug}: duplicate embedded a={math_a} in {path.name}",
            )
            discarded_duplicates.append(path.name)
            continue
        pair = (noise_seed, caption_seed)
        core.require(
            pair not in seen_seed_pairs,
            f"{spec.slug}: duplicate noise/Florence seed pair in {path.name}",
        )
        seen_seed_pairs.add(pair)
        selected_by_a[math_a] = (path, prompt, noise_seed, caption_seed)

    expected_a = set(range(core.IMAGES_PER_CLASS))
    core.require(
        set(selected_by_a) == expected_a,
        f"{spec.slug}: allow-list does not provide exactly one prompt for every a=0..1139; "
        f"missing={sorted(expected_a - set(selected_by_a))[:20]}, "
        f"extra={sorted(set(selected_by_a) - expected_a)[:20]}",
    )
    core.require(
        len(seen_seed_pairs) == core.IMAGES_PER_CLASS,
        f"{spec.slug}: expected 1,140 unique paired seeds",
    )

    entries: list[core.SourceEntry] = []
    for math_a in range(core.IMAGES_PER_CLASS):
        path, prompt, noise_seed, caption_seed = selected_by_a[math_a]
        reference_index = math_a // core.VARIANTS_PER_REFERENCE
        variant_index = math_a % core.VARIANTS_PER_REFERENCE
        entries.append(
            core.SourceEntry(
                ordinal=math_a,
                reference_index=reference_index,
                variant_index=variant_index,
                source_png=path.name,
                source_prompt_sha256=core.prompt_sha256(prompt),
                math_a=math_a,
                noise_seed=noise_seed,
                caption_seed=caption_seed,
                reference_filename=references[reference_index].name,
                reference_sha256=reference_hashes[reference_index],
            )
        )

    lineage_counts: dict[int, int] = {}
    for entry in entries:
        lineage_counts[entry.reference_index] = lineage_counts.get(entry.reference_index, 0) + 1
    core.require(
        lineage_counts == {
            index: core.VARIANTS_PER_REFERENCE
            for index in range(core.REFERENCES_PER_CLASS)
        },
        f"{spec.slug}: source selection is not exactly 114 lineages x 10 variants",
    )
    notes = [
        f"closed allow-list: {spec.source_prefix} source prompts only; later extras excluded",
        "current reference lineage is sorted lexicographically exactly as easy loadImagesForLoop",
    ]
    if spec.source_prefix != "neoclassic_fixed":
        notes.append(
            "retrospective evidence: the historical embedded reference directory is no longer "
            "available; math_a is mapped to the byte-inventoried current backup order, which "
            "is consistent with the retained pool but is not a contemporaneous snapshot"
        )
    if discarded_duplicates:
        notes.append(
            "duplicate eclectic retries excluded by embedded math_a: "
            + ", ".join(discarded_duplicates)
        )
    if spec.source_prefix == "neoclassic_fixed":
        notes.append("legacy neoclassic_*.png series explicitly excluded")
    return entries, notes


def configure_core() -> None:
    core.ORCHESTRATOR_PATHS = {
        "entrypoint": Path(__file__).resolve(),
        "imported_core": CORE_PATH.resolve(),
    }
    core.RUN_ORCHESTRATOR_HASHES = None
    core.RUN_ORCHESTRATOR_STATS = None
    core.SOURCE_MANIFEST_ID = "architecture_train114_nolora_paired_source_20260825"
    core.REFERENCES_PER_CLASS = 114
    core.VARIANTS_PER_REFERENCE = 10
    core.IMAGES_PER_CLASS = 1_140
    core.TOTAL_IMAGES = 5_700
    core.EXPECTED_GUIDANCE = 2.0
    core.CLASSES = CLASSES
    core.CAMPAIGNS = {
        "no_lora": core.CampaignSpec(
            key="no_lora",
            run_id="architecture_train114_nolora_paired_20260825",
            uses_lora=False,
        )
    }
    core.stable_source_id = architecture_source_id
    core.discover_source_entries = discover_architecture_source_entries


configure_core()


def main() -> int:
    return core.main()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted by user", file=sys.stderr)
        raise SystemExit(130)
