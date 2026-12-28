#!/usr/bin/env python3
r"""Generate the paired leakage-free generalist campaigns in ComfyUI.

This runner deliberately reuses the API prompts and the two random seeds
(diffusion noise and Florence-2 captioning) embedded in the original LoRA PNGs.
For the corrected-LoRA campaign, only three prompt fields are changed: the LoRA
filename, the directory holding the 25 training references, and the unique
output prefix.  The paired no-LoRA campaign uses the very same source prompts
and both seeds; it removes the LoraLoader and reconnects the base model and
Qwen3 directly.  The legacy no-LoRA set is not reused because it used guidance
2.0 and a different number of variants.  Both new campaigns use reference
indices 0--24 and therefore never read validation or test images.

The source lineage is reconstructed from the actual ComfyUI PNG metadata.  The
``easy mathInt`` node performs integer division of its input ``a`` by 10, and
the result is the sorted-file index consumed by ``easy loadImagesForLoop``.
Consequently, ``a // 10`` is the reference-image lineage.  A run is refused if
the metadata cannot prove ten prompts for every one of the 25 lineages.

Nothing in this file starts ComfyUI.  Once all ten final training checkpoints
exist, a typical Windows invocation is::

    python \\wsl.localhost\Ubuntu\home\guga\generalist_train25_generation_2026-08-25.py --campaign lora --install-loras --preflight-only
    python \\wsl.localhost\Ubuntu\home\guga\generalist_train25_generation_2026-08-25.py --campaign lora
    python \\wsl.localhost\Ubuntu\home\guga\generalist_train25_generation_2026-08-25.py --campaign no_lora --preflight-only
    python \\wsl.localhost\Ubuntu\home\guga\generalist_train25_generation_2026-08-25.py --campaign no_lora

Generation is sequential and resumable.  Existing target PNGs are accepted
only after their dimensions, embedded graph, seeds, LoRA, reference lineage,
guidance, scheduler, sampler, and model filenames have all been validated.
``--preflight-only`` is intentionally online: it validates every derived graph
against the live ComfyUI node/model catalogs and cannot mark the run ready while
the server is unavailable.  ``--audit-source-only`` is the separate, strictly
offline/read-only audit.

Before each ``POST /prompt``, an atomic pending intent containing a unique
client ID, target workflow hash, and complete source entry is persisted.  The
returned prompt ID is persisted immediately after the POST.  On restart, PNG,
history, and queue are reconciled without cancelling or silently re-enqueuing
work.  Each validated PNG is added atomically to a rich output manifest and to
a train-only fragment conforming to ``lineage_manifest.schema.json``; stable
source IDs are derived from the class namespace and real-source SHA-256, never
from a generated filename.
"""

from __future__ import annotations

import sys

# ``--audit-source-only`` promises no filesystem writes.  Disable bytecode
# cache creation before importing third-party modules; the same setting is
# harmless for online runs.
sys.dont_write_bytecode = True

import argparse
import atexit
import copy
import errno
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import time
import uuid
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageFile


API_BASE = "http://127.0.0.1:8000"
SOURCE_MANIFEST_ID = "generalist_train25_paired_source_20260825"
VARIANTS_PER_REFERENCE = 10
REFERENCES_PER_CLASS = 25
IMAGES_PER_CLASS = VARIANTS_PER_REFERENCE * REFERENCES_PER_CLASS
TOTAL_IMAGES = 10 * IMAGES_PER_CLASS

EXPECTED_GUIDANCE = 4.0
EXPECTED_WIDTH = 1024
EXPECTED_HEIGHT = 1024
EXPECTED_STEPS = 15
EXPECTED_SAMPLER = "euler"
EXPECTED_MODEL = "flux-2-klein-9b-fp8.safetensors"
EXPECTED_CLIP = "qwen_3_8b_fp8mixed.safetensors"
EXPECTED_VAE = "flux2-vae.safetensors"

# Populated once, before any online preflight or generation.  The workflow JSON
# contains only catalog names; these identities bind the run to the bytes that
# those names resolve to on disk.
RUN_BASE_COMPONENT_HASHES: dict[str, str] | None = None
RUN_BASE_COMPONENT_STATS: dict[str, tuple[int, int]] | None = None

# The architecture entry point imports this file as a shared core.  These two
# identities make that dependency explicit instead of treating the wrapper
# hash as if it described all orchestration logic.
ORCHESTRATOR_PATHS: dict[str, Path | None] = {
    "entrypoint": Path(__file__).resolve(),
    "imported_core": None,
}
# This predecessor generated the already-recorded outputs.  The only change in
# the current entry point is a retry of a timed-out, read-only /history GET; it
# does not alter prompts, seeds, model inputs, or image bytes.  Keep the exact
# predecessor hash on old per-output records while allowing a mixed-version
# manifest to be resumed by the current entry point.
PROVENANCE_COMPATIBLE_ENTRYPOINT_SHA256 = frozenset(
    {"a3af783af23075d0ad0a659ae285c239338b111d17a8bbf4a1a7576009043f53"}
)
RUN_ORCHESTRATOR_HASHES: dict[str, str | None] | None = None
RUN_ORCHESTRATOR_STATS: dict[str, tuple[int, int] | None] | None = None
RUN_INSTALLED_LORA_STATS: dict[str, tuple[int, int]] | None = None
RUN_REFERENCE_INVENTORIES: dict[str, dict[str, Any]] | None = None
RUNNER_LOCK_HANDLE: Any | None = None
RUN_RUNTIME_STACK_IDENTITY: dict[str, Any] | None = None

# The online runner uses this exact, already-installed Python stack.  Package
# versions are read through importlib.metadata only (no CUDA/GPU import side
# effects) and are part of the persisted scientific identity.
EXPECTED_RUNTIME_PACKAGES = {
    "transformers": "5.2.0",
    "torch": "2.8.0+cu129",
    "torchvision": "0.23.0+cu129",
    "timm": "1.0.24",
    "tokenizers": "0.22.2",
    "numpy": "2.3.5",
    "Pillow": "12.0.0",
    "accelerate": "1.12.0",
    "safetensors": "0.7.0",
    "einops": "0.8.2",
    "packaging": "26.0",
    "matplotlib": "3.10.8",
}
EXPECTED_COMFY_VERSION = "0.14.1"
EXPECTED_EASYUSE_VERSION = "1.3.6"
EXPECTED_FLORENCE_CNR_VERSION = "1.0.8"
FLORENCE_MODEL_HF_REVISION = "5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac"

# ai-toolkit HEAD observed for the corrected generalist training campaign.  The
# worktree was not clean and its start-of-training diff was not archived, so the
# limitation is encoded rather than presenting HEAD as a complete code hash.
TRAINER_REVISION = (
    "ai-toolkit-git:de7d22c9becf5f3385348d9d5ff901536c340d0c;"
    "worktree-dirty-state-not-captured-at-training-start"
)


if os.name == "nt":
    OUTPUT_DIR = Path(r"C:\Users\<USER>\Documents\ComfyUI\output")
    OLD_REFERENCE_ROOT = Path(r"C:\Users\<USER>\Desktop\worst_10_imagenet_val")
    TRAIN25_ROOT = Path(r"A:\generalist_lora_fix_2026-08-18")
    COMFY_LORA_DIR = Path(r"C:\Users\<USER>\Documents\ComfyUI\models\loras")
    COMFY_MODELS_DIR = Path(r"C:\Users\<USER>\Documents\ComfyUI\models")
    COMFY_USER_DIR = Path(r"C:\Users\<USER>\Documents\ComfyUI\user")
    COMFY_CUSTOM_NODES_DIR = Path(r"C:\Users\<USER>\Documents\ComfyUI\custom_nodes")
    COMFY_CORE_DIR = Path(r"D:\ComfyUI\resources\ComfyUI")
else:
    # Read-only source auditing is also supported directly from WSL.
    OUTPUT_DIR = Path("/mnt/d/AI_Moved/ComfyUI/output")
    OLD_REFERENCE_ROOT = Path("/mnt/c/Users/<USER>/Desktop/worst_10_imagenet_val")
    TRAIN25_ROOT = Path("/mnt/a/generalist_lora_fix_2026-08-18")
    COMFY_LORA_DIR = Path("/mnt/c/Users/<USER>/Documents/ComfyUI/models/loras")
    COMFY_MODELS_DIR = Path("/mnt/a/AI_Moved/ComfyUI/models")
    COMFY_USER_DIR = Path("/mnt/c/Users/<USER>/Documents/ComfyUI/user")
    COMFY_CUSTOM_NODES_DIR = Path("/mnt/c/Users/<USER>/Documents/ComfyUI/custom_nodes")
    COMFY_CORE_DIR = Path("/mnt/d/ComfyUI/resources/ComfyUI")

BASE_COMPONENT_PATHS = {
    "base_model": COMFY_MODELS_DIR / "diffusion_models" / EXPECTED_MODEL,
    "text_encoder": COMFY_MODELS_DIR / "text_encoders" / EXPECTED_CLIP,
    "vae": COMFY_MODELS_DIR / "vae" / EXPECTED_VAE,
}

EASYUSE_DIR = COMFY_CUSTOM_NODES_DIR / "comfyui-easy-use"
FLORENCE_NODE_DIR = COMFY_CUSTOM_NODES_DIR / "comfyui-florence2"
FLORENCE_MODEL_DIR = COMFY_MODELS_DIR / "LLM" / "Florence-2-base"
RUNTIME_STACK_PATHS = {
    "easyuse/__init__.py": EASYUSE_DIR / "__init__.py",
    "easyuse/pyproject.toml": EASYUSE_DIR / "pyproject.toml",
    "easyuse/py/nodes/image.py": EASYUSE_DIR / "py" / "nodes" / "image.py",
    "easyuse/py/nodes/logic.py": EASYUSE_DIR / "py" / "nodes" / "logic.py",
    "easyuse/py/libs/utils.py": EASYUSE_DIR / "py" / "libs" / "utils.py",
    "florence2/__init__.py": FLORENCE_NODE_DIR / "__init__.py",
    "florence2/nodes.py": FLORENCE_NODE_DIR / "nodes.py",
    "florence2/configuration_florence2.py": (
        FLORENCE_NODE_DIR / "configuration_florence2.py"
    ),
    "florence2/modeling_florence2.py": FLORENCE_NODE_DIR / "modeling_florence2.py",
    "florence2/processing_florence2.py": FLORENCE_NODE_DIR / "processing_florence2.py",
    "florence2/pyproject.toml": FLORENCE_NODE_DIR / "pyproject.toml",
    "comfy/comfyui_version.py": COMFY_CORE_DIR / "comfyui_version.py",
    "comfy/execution.py": COMFY_CORE_DIR / "execution.py",
    "comfy/folder_paths.py": COMFY_CORE_DIR / "folder_paths.py",
    "comfy/nodes.py": COMFY_CORE_DIR / "nodes.py",
    "comfy/comfy_execution/graph_utils.py": (
        COMFY_CORE_DIR / "comfy_execution" / "graph_utils.py"
    ),
    "comfy/comfy_execution/graph.py": COMFY_CORE_DIR / "comfy_execution" / "graph.py",
    "comfy/comfy_execution/caching.py": (
        COMFY_CORE_DIR / "comfy_execution" / "caching.py"
    ),
    "comfy/comfy/model_management.py": COMFY_CORE_DIR / "comfy" / "model_management.py",
    "comfy/comfy/utils.py": COMFY_CORE_DIR / "comfy" / "utils.py",
    "florence_model/model.safetensors": FLORENCE_MODEL_DIR / "model.safetensors",
    "florence_model/config.json": FLORENCE_MODEL_DIR / "config.json",
    "florence_model/tokenizer.json": FLORENCE_MODEL_DIR / "tokenizer.json",
    "florence_model/tokenizer_config.json": FLORENCE_MODEL_DIR / "tokenizer_config.json",
    "florence_model/vocab.json": FLORENCE_MODEL_DIR / "vocab.json",
}
EXPECTED_RUNTIME_STACK_SHA256 = {
    "easyuse/__init__.py": "36d67c76cc51c7dd689f07642d43c7eaf97c3084fff1173ba2d28fb01232fdae",
    "easyuse/pyproject.toml": "0bc2411cc2531237354fa36a68dd1b8279b0e731d81a31e525caa872ed1538d1",
    "easyuse/py/nodes/image.py": "59af86d1f1907f90f72a72da481b346abe7d154546bf4f3624737734d7f11191",
    "easyuse/py/nodes/logic.py": "40fe270baa76dc0563885befaff2d0ea8852cb09f1b99872c82ce90fc22dc4cf",
    "easyuse/py/libs/utils.py": "e14dbbb4f307632c13d00c570c624e6ca6bd238fa3a0f27030849ddedbe9e0a4",
    "florence2/__init__.py": "b18de9dc0005d53c6f3d873b501fc60dee4a6810b74a3722dd0f9420633a04e8",
    "florence2/nodes.py": "38d72460f1ffb08b33b4eef9ca7369c0d37bd11b34eb9359e3ef397fac4dded0",
    "florence2/configuration_florence2.py": "30f88b9b55692035c9a95d17bf8f3fc71bcd64a7228f5f0fde06d81a9f19f18a",
    "florence2/modeling_florence2.py": "a5188b3db76903d2fed00f247be0766d4d7b65fa2783a18ff58848846ee0bef4",
    "florence2/processing_florence2.py": "a5bdbb47419a40f51c0d29aff648283916eea6e4eed7974128e6870583ab21fb",
    "florence2/pyproject.toml": "4578d596f2508e19c4dd28e0d59ccf0dcef2b0fe194e3e77d1a6dcde066183f6",
    "comfy/comfyui_version.py": "3e7afba24947cd37f75c9112c6b18b53e364c4ac919a34d87fa437d47f2f8bc4",
    "comfy/execution.py": "b89508de4be872c4a0d44349bc18d53865faa66f63f5ee186de0640721c65cf9",
    "comfy/folder_paths.py": "da62dbe3cc99c8d2bce4dd1df01c5a0ca149f9ed8522cc477e661629052ce112",
    "comfy/nodes.py": "0932fc588cc72bc1e0257520a739006d151d44ef2971af2fd925455fce93c20f",
    "comfy/comfy_execution/graph_utils.py": "dabb3f75952a1398891ed87ad853d4ea9c929f322ce6997d4ea916adbc2f209d",
    "comfy/comfy_execution/graph.py": "d92ec5087c138c681e833b3dec8c61d37f3b4098aa7ab9bb84cdf6988ceb9414",
    "comfy/comfy_execution/caching.py": "a16b6cc1e0907b425ab620ebe84ce70f585410536bbfb75c9715ac2c038557d3",
    "comfy/comfy/model_management.py": "7b6a2ebfb2b7b0db2f98976d134b5bf01f23d04c2116373bd07cd9c4a14c16bf",
    "comfy/comfy/utils.py": "db177685d6e6d0a070338f984d8f7889d0c1415415a1178c59e05ad02bebf196",
    "florence_model/model.safetensors": "03075d2d2d2bbd3e180b9ba0afae4aa8563226e2d32911656966e05b2f2ee060",
    "florence_model/config.json": "c666d0fe0172d46e115e8fba6cd93cd83714575b33a73005cab8d24ce2a3aa8f",
    "florence_model/tokenizer.json": "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e",
    "florence_model/tokenizer_config.json": "79ffcf43af8ebda99d165f61d243180da2e2639952e41e71e11611c18770489c",
    "florence_model/vocab.json": "394fdc63c71aabe0a9b97117f5d62fb5fcc4d59b2b3ea929a3929e6a53217b3c",
}

TRAIN25_DATASET_ROOT = TRAIN25_ROOT / "datasets"
TRAIN25_OUTPUT_ROOT = TRAIN25_ROOT / "output"
@dataclass(frozen=True)
class ClassSpec:
    slug: str
    label: str
    source_prefix: str
    source_lora: str
    old_directory_name: str

    @property
    def target_lora(self) -> str:
        return f"{self.slug}_train25.safetensors"

    @property
    def old_reference_dir(self) -> Path:
        return OLD_REFERENCE_ROOT / self.old_directory_name

    @property
    def old_reference_prompt_dir(self) -> str:
        return rf"C:\Users\<USER>\Desktop\worst_10_imagenet_val\{self.old_directory_name}"

    @property
    def train25_reference_dir(self) -> Path:
        return TRAIN25_DATASET_ROOT / self.slug

    @property
    def train25_reference_prompt_dir(self) -> str:
        return rf"A:\generalist_lora_fix_2026-08-18\datasets\{self.slug}"

    @property
    def checkpoint_path(self) -> Path:
        job = f"{self.slug}_train25"
        return TRAIN25_OUTPUT_ROOT / job / f"{job}.safetensors"

    @property
    def checkpoint_windows_path(self) -> str:
        job = f"{self.slug}_train25"
        return rf"A:\generalist_lora_fix_2026-08-18\output\{job}\{job}.safetensors"

    @property
    def installed_lora_path(self) -> Path:
        return COMFY_LORA_DIR / self.target_lora


@dataclass(frozen=True)
class CampaignSpec:
    key: str
    run_id: str
    uses_lora: bool

    def target_prefix(self, spec: ClassSpec) -> str:
        return f"{self.run_id}_{spec.slug}"

    @property
    def log_path(self) -> Path:
        return COMFY_USER_DIR / f"{self.run_id}_generation.log"

    @property
    def state_path(self) -> Path:
        return COMFY_USER_DIR / f"{self.run_id}_generation_state.json"

    @property
    def manifest_path(self) -> Path:
        return COMFY_USER_DIR / f"{self.run_id}_generation_manifest.json"

    @property
    def output_manifest_path(self) -> Path:
        return COMFY_USER_DIR / f"{self.run_id}_generation_outputs.json"

    @property
    def lineage_fragment_path(self) -> Path:
        return COMFY_USER_DIR / f"{self.run_id}_lineage_manifest_train_fragment.json"


CAMPAIGNS = {
    "lora": CampaignSpec(
        key="lora",
        run_id="generalist_train25_lora_leakfree_20260825",
        uses_lora=True,
    ),
    "no_lora": CampaignSpec(
        key="no_lora",
        run_id="generalist_train25_nolora_leakfree_20260825",
        uses_lora=False,
    ),
}


CLASSES = (
    ClassSpec(
        "english_foxhound",
        "english foxhound",
        "english foxhound",
        "english foxhound.safetensors",
        "167 - English foxhound",
    ),
    ClassSpec(
        "toy_poodle",
        "toy poodle",
        "toy_poodle",
        "toy poodle.safetensors",
        "265 - toy poodle",
    ),
    ClassSpec(
        "tiger_cat",
        "tiger cat",
        "tiger cat",
        "tiger cat.safetensors",
        "282 - tiger cat",
    ),
    ClassSpec(
        "hair_spray",
        "hair spray",
        "hairspray",
        "hair spray.safetensors",
        "585 - hair spray",
    ),
    ClassSpec(
        "night_snake",
        "night snake",
        "night snake",
        "night snake.safetensors",
        "60 - night snake",
    ),
    ClassSpec(
        "monastery",
        "monastery",
        "monastery",
        "monastery2.safetensors",
        "663 - monastery",
    ),
    ClassSpec(
        "spotlight",
        "spotlight",
        "spotlight",
        "spotlight.safetensors",
        "818 - spotlight",
    ),
    ClassSpec(
        "velvet",
        "velvet",
        "velvet",
        "velvet.safetensors",
        "885 - velvet",
    ),
    ClassSpec(
        "plate",
        "plate",
        "plate",
        "plate2.safetensors",
        "923 - plate",
    ),
    ClassSpec(
        "seashore",
        "seashore",
        "seashore",
        "seashore.safetensors",
        "978 - seashore",
    ),
)


@dataclass(frozen=True)
class SourceEntry:
    ordinal: int
    reference_index: int
    variant_index: int
    source_png: str
    source_prompt_sha256: str
    math_a: int
    noise_seed: int
    caption_seed: int
    reference_filename: str
    reference_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "ordinal": self.ordinal,
            "reference_index": self.reference_index,
            "variant_index": self.variant_index,
            "source_png": self.source_png,
            "source_prompt_sha256": self.source_prompt_sha256,
            "math_a": self.math_a,
            "noise_seed": self.noise_seed,
            "caption_seed": self.caption_seed,
            "reference_filename": self.reference_filename,
            "reference_sha256": self.reference_sha256,
        }


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def initialize_base_component_identity() -> dict[str, str]:
    """Hash the exact FLUX/Qwen/VAE files resolved by the ComfyUI graph."""

    global RUN_BASE_COMPONENT_HASHES, RUN_BASE_COMPONENT_STATS
    hashes: dict[str, str] = {}
    stats: dict[str, tuple[int, int]] = {}
    for role, path in BASE_COMPONENT_PATHS.items():
        require(path.is_file(), f"Componente base ausente para {role}: {path}")
        stat = path.stat()
        require(stat.st_size > 10_000_000, f"Componente base pequeno demais para {role}: {path}")
        hashes[role] = sha256_file(path)
        stats[role] = (stat.st_size, stat.st_mtime_ns)
    require(
        all(re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values()),
        "Hash SHA-256 inválido em componente base",
    )
    RUN_BASE_COMPONENT_HASHES = hashes
    RUN_BASE_COMPONENT_STATS = stats
    return dict(hashes)


def require_base_component_identity() -> dict[str, str]:
    """Return startup hashes and reject a component changed during the run."""

    require(
        RUN_BASE_COMPONENT_HASHES is not None and RUN_BASE_COMPONENT_STATS is not None,
        "Identidade dos componentes base não foi inicializada",
    )
    for role, path in BASE_COMPONENT_PATHS.items():
        require(path.is_file(), f"Componente base desapareceu durante a execução: {path}")
        stat = path.stat()
        require(
            (stat.st_size, stat.st_mtime_ns) == RUN_BASE_COMPONENT_STATS[role],
            f"Componente base mudou durante a execução ({role}): {path}",
        )
    return dict(RUN_BASE_COMPONENT_HASHES)


def initialize_orchestrator_identity() -> dict[str, str | None]:
    """Hash the exact entry point and any imported generation core."""

    global RUN_ORCHESTRATOR_HASHES, RUN_ORCHESTRATOR_STATS
    hashes: dict[str, str | None] = {}
    stats: dict[str, tuple[int, int] | None] = {}
    for role, path in ORCHESTRATOR_PATHS.items():
        if path is None:
            hashes[role] = None
            stats[role] = None
            continue
        require(path.is_file(), f"Orquestrador ausente para {role}: {path}")
        stat = path.stat()
        require(stat.st_size > 0, f"Orquestrador vazio para {role}: {path}")
        hashes[role] = sha256_file(path)
        stats[role] = (stat.st_size, stat.st_mtime_ns)
    require(
        isinstance(hashes.get("entrypoint"), str)
        and re.fullmatch(r"[0-9a-f]{64}", str(hashes["entrypoint"])),
        "Hash SHA-256 inválido para o entrypoint",
    )
    imported_core = hashes.get("imported_core")
    require(
        imported_core is None or re.fullmatch(r"[0-9a-f]{64}", imported_core) is not None,
        "Hash SHA-256 inválido para o core importado",
    )
    RUN_ORCHESTRATOR_HASHES = hashes
    RUN_ORCHESTRATOR_STATS = stats
    return dict(hashes)


def require_orchestrator_identity() -> dict[str, str | None]:
    """Return startup code hashes and reject an in-place code replacement."""

    require(
        RUN_ORCHESTRATOR_HASHES is not None and RUN_ORCHESTRATOR_STATS is not None,
        "Identidade do orquestrador não foi inicializada",
    )
    for role, path in ORCHESTRATOR_PATHS.items():
        if path is None:
            require(
                RUN_ORCHESTRATOR_HASHES[role] is None
                and RUN_ORCHESTRATOR_STATS[role] is None,
                f"Identidade nula inconsistente para {role}",
            )
            continue
        require(path.is_file(), f"Orquestrador desapareceu durante a execução: {path}")
        stat = path.stat()
        require(
            (stat.st_size, stat.st_mtime_ns) == RUN_ORCHESTRATOR_STATS[role],
            f"Código do orquestrador mudou durante a execução ({role}): {path}",
        )
    return dict(RUN_ORCHESTRATOR_HASHES)


def installed_runtime_package_versions() -> dict[str, str]:
    """Read exact distribution versions without importing CUDA libraries."""

    versions: dict[str, str] = {}
    for distribution, expected in EXPECTED_RUNTIME_PACKAGES.items():
        try:
            actual = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(
                f"Distribuição obrigatória ausente no Python do ComfyUI: {distribution}"
            ) from exc
        require(
            actual == expected,
            f"Versão inesperada no Python do ComfyUI: {distribution}={actual}; "
            f"esperava exatamente {expected}",
        )
        versions[distribution] = actual
    return versions


def runtime_stack_scientific_identity(identity: dict[str, Any]) -> dict[str, Any]:
    """Return the path/mtime-independent bytes-and-versions identity."""

    components = identity.get("components")
    require(isinstance(components, dict), "Identidade da pilha sem componentes")
    florence_model = dict(identity["florence_model"])
    florence_model.pop("local_directory", None)
    return {
        "software_versions": identity["software_versions"],
        "declared_component_versions": identity["declared_component_versions"],
        "florence_model": florence_model,
        "component_sha256": {
            name: record["sha256"] for name, record in sorted(components.items())
        },
    }


def initialize_runtime_stack_identity() -> dict[str, Any]:
    """Freeze the exact EasyUse/Florence/Comfy code, model and Python stack."""

    global RUN_RUNTIME_STACK_IDENTITY
    require(
        set(RUNTIME_STACK_PATHS) == set(EXPECTED_RUNTIME_STACK_SHA256),
        "Mapa de componentes runtime e mapa de hashes esperados divergem",
    )
    versions = installed_runtime_package_versions()
    # This exact branch in Florence2ModelLoader selects local load_model(),
    # whose implementation names model.safetensors explicitly.  Blocking any
    # version drift prevents silently falling back to pytorch_model.bin.
    require(
        versions["transformers"] == "5.2.0"
        and versions["safetensors"] == "0.7.0",
        "Branch Florence/safetensors não está congelada",
    )
    records: dict[str, dict[str, Any]] = {}
    for name, path in RUNTIME_STACK_PATHS.items():
        require(path.is_file(), f"Componente runtime ausente ({name}): {path}")
        before = path.stat()
        require(before.st_size > 0, f"Componente runtime vazio ({name}): {path}")
        if name == "florence_model/model.safetensors":
            require(before.st_size > 100_000_000, f"Peso Florence pequeno demais: {path}")
        digest = sha256_file(path)
        after = path.stat()
        require(
            (before.st_size, before.st_mtime_ns)
            == (after.st_size, after.st_mtime_ns),
            f"Componente runtime mudou durante o hash inicial ({name}): {path}",
        )
        require(
            digest == EXPECTED_RUNTIME_STACK_SHA256[name],
            f"SHA-256 runtime inesperado ({name}): {digest}; "
            f"esperava {EXPECTED_RUNTIME_STACK_SHA256[name]}",
        )
        records[name] = {
            "path": str(path),
            "size": after.st_size,
            "mtime_ns": after.st_mtime_ns,
            "sha256": digest,
        }
    identity: dict[str, Any] = {
        "schema_version": 1,
        "software_versions": versions,
        "declared_component_versions": {
            "ComfyUI": EXPECTED_COMFY_VERSION,
            "ComfyUI-Easy-Use_CNR": EXPECTED_EASYUSE_VERSION,
            "ComfyUI-Florence2_CNR": EXPECTED_FLORENCE_CNR_VERSION,
            "source_control": (
                "custom-node directories have no .git metadata; exact local bytes are "
                "identified by the per-file SHA-256 values below"
            ),
        },
        "florence_model": {
            "catalog_name": "Florence-2-base",
            "local_directory": str(FLORENCE_MODEL_DIR),
            "huggingface_revision": FLORENCE_MODEL_HF_REVISION,
            "loader_branch": (
                "transformers>=5 local load_model; explicit model.safetensors + "
                "BartTokenizerFast; no download node"
            ),
            "active_files": [
                "model.safetensors",
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
            ],
            "explicitly_excluded_fallback": "pytorch_model.bin",
        },
        "components": records,
    }
    identity["identity_sha256"] = sha256_bytes(
        canonical_json(runtime_stack_scientific_identity(identity)).encode("utf-8")
    )
    RUN_RUNTIME_STACK_IDENTITY = identity
    return copy.deepcopy(identity)


def require_runtime_stack_identity() -> dict[str, Any]:
    """Reject any in-process code/model replacement before new work is posted."""

    require(
        RUN_RUNTIME_STACK_IDENTITY is not None,
        "Identidade EasyUse/Florence/Comfy não foi inicializada",
    )
    components = RUN_RUNTIME_STACK_IDENTITY.get("components")
    require(isinstance(components, dict), "Identidade runtime sem componentes")
    for name, path in RUNTIME_STACK_PATHS.items():
        require(path.is_file(), f"Componente runtime desapareceu ({name}): {path}")
        record = components.get(name)
        require(isinstance(record, dict), f"Registro runtime ausente: {name}")
        stat = path.stat()
        expected_stat = (int(record["size"]), int(record["mtime_ns"]))
        actual_stat = (stat.st_size, stat.st_mtime_ns)
        if actual_stat != expected_stat:
            actual_hash = sha256_file(path)
            raise RuntimeError(
                f"Componente runtime mudou antes do POST ({name}): {path}; "
                f"stat_esperado={expected_stat}; stat_atual={actual_stat}; "
                f"sha256_esperado={record['sha256']}; sha256_atual={actual_hash}; "
                "nenhum POST foi enviado"
            )
    return copy.deepcopy(RUN_RUNTIME_STACK_IDENTITY)


def runtime_stack_identity_sha256() -> str:
    identity = require_runtime_stack_identity()
    digest = identity.get("identity_sha256")
    require(
        isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None,
        "Digest agregado da pilha runtime inválido",
    )
    return digest


def prompt_sha256(prompt: dict[str, Any]) -> str:
    return sha256_bytes(canonical_json(prompt).encode("utf-8"))


def normalized_path(value: str | Path) -> str:
    return str(value).replace("\\", "/").rstrip("/").casefold()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def node_inputs(
    prompt: dict[str, Any], node_id: str, expected_class: str
) -> dict[str, Any]:
    node = prompt.get(node_id)
    require(isinstance(node, dict), f"Nó {node_id} ausente")
    require(
        node.get("class_type") == expected_class,
        f"Nó {node_id}: esperava {expected_class}, achei {node.get('class_type')!r}",
    )
    inputs = node.get("inputs")
    require(isinstance(inputs, dict), f"Nó {node_id} sem inputs")
    return inputs


def read_png_prompt(path: Path) -> tuple[tuple[int, int], dict[str, Any]]:
    require(path.is_file(), f"PNG ausente: {path}")
    previous_truncated_setting = ImageFile.LOAD_TRUNCATED_IMAGES
    try:
        # Do not inherit a permissive global setting from a custom node.  Both
        # the container and the complete pixel stream must be valid before an
        # existing source/target can participate in provenance or resume.
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with Image.open(path) as image:
                require(image.format == "PNG", f"Arquivo não é PNG válido: {path}")
                size = image.size
                raw_prompt = image.info.get("prompt")
                image.verify()
            # Pillow's verify() checks the container but deliberately does not
            # decode pixels.  Reopen and load so truncated IDAT data also fails.
            with Image.open(path) as decoded:
                require(decoded.format == "PNG", f"Formato mudou ao reabrir: {path}")
                require(decoded.size == size, f"Dimensão mudou ao reabrir: {path}")
                decoded.load()
    except Warning as exc:
        raise RuntimeError(f"Aviso Pillow tratado como erro em {path}: {exc}") from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise RuntimeError(f"PNG truncado/corrompido em {path}: {exc}") from exc
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = previous_truncated_setting
    require(bool(raw_prompt), f"Metadata 'prompt' ausente: {path}")
    try:
        prompt = json.loads(str(raw_prompt))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Metadata 'prompt' inválida em {path}: {exc}") from exc
    require(isinstance(prompt, dict), f"Prompt não é objeto JSON: {path}")
    return size, prompt


def image_files(directory: Path) -> list[Path]:
    require(directory.is_dir(), f"Diretório de referências ausente: {directory}")
    allowed = (".jpg", ".jpeg", ".png", ".webp")
    # Mirror EasyUse exactly: os.listdir -> suffix filter -> sorted names.  A
    # directory named e.g. ``x.png`` would enter EasyUse's index list, so it
    # must be visible to this gate and rejected rather than silently filtered.
    names = sorted(
        name
        for name in os.listdir(directory)
        if any(name.lower().endswith(extension) for extension in allowed)
    )
    paths = [directory / name for name in names]
    for path in paths:
        require(path.is_file(), f"Entrada EasyUse com extensão de imagem não é arquivo: {path}")
    return paths


def reference_expectations(
    spec: ClassSpec, entries: list[SourceEntry]
) -> dict[int, tuple[str, str]]:
    expectations: dict[int, tuple[str, str]] = {}
    for entry in entries:
        candidate = (entry.reference_filename, entry.reference_sha256)
        previous = expectations.setdefault(entry.reference_index, candidate)
        require(
            previous == candidate,
            f"{spec.slug}: SourceEntry inconsistente para referência {entry.reference_index}",
        )
    require(
        set(expectations) == set(range(REFERENCES_PER_CLASS)),
        f"{spec.slug}: SourceEntry não cobre exatamente 0..{REFERENCES_PER_CLASS - 1}",
    )
    return expectations


def freeze_reference_inventory(
    spec: ClassSpec, entries: list[SourceEntry]
) -> dict[str, Any]:
    """Freeze the exact sorted directory view consumed by EasyUse."""

    paths = image_files(spec.train25_reference_dir)
    require(
        len(paths) == REFERENCES_PER_CLASS,
        f"{spec.slug}: inventário EasyUse tem {len(paths)} arquivos; "
        f"esperava {REFERENCES_PER_CLASS}",
    )
    expectations = reference_expectations(spec, entries)
    records: list[dict[str, Any]] = []
    for index, path in enumerate(paths):
        before = path.stat()
        digest = sha256_file(path)
        after = path.stat()
        require(
            (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            f"{spec.slug}: referência mudou enquanto era inventariada: {path}",
        )
        expected_name, expected_hash = expectations[index]
        require(
            path.name == expected_name,
            f"{spec.slug}: ordem EasyUse diverge do SourceEntry em {index}: "
            f"{path.name!r} != {expected_name!r}",
        )
        require(
            digest == expected_hash,
            f"{spec.slug}: hash EasyUse diverge do SourceEntry em {index}: {path.name}",
        )
        records.append(
            {
                "index": index,
                "filename": path.name,
                "size": after.st_size,
                "mtime_ns": after.st_mtime_ns,
                "sha256": digest,
            }
        )
    identity = {
        "ordering": (
            "EasyUse loadImagesForLoop: os.listdir -> lower().endswith"
            "(.jpg,.jpeg,.png,.webp) -> sorted(case-sensitive)"
        ),
        "runtime_directory": str(spec.train25_reference_dir),
        "easyuse_directory": spec.train25_reference_prompt_dir,
        "file_count": len(records),
        "files": records,
    }
    identity["inventory_sha256"] = sha256_bytes(canonical_json(identity).encode("utf-8"))
    return identity


def require_reference_inventory_unchanged(
    spec: ClassSpec, selected_entry: SourceEntry
) -> None:
    """Revalidate EasyUse's sorted view immediately before every new POST.

    Directory membership/order and every size/mtime pair are checked on every
    image.  A stat difference is rehashed for diagnosis but is still rejected.
    The exact reference selected by the current mathInt index is always hashed,
    which also detects content replacement that preserves size and mtime.
    """

    require(
        RUN_REFERENCE_INVENTORIES is not None,
        "Inventários EasyUse não foram inicializados",
    )
    frozen = RUN_REFERENCE_INVENTORIES.get(spec.slug)
    require(isinstance(frozen, dict), f"Inventário EasyUse ausente para {spec.slug}")
    frozen_files = frozen.get("files")
    require(isinstance(frozen_files, list), f"Inventário EasyUse inválido para {spec.slug}")
    current_paths = image_files(spec.train25_reference_dir)
    expected_names = [str(record["filename"]) for record in frozen_files]
    current_names = [path.name for path in current_paths]
    if current_names != expected_names:
        expected_set = set(expected_names)
        current_set = set(current_names)
        added: list[dict[str, Any]] = []
        for path in current_paths:
            if path.name not in expected_set:
                stat = path.stat()
                added.append(
                    {
                        "filename": path.name,
                        "size": stat.st_size,
                        "mtime_ns": stat.st_mtime_ns,
                        "sha256": sha256_file(path),
                    }
                )
        raise RuntimeError(
            f"{spec.slug}: composição/ordem do diretório EasyUse mudou; "
            f"removidos={sorted(expected_set - current_set)!r}; adicionados={added!r}; "
            "nenhum POST foi enviado"
        )
    require(
        len(current_paths) == len(frozen_files) == REFERENCES_PER_CLASS,
        f"{spec.slug}: contagem EasyUse mudou antes do POST",
    )
    for path, record in zip(current_paths, frozen_files, strict=True):
        stat = path.stat()
        expected_stat = (int(record["size"]), int(record["mtime_ns"]))
        actual_stat = (stat.st_size, stat.st_mtime_ns)
        if actual_stat != expected_stat:
            actual_hash = sha256_file(path)
            raise RuntimeError(
                f"{spec.slug}: stat de referência mudou antes do POST: {path.name}; "
                f"esperado={expected_stat}; atual={actual_stat}; "
                f"sha256_esperado={record['sha256']}; sha256_atual={actual_hash}; "
                "nenhum POST foi enviado"
            )
    selected_index = selected_entry.reference_index
    require(
        0 <= selected_index < len(current_paths),
        f"{spec.slug}: índice selecionado fora do inventário: {selected_index}",
    )
    selected_path = current_paths[selected_index]
    selected_before = selected_path.stat()
    selected_hash = sha256_file(selected_path)
    selected_after = selected_path.stat()
    require(
        (selected_before.st_size, selected_before.st_mtime_ns)
        == (selected_after.st_size, selected_after.st_mtime_ns),
        f"{spec.slug}: referência selecionada mudou durante o hash antes do POST: "
        f"{selected_path.name}",
    )
    require(
        selected_path.name == selected_entry.reference_filename
        and selected_hash == selected_entry.reference_sha256,
        f"{spec.slug}: referência selecionada diverge do SourceEntry antes do POST: "
        f"index={selected_index}; filename={selected_path.name}; sha256={selected_hash}; "
        "nenhum POST foi enviado",
    )


def validate_common_graph(
    spec: ClassSpec,
    prompt: dict[str, Any],
    *,
    expected_lora: str | None,
    expected_reference_dir: str | Path,
    expected_prefix: str,
) -> tuple[int, int, int]:
    clip_encode = node_inputs(prompt, "6", "CLIPTextEncode")
    require(clip_encode.get("text") == ["82", 0], "Nó 6 não recebe o prompt do nó 82")
    expected_clip_link = ["77", 1] if expected_lora is not None else ["75", 0]
    require(
        clip_encode.get("clip") == expected_clip_link,
        "Nó 6 não recebe o codificador textual esperado",
    )

    vae = node_inputs(prompt, "10", "VAELoader")
    require(vae.get("vae_name") == EXPECTED_VAE, f"VAE inesperado: {vae.get('vae_name')!r}")

    sampler = node_inputs(prompt, "16", "KSamplerSelect")
    require(sampler.get("sampler_name") == EXPECTED_SAMPLER, "Sampler não é Euler")

    noise = node_inputs(prompt, "25", "RandomNoise")
    noise_seed = noise.get("noise_seed")
    require(isinstance(noise_seed, int) and noise_seed >= 0, "Seed de ruído inválida")

    guidance = node_inputs(prompt, "26", "FluxGuidance")
    require(
        float(guidance.get("guidance")) == EXPECTED_GUIDANCE,
        f"Guidance inesperado: {guidance.get('guidance')!r}",
    )
    require(guidance.get("conditioning") == ["6", 0], "FluxGuidance desconectado do prompt")

    latent = node_inputs(prompt, "47", "EmptyFlux2LatentImage")
    require(latent.get("width") == EXPECTED_WIDTH, "Largura latente não é 1024")
    require(latent.get("height") == EXPECTED_HEIGHT, "Altura latente não é 1024")
    require(latent.get("batch_size") == 1, "Batch de geração não é 1")

    scheduler = node_inputs(prompt, "48", "Flux2Scheduler")
    require(scheduler.get("steps") == EXPECTED_STEPS, "Flux2Scheduler não usa 15 passos")
    require(scheduler.get("width") == EXPECTED_WIDTH, "Scheduler não usa largura 1024")
    require(scheduler.get("height") == EXPECTED_HEIGHT, "Scheduler não usa altura 1024")

    clip = node_inputs(prompt, "75", "CLIPLoader")
    require(clip.get("clip_name") == EXPECTED_CLIP, f"Qwen inesperado: {clip.get('clip_name')!r}")
    require(clip.get("type") == "flux2", "CLIPLoader não está em modo flux2")
    require(clip.get("device") == "default", "Dispositivo do CLIPLoader foi alterado")

    model = node_inputs(prompt, "76", "UNETLoader")
    require(model.get("unet_name") == EXPECTED_MODEL, f"Modelo inesperado: {model.get('unet_name')!r}")
    require(model.get("weight_dtype") == "default", "weight_dtype do modelo foi alterado")

    if expected_lora is not None:
        lora = node_inputs(prompt, "77", "LoraLoader")
        require(lora.get("lora_name") == expected_lora, f"LoRA inesperada: {lora.get('lora_name')!r}")
        require(float(lora.get("strength_model")) == 0.8, "Força do LoRA no modelo não é 0,8")
        require(float(lora.get("strength_clip")) == 1.0, "Força do LoRA no texto não é 1,0")
        require(lora.get("model") == ["76", 0], "LoRA não recebe o modelo FLUX.2")
        require(lora.get("clip") == ["75", 0], "LoRA não recebe o Qwen3")
    else:
        require("77" not in prompt, "Campanha sem LoRA ainda contém o nó 77")
        lora_nodes = [
            node_id
            for node_id, node in prompt.items()
            if isinstance(node, dict) and node.get("class_type") == "LoraLoader"
        ]
        require(not lora_nodes, f"Campanha sem LoRA contém LoraLoader: {lora_nodes}")

    loader = node_inputs(prompt, "78", "easy loadImagesForLoop")
    require(
        normalized_path(str(loader.get("directory", "")))
        == normalized_path(expected_reference_dir),
        f"Diretório de referência inesperado: {loader.get('directory')!r}",
    )
    require(loader.get("start_index") == ["87", 0], "Loader não recebe o índice do nó 87")
    require(loader.get("limit") == -1, "Limite do loader foi alterado")

    florence = node_inputs(prompt, "80", "Florence2Run")
    caption_seed = florence.get("seed")
    require(isinstance(caption_seed, int) and caption_seed >= 0, "Seed do Florence-2 inválida")
    require(florence.get("task") == "detailed_caption", "Florence-2 não usa detailed_caption")
    require(florence.get("max_new_tokens") == 1024, "max_new_tokens do Florence-2 foi alterado")
    require(florence.get("num_beams") == 3, "num_beams do Florence-2 foi alterado")
    require(florence.get("do_sample") is True, "Florence-2 não está amostrando")
    require(florence.get("image") == ["78", 2], "Florence-2 não recebe a referência")

    florence_model = node_inputs(prompt, "81", "Florence2ModelLoader")
    require(florence_model.get("model") == "Florence-2-base", "Modelo Florence-2 inesperado")
    require(florence_model.get("precision") == "fp16", "Precisão Florence-2 não é fp16")
    require(florence_model.get("attention") == "sdpa", "Atenção Florence-2 não é SDPA")

    concatenate = node_inputs(prompt, "82", "StringConcatenate")
    source_text = concatenate.get("string_a")
    require(
        source_text in {spec.label, f"{spec.label}, "},
        f"Prefixo textual da classe é inconsistente: {source_text!r}",
    )
    require(concatenate.get("string_b") == ["80", 2], "Legenda não vem do Florence-2")
    require(concatenate.get("delimiter") == "", "Delimitador textual foi alterado")

    math_node = node_inputs(prompt, "87", "easy mathInt")
    math_a = math_node.get("a")
    require(isinstance(math_a, int) and math_a >= 0, "Índice a do nó 87 é inválido")
    require(math_node.get("b") == VARIANTS_PER_REFERENCE, "Divisor do nó 87 não é 10")
    require(math_node.get("operation") == "divide", "Nó 87 não faz divisão inteira")

    save = node_inputs(prompt, "88", "SaveImage")
    require(save.get("filename_prefix") == expected_prefix, "Prefixo de saída inesperado")
    require(save.get("images") == ["8", 0], "SaveImage não recebe o VAE Decode")

    scale = node_inputs(prompt, "41", "ImageScaleToTotalPixels")
    require(scale.get("upscale_method") == "lanczos", "Upscale não usa Lanczos")
    require(float(scale.get("megapixels")) == 1.0, "Referência não é escalada para 1 MP")
    require(scale.get("resolution_steps") == 1, "resolution_steps foi alterado")
    require(scale.get("image") == ["78", 2], "Escala não recebe a referência")

    node_inputs(prompt, "8", "VAEDecode")
    node_inputs(prompt, "13", "SamplerCustomAdvanced")
    guider = node_inputs(prompt, "22", "BasicGuider")
    expected_model_link = ["77", 0] if expected_lora is not None else ["76", 0]
    require(guider.get("model") == expected_model_link, "BasicGuider recebe modelo inesperado")
    require(guider.get("conditioning") == ["39", 0], "BasicGuider recebe conditioning inesperado")
    node_inputs(prompt, "39", "ReferenceLatent")
    node_inputs(prompt, "40", "VAEEncode")
    return math_a, noise_seed, caption_seed


def source_png_number(spec: ClassSpec, path: Path) -> int:
    match = re.fullmatch(rf"{re.escape(spec.source_prefix)}_(\d{{5}})_\.png", path.name)
    require(bool(match), f"Nome-fonte fora do padrão: {path.name}")
    return int(match.group(1))


def discover_source_entries(spec: ClassSpec) -> tuple[list[SourceEntry], list[str]]:
    old_references = image_files(spec.old_reference_dir)
    train25_references = image_files(spec.train25_reference_dir)
    require(
        len(old_references) == 50,
        f"{spec.slug}: esperava 50 referências antigas; achei {len(old_references)}",
    )
    require(
        len(train25_references) == REFERENCES_PER_CLASS,
        f"{spec.slug}: esperava 25 referências train-only; achei {len(train25_references)}",
    )

    reference_hashes: list[str] = []
    for index, new_path in enumerate(train25_references):
        old_path = old_references[index]
        require(
            new_path.name == old_path.name,
            f"{spec.slug}: referência {index} mudou de nome: {old_path.name} -> {new_path.name}",
        )
        old_hash = sha256_file(old_path)
        new_hash = sha256_file(new_path)
        require(
            new_hash == old_hash,
            f"{spec.slug}: referência train-only difere byte a byte: {new_path.name}",
        )
        reference_hashes.append(new_hash)

    candidates: dict[int, list[tuple[int, Path, dict[str, Any], int, int, int]]] = {
        index: [] for index in range(REFERENCES_PER_CLASS)
    }
    source_paths = sorted(
        OUTPUT_DIR.glob(f"{spec.source_prefix}_*.png"),
        key=lambda path: source_png_number(spec, path),
    )
    require(bool(source_paths), f"{spec.slug}: nenhum PNG-fonte com prefixo {spec.source_prefix!r}")

    for path in source_paths:
        _, prompt = read_png_prompt(path)
        actual_lora = prompt.get("77", {}).get("inputs", {}).get("lora_name")
        if actual_lora != spec.source_lora:
            continue
        math_a, noise_seed, caption_seed = validate_common_graph(
            spec,
            prompt,
            expected_lora=spec.source_lora,
            expected_reference_dir=spec.old_reference_prompt_dir,
            expected_prefix=spec.source_prefix,
        )
        reference_index = math_a // VARIANTS_PER_REFERENCE
        if 0 <= reference_index < REFERENCES_PER_CLASS:
            candidates[reference_index].append(
                (
                    source_png_number(spec, path),
                    path,
                    prompt,
                    math_a,
                    noise_seed,
                    caption_seed,
                )
            )

    selected: list[tuple[int, Path, dict[str, Any], int, int, int]] = []
    notes: list[str] = []
    for reference_index in range(REFERENCES_PER_CLASS):
        group = sorted(candidates[reference_index], key=lambda item: item[0])
        if len(group) == VARIANTS_PER_REFERENCE:
            chosen = group
            actual_a = {item[3] for item in group}
            expected_a = set(
                range(
                    reference_index * VARIANTS_PER_REFERENCE,
                    (reference_index + 1) * VARIANTS_PER_REFERENCE,
                )
            )
            if actual_a != expected_a:
                notes.append(
                    f"linhagem {reference_index}: 10 prompts comprovados por arquivos/sementes, "
                    f"mas valores a={sorted(actual_a)}"
                )
        elif len(group) > VARIANTS_PER_REFERENCE:
            by_math_a: dict[int, list[tuple[int, Path, dict[str, Any], int, int, int]]] = {}
            for item in group:
                by_math_a.setdefault(item[3], []).append(item)
            expected_a = set(
                range(
                    reference_index * VARIANTS_PER_REFERENCE,
                    (reference_index + 1) * VARIANTS_PER_REFERENCE,
                )
            )
            require(
                set(by_math_a) == expected_a,
                f"{spec.slug}: excesso ambíguo de prompts na linhagem {reference_index}",
            )
            chosen = [sorted(by_math_a[a], key=lambda item: item[0])[0] for a in sorted(by_math_a)]
            discarded = [item[1].name for a in sorted(by_math_a) for item in by_math_a[a][1:]]
            notes.append(
                f"linhagem {reference_index}: primeira ocorrência por a; descartadas {discarded}"
            )
        else:
            raise RuntimeError(
                f"{spec.slug}: linhagem {reference_index} tem {len(group)} prompts prováveis; "
                f"eram necessários exatamente {VARIANTS_PER_REFERENCE}"
            )
        selected.extend(chosen)

    require(len(selected) == IMAGES_PER_CLASS, f"{spec.slug}: seleção não totaliza 250 prompts")
    if selected[0][0] != 1:
        notes.append(
            f"série LoRA canônica selecionada começa em {selected[0][1].name} "
            f"(tentativas anteriores com o mesmo prefixo foram rejeitadas pelos metadados)"
        )
    trigger_forms = sorted(
        {
            str(item[2]["82"]["inputs"]["string_a"])
            for item in selected
        }
    )
    if trigger_forms != [f"{spec.label}, "]:
        notes.append(
            f"formas do prefixo textual preservadas exatamente do legado: {trigger_forms!r}"
        )
    entries: list[SourceEntry] = []
    seed_pairs: set[tuple[int, int]] = set()
    for ordinal, item in enumerate(selected):
        _, path, prompt, math_a, noise_seed, caption_seed = item
        reference_index = math_a // VARIANTS_PER_REFERENCE
        expected_reference_index = ordinal // VARIANTS_PER_REFERENCE
        require(
            reference_index == expected_reference_index,
            f"{spec.slug}: ordem de linhagem inesperada no ordinal {ordinal}",
        )
        pair = (noise_seed, caption_seed)
        require(pair not in seed_pairs, f"{spec.slug}: par de sementes duplicado no ordinal {ordinal}")
        seed_pairs.add(pair)
        entries.append(
            SourceEntry(
                ordinal=ordinal,
                reference_index=reference_index,
                variant_index=ordinal % VARIANTS_PER_REFERENCE,
                source_png=path.name,
                source_prompt_sha256=sha256_bytes(canonical_json(prompt).encode("utf-8")),
                math_a=math_a,
                noise_seed=noise_seed,
                caption_seed=caption_seed,
                reference_filename=train25_references[reference_index].name,
                reference_sha256=reference_hashes[reference_index],
            )
        )
    return entries, notes


def build_source_manifest() -> tuple[dict[str, Any], dict[str, list[SourceEntry]]]:
    global RUN_REFERENCE_INVENTORIES
    manifest_classes: list[dict[str, Any]] = []
    entries_by_slug: dict[str, list[SourceEntry]] = {}
    reference_inventories: dict[str, dict[str, Any]] = {}
    for spec in CLASSES:
        entries, notes = discover_source_entries(spec)
        entries_by_slug[spec.slug] = entries
        reference_inventory = freeze_reference_inventory(spec, entries)
        reference_inventories[spec.slug] = reference_inventory
        manifest_classes.append(
            {
                "slug": spec.slug,
                "label": spec.label,
                "source_prefix": spec.source_prefix,
                "source_lora": spec.source_lora,
                "old_reference_directory": spec.old_reference_prompt_dir,
                "train25_reference_directory": spec.train25_reference_prompt_dir,
                "checkpoint_path": spec.checkpoint_windows_path,
                "lineage_resolution_notes": notes,
                "easyuse_reference_inventory": reference_inventory,
                "entries": [entry.as_dict() for entry in entries],
            }
        )
    manifest = {
        "schema_version": 3,
        "source_manifest_id": SOURCE_MANIFEST_ID,
        "scientific_invariants": {
            "classes": len(CLASSES),
            "training_references_per_class": REFERENCES_PER_CLASS,
            "variants_per_reference": VARIANTS_PER_REFERENCE,
            "images_per_class": IMAGES_PER_CLASS,
            "total_images": TOTAL_IMAGES,
            "guidance": EXPECTED_GUIDANCE,
            "sampler": EXPECTED_SAMPLER,
            "scheduler": "Flux2Scheduler",
            "steps": EXPECTED_STEPS,
            "width": EXPECTED_WIDTH,
            "height": EXPECTED_HEIGHT,
            "model": EXPECTED_MODEL,
            "clip": EXPECTED_CLIP,
            "vae": EXPECTED_VAE,
            "lora_strength_model": 0.8,
            "lora_strength_text": 1.0,
            "paired_campaigns_use_identical_entries_and_seed_pairs": len(CAMPAIGNS) > 1,
        },
        "classes": manifest_classes,
    }
    RUN_REFERENCE_INVENTORIES = reference_inventories
    return manifest, entries_by_slug


def campaign_manifest(
    source_manifest: dict[str, Any],
    campaign: CampaignSpec,
    expected_hashes: dict[str, str] | None,
) -> dict[str, Any]:
    base_hashes = require_base_component_identity()
    orchestrator_hashes = require_orchestrator_identity()
    runtime_stack_identity = require_runtime_stack_identity()
    manifest = copy.deepcopy(source_manifest)
    manifest["run_id"] = campaign.run_id
    manifest["campaign"] = {
        "key": campaign.key,
        "uses_lora": campaign.uses_lora,
        "legacy_no_lora_pngs_used": False,
        "authorized_graph_changes": (
            [
                "77.inputs.lora_name",
                "78.inputs.directory",
                "88.inputs.filename_prefix",
            ]
            if campaign.uses_lora
            else [
                "remove node 77 (LoraLoader)",
                "6.inputs.clip: [77,1] -> [75,0]",
                "22.inputs.model: [77,0] -> [76,0]",
                "78.inputs.directory",
                "88.inputs.filename_prefix",
            ]
        ),
    }
    for spec, item in zip(CLASSES, manifest["classes"], strict=True):
        item["target_prefix"] = campaign.target_prefix(spec)
        item["target_lora"] = spec.target_lora if campaign.uses_lora else None
    if campaign.uses_lora:
        require(expected_hashes is not None, "Campanha LoRA sem hashes dos checkpoints")
        manifest["checkpoint_sha256"] = expected_hashes
    else:
        require(expected_hashes is None, "Campanha sem LoRA não deve depender de checkpoints")
        manifest["checkpoint_sha256"] = None
    manifest["base_component_sha256"] = base_hashes
    manifest["base_component_paths"] = {
        role: str(path) for role, path in BASE_COMPONENT_PATHS.items()
    }
    manifest["orchestrator_sha256"] = {
        "entrypoint_sha256": orchestrator_hashes["entrypoint"],
        "imported_core_sha256": orchestrator_hashes["imported_core"],
    }
    manifest["orchestrator_paths"] = {
        role: None if path is None else str(path)
        for role, path in ORCHESTRATOR_PATHS.items()
    }
    manifest["runtime_stack_identity"] = runtime_stack_identity
    return manifest


def audit_summary(manifest: dict[str, Any]) -> str:
    lines = [
        f"source_manifest_id={SOURCE_MANIFEST_ID}",
        f"classes={len(CLASSES)} references/class={REFERENCES_PER_CLASS} "
        f"variants/reference={VARIANTS_PER_REFERENCE} total={TOTAL_IMAGES}",
        f"campaigns={','.join(CAMPAIGNS)}; "
        f"paired_campaigns={str(len(CAMPAIGNS) > 1).lower()}; "
        "source_prompts_and_seed_pairs_preserved=true",
    ]
    for item in manifest["classes"]:
        entries = item["entries"]
        lineages = {entry["reference_index"] for entry in entries}
        pairs = {(entry["noise_seed"], entry["caption_seed"]) for entry in entries}
        notes = item["lineage_resolution_notes"] or ["none"]
        lines.append(
            f"{item['slug']}: prompts={len(entries)} lineages={len(lineages)} "
            f"seed_pairs={len(pairs)} notes={' | '.join(notes)}"
        )
    return "\n".join(lines)


def fsync_directory_when_supported(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(directory, flags)
    except OSError as exc:
        if os.name == "nt" or exc.errno in {
            errno.EACCES,
            errno.EINVAL,
            errno.ENOTSUP,
            errno.EOPNOTSUPP,
            errno.EPERM,
        }:
            return
        raise
    try:
        os.fsync(descriptor)
    except OSError as exc:
        if not (
            os.name == "nt"
            or exc.errno
            in {errno.EACCES, errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM}
        ):
            raise
    finally:
        os.close(descriptor)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    require(path.parent.is_dir(), f"Diretório de escrita atômica ausente: {path.parent}")
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    fsync_directory_when_supported(path.parent)


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    atomic_write_bytes(
        path,
        json.dumps(value, indent=2, ensure_ascii=False).encode("utf-8"),
    )


def atomic_write_canonical_json(path: Path, value: dict[str, Any]) -> None:
    atomic_write_bytes(path, canonical_json(value).encode("utf-8"))


def acquire_lock_file(path: Path) -> Any:
    """Acquire one non-blocking byte lock using the platform stdlib."""

    require(path.parent.is_dir(), f"Diretório do lock ausente: {path.parent}")
    handle = path.open("a+b", buffering=0)
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
            os.fsync(handle.fileno())
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, BlockingIOError) as exc:
        handle.close()
        raise RuntimeError(
            f"Outro runner online já detém o lock compartilhado: {path}"
        ) from exc
    return handle


def release_lock_handle(handle: Any) -> None:
    if handle is None or handle.closed:
        return
    try:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def release_online_runner_lock() -> None:
    global RUNNER_LOCK_HANDLE
    handle = RUNNER_LOCK_HANDLE
    RUNNER_LOCK_HANDLE = None
    release_lock_handle(handle)


def acquire_online_runner_lock() -> Path:
    global RUNNER_LOCK_HANDLE
    require(os.name == "nt", "Execução online exige o Python Windows do ComfyUI")
    require(RUNNER_LOCK_HANDLE is None, "Lock online já inicializado neste processo")
    path = COMFY_USER_DIR / "corrected_generation_campaigns_20260825.runner.lock"
    RUNNER_LOCK_HANDLE = acquire_lock_file(path)
    atexit.register(release_online_runner_lock)
    return path


def persist_adapter_training_inventories(
    campaign: CampaignSpec, entries_by_slug: dict[str, list[SourceEntry]]
) -> None:
    if not campaign.uses_lora:
        return
    for spec in CLASSES:
        evidence = adapter_training_evidence(
            campaign, spec, entries_by_slug[spec.slug]
        )
        path = Path(evidence["training_dataset_inventory_path"])
        document = evidence["inventory_document"]
        expected_hash = evidence["training_dataset_inventory_sha256"]
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"Inventário de fitting inválido: {path}: {exc}") from exc
            require(
                existing == document,
                f"Inventário de fitting existente diverge do config/folder real: {path}",
            )
        else:
            atomic_write_canonical_json(path, document)
        require(
            sha256_file(path) == expected_hash,
            f"Hash físico do inventário de fitting diverge: {path}",
        )


def validate_adapter_training_inventories(
    campaign: CampaignSpec, entries_by_slug: dict[str, list[SourceEntry]]
) -> None:
    if not campaign.uses_lora:
        return
    for spec in CLASSES:
        evidence = adapter_training_evidence(
            campaign, spec, entries_by_slug[spec.slug]
        )
        path = Path(evidence["training_dataset_inventory_path"])
        require(path.is_file(), f"Inventário de fitting ausente no resume: {path}")
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Inventário de fitting inválido: {path}: {exc}") from exc
        require(
            existing == evidence["inventory_document"],
            f"Inventário de fitting diverge do config/folder real no resume: {path}",
        )
        require(
            sha256_file(path) == evidence["training_dataset_inventory_sha256"],
            f"Hash do inventário de fitting diverge no resume: {path}",
        )


def persist_manifest(campaign: CampaignSpec, manifest: dict[str, Any]) -> None:
    path = campaign.manifest_path
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != manifest:
            existing_without_orchestrator = dict(existing)
            current_without_orchestrator = dict(manifest)
            existing_orchestrator = existing_without_orchestrator.pop(
                "orchestrator_sha256", None
            )
            current_orchestrator = current_without_orchestrator.pop(
                "orchestrator_sha256", None
            )
            require(
                existing_without_orchestrator == current_without_orchestrator,
                f"Manifesto existente diverge fora da identidade do orquestrador: {path}",
            )
            require(
                isinstance(existing_orchestrator, dict)
                and isinstance(current_orchestrator, dict)
                and existing_orchestrator.get("entrypoint_sha256")
                in {
                    current_orchestrator.get("entrypoint_sha256"),
                    *PROVENANCE_COMPATIBLE_ENTRYPOINT_SHA256,
                }
                and existing_orchestrator.get("imported_core_sha256")
                in {
                    current_orchestrator.get("imported_core_sha256"),
                    *PROVENANCE_COMPATIBLE_ENTRYPOINT_SHA256,
                },
                f"Manifesto existente possui orquestrador incompatível: {path}",
            )
            # Per-output records retain the predecessor hash.  This global
            # campaign manifest now describes the controller continuing it.
            atomic_write_json(path, manifest)
            return
        require(
            existing == manifest,
            f"Manifesto existente diverge da proveniência atual: {path}",
        )
    else:
        atomic_write_json(path, manifest)


def checkpoint_hashes() -> dict[str, str]:
    missing = [str(spec.checkpoint_path) for spec in CLASSES if not spec.checkpoint_path.is_file()]
    require(
        not missing,
        "Checkpoints finais ainda ausentes; o treinamento não terminou:\n  " + "\n  ".join(missing),
    )
    hashes: dict[str, str] = {}
    for spec in CLASSES:
        require(spec.checkpoint_path.stat().st_size > 10_000_000, f"Checkpoint pequeno demais: {spec.checkpoint_path}")
        hashes[spec.slug] = sha256_file(spec.checkpoint_path)
    return hashes


def install_loras(expected_hashes: dict[str, str]) -> None:
    require(COMFY_LORA_DIR.is_dir(), f"Diretório de LoRAs do ComfyUI ausente: {COMFY_LORA_DIR}")
    # Validate every source before copying any one of them.
    for spec in CLASSES:
        require(
            sha256_file(spec.checkpoint_path) == expected_hashes[spec.slug],
            f"Checkpoint mudou durante o preflight: {spec.checkpoint_path}",
        )
    for spec in CLASSES:
        destination = spec.installed_lora_path
        if destination.exists():
            require(
                sha256_file(destination) == expected_hashes[spec.slug],
                f"LoRA de destino já existe com conteúdo diferente: {destination}",
            )
            continue
        temporary = destination.with_name(destination.name + f".{uuid.uuid4().hex}.tmp")
        shutil.copy2(spec.checkpoint_path, temporary)
        require(
            sha256_file(temporary) == expected_hashes[spec.slug],
            f"Cópia do LoRA falhou na verificação SHA-256: {temporary}",
        )
        # Windows rejects fsync on a descriptor reopened read-only (EBADF).
        # Reopen read/write solely to flush the already hash-validated bytes;
        # no content is modified before the atomic replacement.
        with temporary.open("rb+") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        fsync_directory_when_supported(destination.parent)


def validate_installed_loras(expected_hashes: dict[str, str]) -> None:
    global RUN_INSTALLED_LORA_STATS
    stats: dict[str, tuple[int, int]] = {}
    for spec in CLASSES:
        require(
            spec.installed_lora_path.is_file(),
            f"LoRA não instalada: {spec.installed_lora_path}; use --install-loras",
        )
        require(
            sha256_file(spec.installed_lora_path) == expected_hashes[spec.slug],
            f"LoRA instalada não corresponde ao checkpoint final: {spec.installed_lora_path}",
        )
        stat = spec.installed_lora_path.stat()
        stats[spec.slug] = (stat.st_size, stat.st_mtime_ns)
    RUN_INSTALLED_LORA_STATS = stats


def require_runtime_identities(
    campaign: CampaignSpec,
    expected_hashes: dict[str, str] | None,
) -> None:
    """Refuse work after any component or installed adapter changes in place."""

    require_base_component_identity()
    require_orchestrator_identity()
    require_runtime_stack_identity()
    if not campaign.uses_lora:
        require(
            expected_hashes is None,
            "Campanha no_lora recebeu identidade de checkpoint inesperada",
        )
        return
    require(expected_hashes is not None, "Campanha LoRA sem hashes esperados")
    require(
        RUN_INSTALLED_LORA_STATS is not None,
        "Identidade dos LoRAs instalados não foi inicializada",
    )
    for spec in CLASSES:
        path = spec.installed_lora_path
        require(path.is_file(), f"LoRA instalada desapareceu durante a campanha: {path}")
        stat = path.stat()
        require(
            (stat.st_size, stat.st_mtime_ns) == RUN_INSTALLED_LORA_STATS[spec.slug],
            f"LoRA instalada mudou durante a campanha: {path}",
        )


def source_prompt(spec: ClassSpec, entry: SourceEntry) -> dict[str, Any]:
    path = OUTPUT_DIR / entry.source_png
    _, prompt = read_png_prompt(path)
    actual_hash = sha256_bytes(canonical_json(prompt).encode("utf-8"))
    require(
        actual_hash == entry.source_prompt_sha256,
        f"Prompt-fonte mudou desde o manifesto: {path}",
    )
    return prompt


def target_prompt(
    campaign: CampaignSpec, spec: ClassSpec, entry: SourceEntry
) -> dict[str, Any]:
    prompt = copy.deepcopy(source_prompt(spec, entry))
    if campaign.uses_lora:
        prompt["77"]["inputs"]["lora_name"] = spec.target_lora
        expected_lora: str | None = spec.target_lora
    else:
        del prompt["77"]
        prompt["6"]["inputs"]["clip"] = ["75", 0]
        prompt["22"]["inputs"]["model"] = ["76", 0]
        expected_lora = None
    prompt["78"]["inputs"]["directory"] = spec.train25_reference_prompt_dir
    prompt["88"]["inputs"]["filename_prefix"] = campaign.target_prefix(spec)
    validate_common_graph(
        spec,
        prompt,
        expected_lora=expected_lora,
        expected_reference_dir=spec.train25_reference_prompt_dir,
        expected_prefix=campaign.target_prefix(spec),
    )
    validate_prompt_provenance(campaign, spec, entry, prompt, "grafo derivado em memória")
    return prompt


def validate_prompt_provenance(
    campaign: CampaignSpec,
    spec: ClassSpec,
    entry: SourceEntry,
    prompt: dict[str, Any],
    location: str,
) -> None:
    """Restore a target graph to its source form and require byte-stable JSON."""
    restored = copy.deepcopy(prompt)
    source = source_prompt(spec, entry)
    if campaign.uses_lora:
        restored["77"]["inputs"]["lora_name"] = spec.source_lora
    else:
        restored["77"] = copy.deepcopy(source["77"])
        restored["6"]["inputs"]["clip"] = ["77", 1]
        restored["22"]["inputs"]["model"] = ["77", 0]
    restored["78"]["inputs"]["directory"] = spec.old_reference_prompt_dir
    restored["88"]["inputs"]["filename_prefix"] = spec.source_prefix
    restored_hash = sha256_bytes(canonical_json(restored).encode("utf-8"))
    require(
        restored_hash == entry.source_prompt_sha256,
        f"O grafo em {location} mudou além das transformações autorizadas",
    )


def target_files(campaign: CampaignSpec, spec: ClassSpec) -> list[Path]:
    prefix = campaign.target_prefix(spec)
    pattern = re.compile(rf"{re.escape(prefix)}_(\d{{5}})_\.png")
    files = []
    for path in OUTPUT_DIR.glob(f"{prefix}_*.png"):
        match = pattern.fullmatch(path.name)
        require(bool(match), f"Saída target fora do padrão: {path.name}")
        files.append((int(match.group(1)), path))
    return [path for _, path in sorted(files)]


def validate_target_file(
    campaign: CampaignSpec, spec: ClassSpec, entry: SourceEntry, path: Path
) -> tuple[str, str]:
    size, prompt = read_png_prompt(path)
    require(size == (EXPECTED_WIDTH, EXPECTED_HEIGHT), f"Dimensão inesperada em {path}: {size}")
    math_a, noise_seed, caption_seed = validate_common_graph(
        spec,
        prompt,
        expected_lora=spec.target_lora if campaign.uses_lora else None,
        expected_reference_dir=spec.train25_reference_prompt_dir,
        expected_prefix=campaign.target_prefix(spec),
    )
    require(math_a == entry.math_a, f"Índice de linhagem mudou em {path.name}")
    require(noise_seed == entry.noise_seed, f"Seed de ruído mudou em {path.name}")
    require(caption_seed == entry.caption_seed, f"Seed do Florence-2 mudou em {path.name}")
    require(
        math_a // VARIANTS_PER_REFERENCE == entry.reference_index,
        f"Referência de origem mudou em {path.name}",
    )

    validate_prompt_provenance(campaign, spec, entry, prompt, path.name)
    return sha256_file(path), prompt_sha256(prompt)


def stable_source_id(spec: ClassSpec, entry: SourceEntry) -> str:
    # Content identity is stable across moves/copies and never inferred from a
    # derived filename.  The class namespace prevents accidental cross-label
    # aliasing if identical bytes occur in two classes.
    return f"generalist:{spec.slug}:sha256:{entry.reference_sha256}"


def generation_id(
    campaign: CampaignSpec,
    spec: ClassSpec,
    entry: SourceEntry,
    target_prompt_sha256: str,
) -> str:
    base_hashes = require_base_component_identity()
    orchestrator_hashes = require_orchestrator_identity()
    runtime_identity_hash = runtime_stack_identity_sha256()
    identity = {
        "run_id": campaign.run_id,
        "class_slug": spec.slug,
        "source_id": stable_source_id(spec, entry),
        "ordinal": entry.ordinal,
        "noise_seed": entry.noise_seed,
        "caption_seed": entry.caption_seed,
        "workflow_sha256": target_prompt_sha256,
        "base_model_sha256": base_hashes["base_model"],
        "text_encoder_sha256": base_hashes["text_encoder"],
        "vae_sha256": base_hashes["vae"],
        "entrypoint_sha256": orchestrator_hashes["entrypoint"],
        "imported_core_sha256": orchestrator_hashes["imported_core"],
        "runtime_stack_identity_sha256": runtime_identity_hash,
    }
    return "generation:sha256:" + sha256_bytes(canonical_json(identity).encode("utf-8"))


def generation_pool_id(
    campaign: CampaignSpec,
    checkpoint_hashes_by_slug: dict[str, str] | None,
) -> str:
    """Identify the complete frozen pool independently of classifier subsets."""

    base_hashes = require_base_component_identity()
    orchestrator_hashes = require_orchestrator_identity()
    runtime_identity_hash = runtime_stack_identity_sha256()
    if campaign.uses_lora:
        require(checkpoint_hashes_by_slug is not None, "Pool LoRA sem registry de checkpoints")
        checkpoint_identity: dict[str, str] | None = {
            slug: checkpoint_hashes_by_slug[slug]
            for slug in sorted(checkpoint_hashes_by_slug)
        }
    else:
        require(
            checkpoint_hashes_by_slug is None,
            "Pool sem LoRA não deve depender de checkpoints de adapter",
        )
        checkpoint_identity = None
    require(
        RUN_REFERENCE_INVENTORIES is not None,
        "Pool sem inventários congelados das referências EasyUse",
    )
    reference_inventory_identity = {
        slug: str(inventory["inventory_sha256"])
        for slug, inventory in sorted(RUN_REFERENCE_INVENTORIES.items())
    }
    identity = {
        "run_id": campaign.run_id,
        "source_manifest_id": SOURCE_MANIFEST_ID,
        "adapter_condition": "lora" if campaign.uses_lora else "no_lora",
        "pool_ratio": "10:1",
        "expected_outputs": TOTAL_IMAGES,
        "base_component_sha256": base_hashes,
        "entrypoint_sha256": orchestrator_hashes["entrypoint"],
        "imported_core_sha256": orchestrator_hashes["imported_core"],
        "checkpoint_sha256_by_class": checkpoint_identity,
        "easyuse_reference_inventory_sha256_by_class": reference_inventory_identity,
        "runtime_stack_identity_sha256": runtime_identity_hash,
    }
    return "generation-pool:sha256:" + sha256_bytes(
        canonical_json(identity).encode("utf-8")
    )


def record_with_orchestrator_identity(
    record: dict[str, Any],
    campaign: CampaignSpec,
    checkpoint_hashes_by_slug: dict[str, str] | None,
    entrypoint_sha256: str,
    imported_core_sha256: str | None,
) -> dict[str, Any]:
    """Reconstruct code-dependent IDs while preserving exact run provenance."""

    require(
        re.fullmatch(r"[0-9a-f]{64}", entrypoint_sha256) is not None,
        "Hash de entrypoint inválido no registro",
    )
    require(
        imported_core_sha256 is None
        or re.fullmatch(r"[0-9a-f]{64}", imported_core_sha256) is not None,
        "Hash de core importado inválido no registro",
    )
    adjusted = dict(record)
    adjusted["entrypoint_sha256"] = entrypoint_sha256
    adjusted["imported_core_sha256"] = imported_core_sha256
    generation_identity = {
        "run_id": campaign.run_id,
        "class_slug": adjusted["class_slug"],
        "source_id": adjusted["source_id"],
        "ordinal": adjusted["ordinal"],
        "noise_seed": adjusted["noise_seed"],
        "caption_seed": adjusted["caption_seed"],
        "workflow_sha256": adjusted["target_prompt_sha256"],
        "base_model_sha256": adjusted["base_model_sha256"],
        "text_encoder_sha256": adjusted["text_encoder_sha256"],
        "vae_sha256": adjusted["vae_sha256"],
        "entrypoint_sha256": entrypoint_sha256,
        "imported_core_sha256": imported_core_sha256,
        "runtime_stack_identity_sha256": adjusted["runtime_stack_identity_sha256"],
    }
    adjusted["generation_id"] = "generation:sha256:" + sha256_bytes(
        canonical_json(generation_identity).encode("utf-8")
    )

    if campaign.uses_lora:
        require(checkpoint_hashes_by_slug is not None, "Pool LoRA sem checkpoints")
        checkpoint_identity: dict[str, str] | None = {
            slug: checkpoint_hashes_by_slug[slug]
            for slug in sorted(checkpoint_hashes_by_slug)
        }
    else:
        require(
            checkpoint_hashes_by_slug is None,
            "Pool sem LoRA recebeu checkpoints durante reconstrução",
        )
        checkpoint_identity = None
    require(
        RUN_REFERENCE_INVENTORIES is not None,
        "Reconstrução do pool sem inventários EasyUse",
    )
    reference_inventory_identity = {
        slug: str(inventory["inventory_sha256"])
        for slug, inventory in sorted(RUN_REFERENCE_INVENTORIES.items())
    }
    pool_identity = {
        "run_id": campaign.run_id,
        "source_manifest_id": SOURCE_MANIFEST_ID,
        "adapter_condition": "lora" if campaign.uses_lora else "no_lora",
        "pool_ratio": "10:1",
        "expected_outputs": TOTAL_IMAGES,
        "base_component_sha256": {
            "base_model": adjusted["base_model_sha256"],
            "text_encoder": adjusted["text_encoder_sha256"],
            "vae": adjusted["vae_sha256"],
        },
        "entrypoint_sha256": entrypoint_sha256,
        "imported_core_sha256": imported_core_sha256,
        "checkpoint_sha256_by_class": checkpoint_identity,
        "easyuse_reference_inventory_sha256_by_class": reference_inventory_identity,
        "runtime_stack_identity_sha256": adjusted["runtime_stack_identity_sha256"],
    }
    adjusted["pool_id"] = "generation-pool:sha256:" + sha256_bytes(
        canonical_json(pool_identity).encode("utf-8")
    )
    return adjusted


def generator_fit_source_ids(
    campaign: CampaignSpec, spec: ClassSpec, entries: list[SourceEntry]
) -> list[str]:
    if not campaign.uses_lora:
        return []
    by_reference = {
        entry.reference_index: stable_source_id(spec, entry)
        for entry in entries
    }
    require(
        set(by_reference) == set(range(REFERENCES_PER_CLASS)),
        f"{spec.slug}: IDs de ajuste do gerador não cobrem as "
        f"{REFERENCES_PER_CLASS} fontes de treino",
    )
    return [by_reference[index] for index in range(REFERENCES_PER_CLASS)]


def training_config_path(spec: ClassSpec) -> Path:
    path = spec.checkpoint_path.parent / "config.yaml"
    require(path.is_file(), f"Config de treino do adapter ausente: {path}")
    return path


def yaml_scalar_values(config_text: str, key: str) -> list[str]:
    pattern = re.compile(
        rf"^[ \t]*(?:-[ \t]*)?{re.escape(key)}[ \t]*:[ \t]*(.*?)[ \t\r]*$",
        re.MULTILINE,
    )
    values: list[str] = []
    for match in pattern.finditer(config_text):
        value = match.group(1).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values.append(value)
    return values


def adapter_training_inventory_path(campaign: CampaignSpec, spec: ClassSpec) -> Path:
    return COMFY_USER_DIR / (
        f"{campaign.run_id}_{spec.slug}_adapter_training_inventory.json"
    )


def adapter_training_inventory_document(
    spec: ClassSpec, entries: list[SourceEntry]
) -> dict[str, Any]:
    """Inventory the folder actually named by config.yaml, not an assumed root."""

    config_path = training_config_path(spec)
    config_text = config_path.read_text(encoding="utf-8-sig")
    configured_folders = yaml_scalar_values(config_text, "folder_path")
    require(
        len(configured_folders) == 1,
        f"{spec.slug}: config deve ter exatamente um datasets[].folder_path",
    )
    configured_folder = configured_folders[0]
    require(
        normalized_path(configured_folder)
        == normalized_path(spec.train25_reference_prompt_dir),
        f"{spec.slug}: folder_path do config não corresponde ao fit root esperado: "
        f"{configured_folder!r} != {spec.train25_reference_prompt_dir!r}",
    )

    for key in ("mask_path", "control_path_1", "control_path_2", "control_path_3"):
        values = yaml_scalar_values(config_text, key)
        require(len(values) == 1, f"{spec.slug}: config deve declarar uma vez {key}")
        require(
            values[0].casefold() in {"null", "none", "~", ""},
            f"{spec.slug}: {key} configurado exige inventário explícito: {values[0]!r}",
        )

    caption_ext_values = yaml_scalar_values(config_text, "caption_ext")
    require(
        len(caption_ext_values) == 1 and caption_ext_values[0].lstrip(".").casefold() == "txt",
        f"{spec.slug}: caption_ext inesperado no config",
    )

    root = spec.train25_reference_dir.resolve()
    require(root.is_dir(), f"{spec.slug}: fit root resolvido ausente: {root}")
    allowed_images = {".jpg", ".jpeg", ".png", ".webp"}
    actual_images = sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.casefold() in allowed_images
        ),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    require(
        len(actual_images) == REFERENCES_PER_CLASS,
        f"{spec.slug}: folder_path real contém {len(actual_images)} imagens; "
        f"esperava {REFERENCES_PER_CLASS}",
    )

    by_reference: dict[int, SourceEntry] = {}
    for entry in entries:
        by_reference.setdefault(entry.reference_index, entry)
    require(
        set(by_reference) == set(range(REFERENCES_PER_CLASS)),
        f"{spec.slug}: entradas esperadas do adapter estão incompletas",
    )
    expected_by_hash = {
        by_reference[index].reference_sha256: (
            by_reference[index].reference_filename,
            stable_source_id(spec, by_reference[index]),
        )
        for index in range(REFERENCES_PER_CLASS)
    }
    require(
        len(expected_by_hash) == REFERENCES_PER_CLASS,
        f"{spec.slug}: imagens de fitting duplicadas por conteúdo",
    )

    files: list[dict[str, str]] = []
    bindings: list[dict[str, str]] = []
    observed_hashes: set[str] = set()
    for path in actual_images:
        relative = path.relative_to(root).as_posix()
        digest = sha256_file(path)
        require(digest not in observed_hashes, f"{spec.slug}: imagem duplicada: {relative}")
        observed_hashes.add(digest)
        require(digest in expected_by_hash, f"{spec.slug}: imagem não autorizada: {relative}")
        expected_filename, source_id = expected_by_hash[digest]
        require(
            path.name == expected_filename,
            f"{spec.slug}: nome/h conteúdo divergem: {relative} != {expected_filename}",
        )
        files.append({"relative_path": relative, "sha256": digest, "kind": "image"})
        bindings.append(
            {"relative_path": relative, "sha256": digest, "source_id": source_id}
        )
        caption_path = path.with_suffix(".txt")
        if caption_path.is_file():
            files.append(
                {
                    "relative_path": caption_path.relative_to(root).as_posix(),
                    "sha256": sha256_file(caption_path),
                    "kind": "caption",
                }
            )
    require(
        observed_hashes == set(expected_by_hash),
        f"{spec.slug}: hashes do folder_path não coincidem com as fontes esperadas",
    )

    all_captions = {
        path.resolve()
        for path in root.rglob("*.txt")
        if path.is_file()
    }
    bound_captions = {
        (path.with_suffix(".txt")).resolve()
        for path in actual_images
        if path.with_suffix(".txt").is_file()
    }
    require(
        all_captions == bound_captions,
        f"{spec.slug}: captions órfãs ou não inventariadas no fit root",
    )

    metadata_path = root / ".aitk_size.json"
    if metadata_path.is_file():
        files.append(
            {
                "relative_path": metadata_path.relative_to(root).as_posix(),
                "sha256": sha256_file(metadata_path),
                "kind": "dataset_metadata",
            }
        )
    files.sort(key=lambda item: (item["relative_path"], item["kind"]))
    bindings.sort(key=lambda item: item["relative_path"])
    return {
        "schema_version": 1,
        "configured_folder_path": configured_folder,
        "resolved_folder_path": str(root),
        "files": files,
        "image_source_bindings": bindings,
    }


def adapter_training_evidence(
    campaign: CampaignSpec, spec: ClassSpec, entries: list[SourceEntry]
) -> dict[str, Any]:
    document = adapter_training_inventory_document(spec, entries)
    inventory_path = adapter_training_inventory_path(campaign, spec)
    return {
        "training_config_path": str(training_config_path(spec)),
        "training_config_sha256": sha256_file(training_config_path(spec)),
        "training_dataset_inventory_path": str(inventory_path),
        "training_dataset_inventory_sha256": sha256_bytes(
            canonical_json(document).encode("utf-8")
        ),
        "trainer_revision": TRAINER_REVISION,
        "inventory_document": document,
    }


def adapter_id(
    campaign: CampaignSpec, spec: ClassSpec, checkpoint_sha256: str
) -> str:
    identity = {
        "run_id": campaign.run_id,
        "class_name": spec.slug,
        "checkpoint_sha256": checkpoint_sha256,
    }
    return "adapter:sha256:" + sha256_bytes(canonical_json(identity).encode("utf-8"))


def output_record(
    campaign: CampaignSpec,
    spec: ClassSpec,
    entry: SourceEntry,
    class_entries: list[SourceEntry],
    path: Path,
    target_sha256: str,
    target_prompt_sha256: str,
    checkpoint_hashes_by_slug: dict[str, str] | None,
) -> dict[str, Any]:
    base_hashes = require_base_component_identity()
    orchestrator_hashes = require_orchestrator_identity()
    runtime_identity_hash = runtime_stack_identity_sha256()
    source_id = stable_source_id(spec, entry)
    fit_source_ids = generator_fit_source_ids(campaign, spec, class_entries)
    checkpoint_hash: str | None = None
    if campaign.uses_lora:
        require(checkpoint_hashes_by_slug is not None, "Hash do checkpoint LoRA ausente")
        checkpoint_hash = checkpoint_hashes_by_slug.get(spec.slug)
        require(
            isinstance(checkpoint_hash, str) and re.fullmatch(r"[0-9a-f]{64}", checkpoint_hash),
            f"Hash do checkpoint inválido para {spec.slug}",
        )
    else:
        require(
            checkpoint_hashes_by_slug is None,
            "Campanha no_lora não deve registrar hash de checkpoint",
        )
    generation_run_id = generation_id(
        campaign, spec, entry, target_prompt_sha256
    )
    pool_id = generation_pool_id(campaign, checkpoint_hashes_by_slug)
    record_adapter_id = (
        adapter_id(campaign, spec, checkpoint_hash)
        if checkpoint_hash is not None
        else None
    )
    generation_slot_id = f"{source_id}:slot:{entry.variant_index:02d}"
    generation_intent_sha256 = sha256_bytes(
        canonical_json(
            {
                "source_id": source_id,
                "reference_sha256": entry.reference_sha256,
                "generation_slot_id": generation_slot_id,
                "source_workflow_sha256": entry.source_prompt_sha256,
                "noise_seed": entry.noise_seed,
                "caption_seed": entry.caption_seed,
                "guidance": EXPECTED_GUIDANCE,
                "steps": EXPECTED_STEPS,
                "sampler": EXPECTED_SAMPLER,
                "scheduler": "Flux2Scheduler",
            }
        ).encode("utf-8")
    )
    return {
        "class_slug": spec.slug,
        "class_label": spec.label,
        "ordinal": entry.ordinal,
        "output_index": entry.ordinal + 1,
        "split": "train",
        "augmentation_family": "generative",
        "adapter_condition": "lora" if campaign.uses_lora else "no_lora",
        "adapter_id": record_adapter_id,
        "adapter_class_name": spec.slug if campaign.uses_lora else None,
        "source_id": source_id,
        "source_path": str(spec.train25_reference_dir / entry.reference_filename),
        "target_filename": path.name,
        "target_path": str(path),
        "target_sha256": target_sha256,
        "target_prompt_sha256": target_prompt_sha256,
        "prompt_workflow_sha256": target_prompt_sha256,
        "noise_seed": entry.noise_seed,
        "caption_seed": entry.caption_seed,
        "generation_slot_id": generation_slot_id,
        "generation_intent_sha256": generation_intent_sha256,
        "guidance": EXPECTED_GUIDANCE,
        "steps": EXPECTED_STEPS,
        "sampler": EXPECTED_SAMPLER,
        "scheduler": "Flux2Scheduler",
        "generation_id": generation_run_id,
        "pool_id": pool_id,
        "generation_pool_ratio": "10:1",
        "generator_fit_source_ids": fit_source_ids,
        "checkpoint_sha256": checkpoint_hash,
        "base_model_sha256": base_hashes["base_model"],
        "text_encoder_sha256": base_hashes["text_encoder"],
        "vae_sha256": base_hashes["vae"],
        "entrypoint_sha256": orchestrator_hashes["entrypoint"],
        "imported_core_sha256": orchestrator_hashes["imported_core"],
        "runtime_stack_identity_sha256": runtime_identity_hash,
        "uses_lora": campaign.uses_lora,
        "target_lora": spec.target_lora if campaign.uses_lora else None,
        "lineage": entry.as_dict(),
    }


def output_manifest_document(
    campaign: CampaignSpec, records: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    base_hashes = require_base_component_identity()
    orchestrator_hashes = require_orchestrator_identity()
    runtime_stack_identity = require_runtime_stack_identity()
    class_order = {spec.slug: index for index, spec in enumerate(CLASSES)}
    ordered = sorted(
        records.values(),
        key=lambda item: (class_order[item["class_slug"]], item["ordinal"]),
    )
    return {
        "schema_version": 1,
        "run_id": campaign.run_id,
        "campaign": campaign.key,
        "uses_lora": campaign.uses_lora,
        "base_component_sha256": base_hashes,
        "base_component_paths": {
            role: str(path) for role, path in BASE_COMPONENT_PATHS.items()
        },
        "orchestrator_sha256": {
            "entrypoint_sha256": orchestrator_hashes["entrypoint"],
            "imported_core_sha256": orchestrator_hashes["imported_core"],
        },
        "orchestrator_paths": {
            role: None if path is None else str(path)
            for role, path in ORCHESTRATOR_PATHS.items()
        },
        "runtime_stack_identity": runtime_stack_identity,
        "source_manifest_id": SOURCE_MANIFEST_ID,
        "expected_outputs": TOTAL_IMAGES,
        "completed_outputs": len(ordered),
        "complete": len(ordered) == TOTAL_IMAGES,
        "lineage_contract": {
            "split": "train",
            "augmentation_family": "generative",
            "external_validation_or_test_sources_used": False,
            "source_id_basis": "class namespace + SHA-256 of the real training source bytes",
            "adapter_registry": (
                "class-bound adapter_id + checkpoint SHA-256 + exact generator fit source IDs"
            ),
            "lineage_fragment": str(campaign.lineage_fragment_path),
            "materialization_rule": (
                "When PNGs are copied into a classifier dataset, remap target_path only after "
                "matching target_sha256; preserve source_id/generation_id, merge the train "
                "fragment with separately inventoried real val/test roots, and never infer "
                "ancestry from a filename. External val/test IDs must not be added to "
                "generator_fit_source_ids."
            ),
        },
        "outputs": ordered,
    }


def lineage_fragment_document(
    campaign: CampaignSpec,
    entries_by_slug: dict[str, list[SourceEntry]],
    records: dict[str, dict[str, Any]],
    checkpoint_hashes_by_slug: dict[str, str] | None,
) -> dict[str, Any]:
    lineage_records: list[dict[str, Any]] = []
    adapters: list[dict[str, Any]] = []
    generation_runs: list[dict[str, Any]] = []
    for spec in CLASSES:
        entries = entries_by_slug[spec.slug]
        by_reference: dict[int, SourceEntry] = {}
        for entry in entries:
            by_reference.setdefault(entry.reference_index, entry)
        require(
            set(by_reference) == set(range(REFERENCES_PER_CLASS)),
            f"{spec.slug}: fragmento não cobre as {REFERENCES_PER_CLASS} raízes reais",
        )
        for reference_index in range(REFERENCES_PER_CLASS):
            entry = by_reference[reference_index]
            source_path = str(spec.train25_reference_dir / entry.reference_filename)
            lineage_records.append(
                {
                    "path": source_path,
                    "split": "train",
                    "class_name": spec.slug,
                    "source_id": stable_source_id(spec, entry),
                    "role": "real",
                    "source_path": source_path,
                    "generation_id": None,
                    "traditional_id": None,
                }
            )
        if campaign.uses_lora:
            require(checkpoint_hashes_by_slug is not None, "Registry LoRA sem hashes")
            checkpoint_hash = checkpoint_hashes_by_slug.get(spec.slug)
            require(
                isinstance(checkpoint_hash, str)
                and re.fullmatch(r"[0-9a-f]{64}", checkpoint_hash),
                f"Hash inválido no registry para {spec.slug}",
            )
            training_evidence = adapter_training_evidence(campaign, spec, entries)
            adapters.append(
                {
                    "adapter_id": adapter_id(campaign, spec, checkpoint_hash),
                    "class_name": spec.slug,
                    "checkpoint_sha256": checkpoint_hash,
                    "fit_source_ids": generator_fit_source_ids(campaign, spec, entries),
                    "checkpoint_path": str(spec.checkpoint_path),
                    "training_config_path": training_evidence["training_config_path"],
                    "training_config_sha256": training_evidence["training_config_sha256"],
                    "training_dataset_inventory_path": (
                        training_evidence["training_dataset_inventory_path"]
                    ),
                    "training_dataset_inventory_sha256": (
                        training_evidence["training_dataset_inventory_sha256"]
                    ),
                    "trainer_revision": training_evidence["trainer_revision"],
                }
            )
        else:
            require(
                checkpoint_hashes_by_slug is None,
                "Fragmento no_lora não deve receber hashes de adapters",
            )
    class_order = {spec.slug: index for index, spec in enumerate(CLASSES)}
    ordered_outputs = sorted(
        records.values(),
        key=lambda item: (class_order[item["class_slug"]], item["ordinal"]),
    )
    for record in ordered_outputs:
        lineage_records.append(
            {
                "path": record["target_path"],
                "split": "train",
                "class_name": record["class_slug"],
                "source_id": record["source_id"],
                "role": "synthetic",
                "source_path": record["source_path"],
                "generation_id": record["generation_id"],
                "traditional_id": None,
            }
        )
        generation_runs.append(
            {
                "generation_id": record["generation_id"],
                "pool_id": record["pool_id"],
                "generator_fit_source_ids": record["generator_fit_source_ids"],
                "adapter_condition": record["adapter_condition"],
                "adapter_id": record["adapter_id"],
                "adapter_class_name": record["adapter_class_name"],
                "pool_ratio": record["generation_pool_ratio"],
                "generation_slot_id": record["generation_slot_id"],
                "generation_intent_sha256": record["generation_intent_sha256"],
                "generation_seed": record["noise_seed"],
                "caption_seed": record["caption_seed"],
                "guidance": record["guidance"],
                "steps": record["steps"],
                "sampler": record["sampler"],
                "scheduler": record["scheduler"],
                "workflow_sha256": record["prompt_workflow_sha256"],
                "checkpoint_sha256": record["checkpoint_sha256"],
                "base_model_sha256": record["base_model_sha256"],
                "text_encoder_sha256": record["text_encoder_sha256"],
                "vae_sha256": record["vae_sha256"],
                "entrypoint_sha256": record["entrypoint_sha256"],
                "imported_core_sha256": record["imported_core_sha256"],
                "runtime_stack_identity_sha256": record[
                    "runtime_stack_identity_sha256"
                ],
            }
        )
    return {
        "schema_version": 2,
        "records": lineage_records,
        "adapters": adapters,
        "generation_runs": generation_runs,
        "traditional_runs": [],
    }


def validate_recorded_outputs(
    campaign: CampaignSpec,
    entries_by_slug: dict[str, list[SourceEntry]],
    records: dict[str, dict[str, Any]],
    checkpoint_hashes_by_slug: dict[str, str] | None,
) -> None:
    path = campaign.output_manifest_path
    if path.exists():
        validate_adapter_training_inventories(campaign, entries_by_slug)
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Manifesto de saídas inválido: {path}: {exc}") from exc
        require(existing.get("schema_version") == 1, f"Schema inesperado em {path}")
        require(existing.get("run_id") == campaign.run_id, f"run_id inesperado em {path}")
        require(existing.get("campaign") == campaign.key, f"Campanha inesperada em {path}")
        require(existing.get("uses_lora") is campaign.uses_lora, f"uses_lora inesperado em {path}")
        require(
            existing.get("base_component_sha256") == require_base_component_identity(),
            f"Hashes dos componentes base divergem em {path}",
        )
        require(
            existing.get("base_component_paths")
            == {role: str(component_path) for role, component_path in BASE_COMPONENT_PATHS.items()},
            f"Paths dos componentes base divergem em {path}",
        )
        orchestrator_hashes = require_orchestrator_identity()
        existing_orchestrator_hashes = existing.get("orchestrator_sha256")
        require(
            isinstance(existing_orchestrator_hashes, dict),
            f"Hashes do orquestrador inválidos em {path}",
        )
        accepted_entrypoint_hashes = {
            orchestrator_hashes["entrypoint"],
            *PROVENANCE_COMPATIBLE_ENTRYPOINT_SHA256,
        }
        require(
            existing_orchestrator_hashes.get("entrypoint_sha256")
            in accepted_entrypoint_hashes
            and existing_orchestrator_hashes.get("imported_core_sha256")
            in {
                orchestrator_hashes["imported_core"],
                *PROVENANCE_COMPATIBLE_ENTRYPOINT_SHA256,
            },
            f"Hashes do orquestrador divergem em {path}",
        )
        require(
            existing.get("orchestrator_paths")
            == {
                role: None if component_path is None else str(component_path)
                for role, component_path in ORCHESTRATOR_PATHS.items()
            },
            f"Paths do orquestrador divergem em {path}",
        )
        require(
            existing.get("runtime_stack_identity") == require_runtime_stack_identity(),
            f"Identidade EasyUse/Florence/Comfy diverge em {path}",
        )
        require(
            existing.get("source_manifest_id") == SOURCE_MANIFEST_ID,
            f"Manifesto de origem inesperado em {path}",
        )
        require(existing.get("expected_outputs") == TOTAL_IMAGES, f"Total esperado diverge em {path}")
        require(
            existing.get("lineage_contract")
            == output_manifest_document(campaign, records)["lineage_contract"],
            f"Contrato de linhagem diverge em {path}",
        )
        existing_outputs = existing.get("outputs")
        require(isinstance(existing_outputs, list), f"Campo outputs inválido em {path}")
        seen: set[str] = set()
        for record in existing_outputs:
            require(isinstance(record, dict), f"Registro de saída inválido em {path}")
            filename = record.get("target_filename")
            require(isinstance(filename, str) and filename, f"target_filename inválido em {path}")
            require(filename not in seen, f"Saída duplicada no manifesto: {filename}")
            seen.add(filename)
            require(filename in records, f"Manifesto registra PNG ausente ou não validado: {filename}")
            expected_record = dict(records[filename])
            recorded_entrypoint_hash = record.get("entrypoint_sha256")
            require(
                recorded_entrypoint_hash in accepted_entrypoint_hashes,
                f"Hash do entrypoint não reconhecido para {filename}",
            )
            require(
                record.get("imported_core_sha256")
                in {
                    expected_record.get("imported_core_sha256"),
                    *PROVENANCE_COMPATIBLE_ENTRYPOINT_SHA256,
                },
                f"Hash do core importado diverge para {filename}",
            )
            # Preserve and independently reconstruct every code-dependent ID
            # for the exact entry point that generated this older PNG.
            expected_record = record_with_orchestrator_identity(
                expected_record,
                campaign,
                checkpoint_hashes_by_slug,
                recorded_entrypoint_hash,
                record.get("imported_core_sha256"),
            )
            require(
                record == expected_record,
                f"Proveniência ou hash diverge para a saída existente: {filename}",
            )
            records[filename] = record
        require(
            existing.get("completed_outputs") == len(existing_outputs),
            f"Contagem interna divergente em {path}",
        )
        require(
            existing.get("complete") is (len(existing_outputs) == TOTAL_IMAGES),
            f"Flag complete divergente em {path}",
        )
    lineage_path = campaign.lineage_fragment_path
    if lineage_path.exists():
        try:
            existing_lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Fragmento de linhagem inválido: {lineage_path}: {exc}") from exc
        expected_lineage = lineage_fragment_document(
            campaign, entries_by_slug, records, checkpoint_hashes_by_slug
        )
        require(existing_lineage.get("schema_version") == 2, f"Schema inválido em {lineage_path}")
        require(
            existing_lineage.get("adapters") == expected_lineage["adapters"],
            f"Registry class-bound de adapters diverge em {lineage_path}",
        )
        existing_runs = existing_lineage.get("generation_runs")
        require(isinstance(existing_runs, list), f"generation_runs inválido em {lineage_path}")
        expected_runs_by_id = {
            run["generation_id"]: run for run in expected_lineage["generation_runs"]
        }
        seen_run_ids: set[str] = set()
        for run in existing_runs:
            require(isinstance(run, dict), f"generation_run inválido em {lineage_path}")
            run_id = run.get("generation_id")
            require(
                isinstance(run_id, str) and run_id not in seen_run_ids,
                f"generation_id ausente ou duplicado em {lineage_path}: {run_id!r}",
            )
            seen_run_ids.add(run_id)
            require(
                expected_runs_by_id.get(run_id) == run,
                f"generation_run diverge ou não possui PNG validado: {run_id}",
            )
        existing_lineage_records = existing_lineage.get("records")
        require(isinstance(existing_lineage_records, list), f"records inválido em {lineage_path}")
        expected_by_path = {record["path"]: record for record in expected_lineage["records"]}
        seen_lineage_paths: set[str] = set()
        existing_real_paths: set[str] = set()
        for record in existing_lineage_records:
            require(isinstance(record, dict), f"Registro de linhagem inválido em {lineage_path}")
            record_path = record.get("path")
            require(
                isinstance(record_path, str) and record_path not in seen_lineage_paths,
                f"Path ausente ou duplicado em {lineage_path}: {record_path!r}",
            )
            seen_lineage_paths.add(record_path)
            if record.get("role") == "real":
                existing_real_paths.add(record_path)
            require(
                expected_by_path.get(record_path) == record,
                f"Registro de linhagem diverge ou aponta para arquivo ausente: {record_path}",
            )
        expected_real_paths = {
            record["path"]
            for record in expected_lineage["records"]
            if record["role"] == "real"
        }
        require(
            existing_real_paths == expected_real_paths,
            f"Fragmento não cobre exatamente as "
            f"{len(CLASSES) * REFERENCES_PER_CLASS} raízes reais train-only: {lineage_path}",
        )


def persist_output_manifest(
    campaign: CampaignSpec,
    entries_by_slug: dict[str, list[SourceEntry]],
    records: dict[str, dict[str, Any]],
    checkpoint_hashes_by_slug: dict[str, str] | None,
) -> None:
    persist_adapter_training_inventories(campaign, entries_by_slug)
    atomic_write_json(campaign.output_manifest_path, output_manifest_document(campaign, records))
    atomic_write_json(
        campaign.lineage_fragment_path,
        lineage_fragment_document(
            campaign, entries_by_slug, records, checkpoint_hashes_by_slug
        ),
    )


def validate_existing_targets(
    campaign: CampaignSpec,
    entries_by_slug: dict[str, list[SourceEntry]],
    checkpoint_hashes_by_slug: dict[str, str] | None,
    previous_state: dict[str, Any] | None,
) -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
    completed: dict[str, int] = {}
    records: dict[str, dict[str, Any]] = {}
    pending_target_filename: str | None = None
    pending_orchestrator_hashes: dict[str, str | None] | None = None
    pending = None if previous_state is None else previous_state.get("pending_prompt")
    if isinstance(pending, dict):
        candidate_target = pending.get("target_filename")
        require(
            isinstance(candidate_target, str) and candidate_target,
            "pending_prompt sem target_filename válido",
        )
        pending_target_filename = candidate_target
        pending_entrypoint = pending.get("entrypoint_sha256")
        pending_imported_core = pending.get("imported_core_sha256")
        if pending_entrypoint is None and campaign.output_manifest_path.is_file():
            # Migration for the single pending created by the predecessor that
            # did not yet store code identity in pending_prompt itself.
            previous_manifest = json.loads(
                campaign.output_manifest_path.read_text(encoding="utf-8")
            )
            previous_orchestrator = previous_manifest.get("orchestrator_sha256", {})
            pending_entrypoint = previous_orchestrator.get("entrypoint_sha256")
            pending_imported_core = previous_orchestrator.get("imported_core_sha256")
        current_orchestrator = require_orchestrator_identity()
        require(
            pending_entrypoint
            in {
                current_orchestrator["entrypoint"],
                *PROVENANCE_COMPATIBLE_ENTRYPOINT_SHA256,
            },
            "pending_prompt possui identidade de entrypoint não reconhecida",
        )
        require(
            pending_imported_core == current_orchestrator["imported_core"],
            "pending_prompt possui identidade de core importado divergente",
        )
        pending_orchestrator_hashes = {
            "entrypoint_sha256": pending_entrypoint,
            "imported_core_sha256": pending_imported_core,
        }
    for spec in CLASSES:
        prefix = campaign.target_prefix(spec)
        files = target_files(campaign, spec)
        require(
            len(files) <= IMAGES_PER_CLASS,
            f"{spec.slug}: {len(files)} saídas, acima do total esperado {IMAGES_PER_CLASS}",
        )
        for index, path in enumerate(files, start=1):
            expected_name = f"{prefix}_{index:05d}_.png"
            require(
                path.name == expected_name,
                f"{spec.slug}: sequência não contígua; esperava {expected_name}, achei {path.name}",
            )
            entry = entries_by_slug[spec.slug][index - 1]
            target_hash, target_prompt_hash = validate_target_file(
                campaign, spec, entry, path
            )
            record = output_record(
                campaign,
                spec,
                entry,
                entries_by_slug[spec.slug],
                path,
                target_hash,
                target_prompt_hash,
                checkpoint_hashes_by_slug,
            )
            if path.name == pending_target_filename:
                require(
                    pending_orchestrator_hashes is not None,
                    f"Identidade do pending ausente para {path.name}",
                )
                record = record_with_orchestrator_identity(
                    record,
                    campaign,
                    checkpoint_hashes_by_slug,
                    str(pending_orchestrator_hashes["entrypoint_sha256"]),
                    pending_orchestrator_hashes["imported_core_sha256"],
                )
            require(path.name not in records, f"Nome de saída duplicado: {path.name}")
            records[path.name] = record
        completed[spec.slug] = len(files)
    validate_recorded_outputs(
        campaign, entries_by_slug, records, checkpoint_hashes_by_slug
    )
    return completed, records


def log(campaign: CampaignSpec, message: str) -> None:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
    print(line, flush=True)
    with campaign.log_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def write_state(
    campaign: CampaignSpec,
    completed: dict[str, int],
    status: str,
    detail: str = "",
    pending_prompt: dict[str, Any] | None = None,
) -> None:
    total_completed = sum(completed.values())
    base_hashes = require_base_component_identity()
    runtime_identity_hash = runtime_stack_identity_sha256()
    state = {
        "run_id": campaign.run_id,
        "campaign": campaign.key,
        "uses_lora": campaign.uses_lora,
        "base_component_sha256": base_hashes,
        "runtime_stack_identity_sha256": runtime_identity_hash,
        "status": status,
        "completed_by_class": completed,
        "completed": total_completed,
        "total": TOTAL_IMAGES,
        "detail": detail,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "manifest": str(campaign.manifest_path),
        "output_manifest": str(campaign.output_manifest_path),
        "lineage_fragment": str(campaign.lineage_fragment_path),
        "pending_prompt": pending_prompt,
        "target_prefixes": {spec.slug: campaign.target_prefix(spec) for spec in CLASSES},
        "target_loras": {
            spec.slug: spec.target_lora if campaign.uses_lora else None for spec in CLASSES
        },
    }
    atomic_write_json(campaign.state_path, state)


def load_state(campaign: CampaignSpec) -> dict[str, Any] | None:
    if not campaign.state_path.exists():
        return None
    try:
        state = json.loads(campaign.state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Estado de geração inválido: {campaign.state_path}: {exc}") from exc
    require(isinstance(state, dict), f"Estado não é objeto JSON: {campaign.state_path}")
    require(state.get("run_id") == campaign.run_id, "run_id diverge no estado de geração")
    require(state.get("campaign") == campaign.key, "campaign diverge no estado de geração")
    require(state.get("uses_lora") is campaign.uses_lora, "uses_lora diverge no estado")
    require(
        state.get("runtime_stack_identity_sha256") == runtime_stack_identity_sha256(),
        "Identidade EasyUse/Florence/Comfy diverge no estado de geração",
    )
    return state


def api_json(path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        API_BASE + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} em {path}: {body}") from exc
    except URLError as exc:
        raise RuntimeError(f"ComfyUI indisponível em {API_BASE}: {exc}") from exc


def descriptor_choices(descriptor: Any) -> list[Any] | None:
    """Return choices from both legacy and current ComfyUI combo schemas."""

    if not isinstance(descriptor, (list, tuple)) or not descriptor:
        return None
    direct = descriptor[0]
    if isinstance(direct, (list, tuple)):
        return list(direct)
    if direct == "COMBO" and len(descriptor) >= 2 and isinstance(descriptor[1], dict):
        options = descriptor[1].get("options")
        if isinstance(options, (list, tuple)):
            return list(options)
    return None


def catalog_choices(
    object_info: dict[str, Any], class_type: str, input_name: str
) -> list[Any]:
    node_info = object_info.get(class_type)
    require(isinstance(node_info, dict), f"ComfyUI não oferece o nó {class_type}")
    inputs = node_info.get("input")
    require(isinstance(inputs, dict), f"Catálogo inválido para o nó {class_type}")
    descriptor: Any = None
    for section in ("required", "optional"):
        section_inputs = inputs.get(section, {})
        if isinstance(section_inputs, dict) and input_name in section_inputs:
            descriptor = section_inputs[input_name]
            break
    require(
        isinstance(descriptor, (list, tuple)) and descriptor,
        f"ComfyUI não publicou o catálogo {class_type}.{input_name}",
    )
    choices = descriptor_choices(descriptor)
    require(
        choices is not None,
        f"{class_type}.{input_name} não é um catálogo enumerável",
    )
    return choices


def validate_prompt_against_object_info(
    prompt: dict[str, Any], object_info: dict[str, Any], context: str
) -> None:
    for node_id, node in prompt.items():
        require(isinstance(node, dict), f"{context}: nó {node_id} inválido")
        class_type = node.get("class_type")
        require(
            isinstance(class_type, str) and class_type in object_info,
            f"{context}: class_type indisponível no ComfyUI: {class_type!r}",
        )
        node_catalog = object_info[class_type]
        input_catalog = node_catalog.get("input", {}) if isinstance(node_catalog, dict) else {}
        schema_inputs: dict[str, Any] = {}
        if isinstance(input_catalog, dict):
            for section in ("required", "optional"):
                values = input_catalog.get(section, {})
                if isinstance(values, dict):
                    schema_inputs.update(values)
        for input_name, value in node.get("inputs", {}).items():
            descriptor = schema_inputs.get(input_name)
            if not isinstance(descriptor, (list, tuple)) or not descriptor:
                continue
            choices = descriptor_choices(descriptor)
            if choices is None:
                continue
            is_link = (
                isinstance(value, list)
                and len(value) == 2
                and isinstance(value[0], str)
                and isinstance(value[1], int)
            )
            if not is_link:
                require(
                    value in choices,
                    f"{context}: {class_type}.{input_name}={value!r} "
                    "não está no catálogo do ComfyUI",
                )

    required_catalog_values = [
        ("10", "VAELoader", "vae_name", EXPECTED_VAE),
        ("16", "KSamplerSelect", "sampler_name", EXPECTED_SAMPLER),
        ("75", "CLIPLoader", "clip_name", EXPECTED_CLIP),
        ("76", "UNETLoader", "unet_name", EXPECTED_MODEL),
        ("81", "Florence2ModelLoader", "model", "Florence-2-base"),
    ]
    if "77" in prompt:
        required_catalog_values.append(
            ("77", "LoraLoader", "lora_name", prompt["77"]["inputs"]["lora_name"])
        )
    for node_id, class_type, input_name, expected in required_catalog_values:
        require(
            prompt.get(node_id, {}).get("class_type") == class_type,
            f"{context}: nó esperado {node_id}/{class_type} ausente",
        )
        choices = catalog_choices(object_info, class_type, input_name)
        require(
            expected in choices,
            f"{context}: arquivo/opção ausente no ComfyUI: "
            f"{class_type}.{input_name}={expected!r}",
        )


def validate_derived_campaign_graphs(
    campaign: CampaignSpec,
    entries_by_slug: dict[str, list[SourceEntry]],
    object_info: dict[str, Any] | None = None,
) -> int:
    derived = 0
    for spec in CLASSES:
        for entry in entries_by_slug[spec.slug]:
            prompt = target_prompt(campaign, spec, entry)
            if campaign.uses_lora:
                require("77" in prompt, "Grafo LoRA derivado sem nó 77")
            else:
                require("77" not in prompt, "Grafo no_lora derivado contém nó 77")
            if object_info is not None:
                validate_prompt_against_object_info(
                    prompt,
                    object_info,
                    f"{campaign.key}/{spec.slug}/{entry.ordinal + 1}",
                )
            derived += 1
    return derived


def validate_system_stats(stats: dict[str, Any]) -> str:
    require(isinstance(stats, dict), "Resposta /system_stats não é objeto JSON")
    system = stats.get("system")
    require(isinstance(system, dict), "/system_stats.system ausente ou inválido")
    require(
        system.get("comfyui_version") == EXPECTED_COMFY_VERSION,
        f"ComfyUI carregado tem versão {system.get('comfyui_version')!r}; "
        f"esperava exatamente {EXPECTED_COMFY_VERSION}",
    )
    devices = stats.get("devices")
    require(isinstance(devices, list) and devices, "ComfyUI não informou nenhum dispositivo")
    gpu_devices = [
        device
        for device in devices
        if isinstance(device, dict)
        and (
            "cuda" in str(device.get("type", "")).lower()
            or "nvidia" in str(device.get("name", "")).lower()
        )
    ]
    require(gpu_devices, "ComfyUI não informou dispositivo CUDA/NVIDIA")
    return str(gpu_devices[0].get("name", "desconhecido"))


def online_preflight(
    campaign: CampaignSpec, entries_by_slug: dict[str, list[SourceEntry]]
) -> tuple[str, int]:
    stats = api_json("/system_stats")
    device_name = validate_system_stats(stats)
    object_info = api_json("/object_info")
    require(isinstance(object_info, dict) and object_info, "Catálogo /object_info vazio")
    derived = validate_derived_campaign_graphs(campaign, entries_by_slug, object_info)
    return device_name, derived


def require_empty_queue_before_new_post(campaign: CampaignSpec) -> None:
    """Refuse to mix this sequential campaign with any queued remote work.

    A previously persisted prompt is reconciled before the generation loop is
    entered.  Therefore, at this point even a prompt carrying this campaign's
    client ID would be an invariant violation rather than permission to enqueue
    a second prompt.  This check intentionally runs before a new local pending
    intent is written, so a foreign queue cannot create an orphan local intent.
    """

    queue_payload = api_json("/queue")
    require(isinstance(queue_payload, dict), "Resposta inválida de /queue antes do POST")
    counts: dict[str, int] = {}
    for queue_name in ("queue_running", "queue_pending"):
        queue_items = queue_payload.get(queue_name)
        require(
            isinstance(queue_items, list),
            f"Campo {queue_name} inválido em /queue antes do POST",
        )
        counts[queue_name] = len(queue_items)
    require(
        sum(counts.values()) == 0,
        f"Fila ComfyUI não exclusiva antes de novo POST da campanha {campaign.key}: "
        f"running={counts['queue_running']}, pending={counts['queue_pending']}. "
        "Nenhum prompt foi cancelado ou enviado.",
    )


def wait_for_prompt(prompt_id: str, timeout_seconds: int) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            history = api_json(f"/history/{prompt_id}")
        except TimeoutError:
            # O ComfyUI pode ficar temporariamente sem responder à consulta HTTP
            # enquanto a GPU finaliza/salva uma imagem. O prompt continua ativo e
            # repetir somente este GET é seguro; o limite global abaixo permanece.
            time.sleep(2)
            continue
        item = history.get(prompt_id)
        if item is not None:
            status = item.get("status", {})
            if status.get("status_str") == "error" or not status.get("completed", False):
                raise RuntimeError(
                    f"Prompt {prompt_id} falhou: {json.dumps(status, ensure_ascii=False)}"
                )
            return item
        time.sleep(2)
    raise RuntimeError(f"Timeout aguardando prompt {prompt_id}")


def generated_filename(history_item: dict[str, Any]) -> str:
    images = history_item.get("outputs", {}).get("88", {}).get("images", [])
    require(len(images) == 1, f"SaveImage retornou {len(images)} imagens; esperado 1")
    return str(images[0].get("filename", ""))


def unpack_remote_prompt(raw: Any, location: str) -> dict[str, Any] | None:
    if isinstance(raw, (list, tuple)) and len(raw) >= 4:
        prompt_id = raw[1]
        prompt = raw[2]
        extra = raw[3]
    elif isinstance(raw, dict):
        prompt_id = raw.get("prompt_id")
        prompt = raw.get("prompt")
        extra = raw.get("extra_data", {})
    else:
        return None
    if not isinstance(prompt_id, str) or not isinstance(prompt, dict):
        return None
    if not isinstance(extra, dict):
        extra = {}
    return {
        "prompt_id": prompt_id,
        "prompt": prompt,
        "prompt_sha256": prompt_sha256(prompt),
        "client_id": extra.get("client_id"),
        "location": location,
    }


def remote_prompt_candidates(
    pending_prompt: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    queue_payload = api_json("/queue")
    require(isinstance(queue_payload, dict), "Resposta inválida de /queue")
    candidates: list[dict[str, Any]] = []
    for queue_name in ("queue_running", "queue_pending"):
        queue_items = queue_payload.get(queue_name, [])
        require(isinstance(queue_items, list), f"Campo {queue_name} inválido em /queue")
        for raw in queue_items:
            item = unpack_remote_prompt(raw, queue_name)
            if item is not None:
                candidates.append(item)

    pending_id = pending_prompt.get("prompt_id")
    history_path = f"/history/{pending_id}" if pending_id else "/history"
    history_payload = api_json(history_path)
    require(isinstance(history_payload, dict), f"Resposta inválida de {history_path}")
    history_items: dict[str, Any] = {}
    for history_id, history_item in history_payload.items():
        if not isinstance(history_item, dict):
            continue
        raw_prompt = history_item.get("prompt")
        unpacked = unpack_remote_prompt(raw_prompt, "history")
        if unpacked is None and isinstance(raw_prompt, dict):
            unpacked = unpack_remote_prompt(
                {
                    "prompt_id": str(history_id),
                    "prompt": raw_prompt,
                    "extra_data": history_item.get("extra_data", {}),
                },
                "history",
            )
        if unpacked is None:
            continue
        history_items[unpacked["prompt_id"]] = history_item
        candidates.append(unpacked)

    expected_hash = pending_prompt["target_prompt_sha256"]
    client_id = pending_prompt["client_id"]
    if pending_id:
        matched = [item for item in candidates if item["prompt_id"] == pending_id]
        for item in matched:
            require(
                item["prompt_sha256"] == expected_hash,
                f"Prompt remoto {pending_id} tem grafo diferente do intent persistido",
            )
            if item.get("client_id") is not None:
                require(
                    item["client_id"] == client_id,
                    f"Prompt remoto {pending_id} pertence a outro client_id",
                )
    else:
        matched = [
            item
            for item in candidates
            if item.get("client_id") == client_id
            and item["prompt_sha256"] == expected_hash
        ]
    unique_ids = {item["prompt_id"] for item in matched}
    require(
        len(unique_ids) <= 1,
        "Mais de um prompt remoto corresponde ao mesmo intent; intervenção manual necessária",
    )
    return matched, history_items


def pending_entry(
    campaign: CampaignSpec,
    pending_prompt: dict[str, Any],
    entries_by_slug: dict[str, list[SourceEntry]],
) -> tuple[ClassSpec, SourceEntry, Path]:
    require(isinstance(pending_prompt, dict), "pending_prompt inválido no estado")
    require(pending_prompt.get("campaign") == campaign.key, "Pending pertence a outra campanha")
    slug = pending_prompt.get("class_slug")
    specs = {spec.slug: spec for spec in CLASSES}
    require(slug in specs, f"Classe inválida no pending: {slug!r}")
    ordinal = pending_prompt.get("ordinal")
    require(isinstance(ordinal, int), "Ordinal inválido no pending")
    require(0 <= ordinal < IMAGES_PER_CLASS, "Ordinal fora do intervalo no pending")
    spec = specs[str(slug)]
    entry = entries_by_slug[spec.slug][ordinal]
    expected_name = f"{campaign.target_prefix(spec)}_{ordinal + 1:05d}_.png"
    require(
        pending_prompt.get("target_filename") == expected_name,
        "Nome-alvo do pending diverge da entrada esperada",
    )
    require(
        pending_prompt.get("source_entry") == entry.as_dict(),
        "Linhagem do pending diverge do manifesto-fonte",
    )
    expected_prompt = target_prompt(campaign, spec, entry)
    require(
        pending_prompt.get("target_prompt_sha256") == prompt_sha256(expected_prompt),
        "Hash do grafo-alvo diverge no pending",
    )
    client_id = pending_prompt.get("client_id")
    require(isinstance(client_id, str) and client_id, "client_id ausente no pending")
    prompt_id = pending_prompt.get("prompt_id")
    require(prompt_id is None or isinstance(prompt_id, str), "prompt_id inválido no pending")
    return spec, entry, OUTPUT_DIR / expected_name


def finalize_reconciled_output(
    campaign: CampaignSpec,
    spec: ClassSpec,
    entry: SourceEntry,
    path: Path,
    entries_by_slug: dict[str, list[SourceEntry]],
    completed: dict[str, int],
    records: dict[str, dict[str, Any]],
    checkpoint_hashes_by_slug: dict[str, str] | None,
) -> None:
    require_runtime_identities(campaign, checkpoint_hashes_by_slug)
    require(path.is_file(), f"Prompt remoto concluiu, mas o PNG não existe: {path}")
    require(
        completed[spec.slug] in {entry.ordinal, entry.ordinal + 1},
        f"Contagem local incompatível com o pending de {spec.slug}/{entry.ordinal + 1}",
    )
    target_hash, target_prompt_hash = validate_target_file(
        campaign, spec, entry, path
    )
    record = output_record(
        campaign,
        spec,
        entry,
        entries_by_slug[spec.slug],
        path,
        target_hash,
        target_prompt_hash,
        checkpoint_hashes_by_slug,
    )
    existing = records.get(path.name)
    if existing is not None:
        expected_with_recorded_identity = record_with_orchestrator_identity(
            record,
            campaign,
            checkpoint_hashes_by_slug,
            str(existing.get("entrypoint_sha256")),
            existing.get("imported_core_sha256"),
        )
        require(
            existing == expected_with_recorded_identity,
            f"Registro divergente para {path.name}",
        )
        record = existing
    records[path.name] = record
    completed[spec.slug] = entry.ordinal + 1
    persist_output_manifest(
        campaign, entries_by_slug, records, checkpoint_hashes_by_slug
    )


def reconcile_pending_prompt(
    campaign: CampaignSpec,
    state: dict[str, Any] | None,
    entries_by_slug: dict[str, list[SourceEntry]],
    completed: dict[str, int],
    records: dict[str, dict[str, Any]],
    checkpoint_hashes_by_slug: dict[str, str] | None,
    acknowledge_lost: bool,
) -> None:
    pending_prompt = None if state is None else state.get("pending_prompt")
    if pending_prompt is None:
        require(
            not acknowledge_lost,
            "--acknowledge-lost-pending foi usado, mas não existe pending_prompt",
        )
        return
    spec, entry, target_path = pending_entry(campaign, pending_prompt, entries_by_slug)
    if target_path.is_file():
        finalize_reconciled_output(
            campaign,
            spec,
            entry,
            target_path,
            entries_by_slug,
            completed,
            records,
            checkpoint_hashes_by_slug,
        )
        write_state(campaign, completed, "reconciled", "PNG pendente validado", None)
        log(campaign, f"Pending reconciliado pelo PNG existente: {target_path.name}")
        return

    matched, history_items = remote_prompt_candidates(pending_prompt)
    if matched:
        prompt_id = matched[0]["prompt_id"]
        pending_prompt = dict(pending_prompt)
        pending_prompt["prompt_id"] = prompt_id
        history_item = history_items.get(prompt_id)
        still_queued = any(
            item["location"] in {"queue_running", "queue_pending"}
            for item in matched
        )
        if history_item is not None:
            status = history_item.get("status", {})
            if status.get("completed") is True:
                filename = generated_filename(history_item)
                require(
                    filename == target_path.name,
                    f"Histórico retornou {filename!r}; esperado {target_path.name!r}",
                )
                finalize_reconciled_output(
                    campaign,
                    spec,
                    entry,
                    target_path,
                    entries_by_slug,
                    completed,
                    records,
                    checkpoint_hashes_by_slug,
                )
                write_state(campaign, completed, "reconciled", "Histórico remoto validado", None)
                log(campaign, f"Pending reconciliado pelo histórico: {target_path.name}")
                return
            if status.get("status_str") == "error":
                if acknowledge_lost and not still_queued:
                    write_state(
                        campaign,
                        completed,
                        "reconciled_failed_remote",
                        f"Prompt remoto {prompt_id} falhou e foi reconhecido explicitamente",
                        None,
                    )
                    log(campaign, f"Falha remota {prompt_id} reconhecida; pending liberado")
                    return
                write_state(
                    campaign,
                    completed,
                    "remote_error",
                    f"Prompt {prompt_id} falhou; confirme antes de liberar",
                    pending_prompt,
                )
                raise RuntimeError(
                    f"O prompt pendente {prompt_id} falhou no ComfyUI. Após inspecionar a falha, "
                    "execute novamente com --acknowledge-lost-pending; nada foi reenfileirado."
                )
        pending_prompt["phase"] = "remote_inflight"
        write_state(
            campaign,
            completed,
            "remote_inflight",
            f"Prompt {prompt_id} ainda está na fila ou sem conclusão confirmada",
            pending_prompt,
        )
        raise RuntimeError(
            f"O prompt pendente {prompt_id} ainda está no ComfyUI. Aguarde-o terminar e "
            "execute este runner novamente; nenhum trabalho alheio foi cancelado e nada foi reenfileirado."
        )

    if acknowledge_lost:
        write_state(
            campaign,
            completed,
            "reconciled_missing_remote",
            "Pending ausente de PNG, fila e histórico; liberação explicitamente reconhecida",
            None,
        )
        log(campaign, "Pending órfão explicitamente reconhecido e liberado")
        return
    write_state(
        campaign,
        completed,
        "unresolved_pending",
        "Pending ausente de PNG, fila e histórico; nenhum reenvio realizado",
        pending_prompt,
    )
    raise RuntimeError(
        "Há um pending_prompt que não aparece como PNG, na fila nem no histórico do ComfyUI. "
        "Confirme manualmente que ele não está em execução e então repita com "
        "--acknowledge-lost-pending. Nada foi reenfileirado."
    )


def make_pending_prompt(
    campaign: CampaignSpec,
    spec: ClassSpec,
    entry: SourceEntry,
    prompt: dict[str, Any],
) -> dict[str, Any]:
    orchestrator_hashes = require_orchestrator_identity()
    return {
        "schema_version": 1,
        "campaign": campaign.key,
        "phase": "intent_before_post",
        "class_slug": spec.slug,
        "ordinal": entry.ordinal,
        "target_filename": f"{campaign.target_prefix(spec)}_{entry.ordinal + 1:05d}_.png",
        "target_prompt_sha256": prompt_sha256(prompt),
        "client_id": str(uuid.uuid4()),
        "prompt_id": None,
        "entrypoint_sha256": orchestrator_hashes["entrypoint"],
        "imported_core_sha256": orchestrator_hashes["imported_core"],
        "source_entry": entry.as_dict(),
        "intent_persisted_at": datetime.now().isoformat(timespec="seconds"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--campaign",
        choices=tuple(CAMPAIGNS),
        default="lora" if "lora" in CAMPAIGNS else next(iter(CAMPAIGNS)),
        help="Campanha configurada a executar.",
    )
    parser.add_argument(
        "--audit-source-only",
        action="store_true",
        help=(
            "Prova a linhagem e a identidade das referências configuradas sem escrever "
            "nem acessar a API."
        ),
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Faz o preflight da campanha, grava o manifesto e valida saídas, sem gerar.",
    )
    parser.add_argument(
        "--install-loras",
        action="store_true",
        help="Copia atomicamente os checkpoints finais configurados para models/loras.",
    )
    parser.add_argument(
        "--max-new-images",
        type=int,
        default=None,
        help="Limita o total de imagens novas nesta execução (útil para teste inicial).",
    )
    parser.add_argument(
        "--acknowledge-lost-pending",
        action="store_true",
        help=(
            "Após inspeção manual, libera um pending que comprovadamente não está em PNG, "
            "fila ou histórico. Nunca cancela prompts."
        ),
    )
    parser.add_argument("--timeout", type=int, default=1_800)
    args = parser.parse_args()
    campaign = CAMPAIGNS[args.campaign]

    require(OUTPUT_DIR.is_dir(), f"Diretório de saída do ComfyUI ausente: {OUTPUT_DIR}")
    source_manifest, entries_by_slug = build_source_manifest()
    if args.audit_source_only:
        require(not args.install_loras, "--audit-source-only não instala LoRAs")
        require(args.max_new_images is None, "--audit-source-only não gera imagens")
        require(
            not args.acknowledge_lost_pending,
            "--audit-source-only não reconcilia pending remoto",
        )
        if os.name == "nt":
            audit_runtime_identity = initialize_runtime_stack_identity()
            print(
                "runtime_stack_identity_sha256="
                f"{audit_runtime_identity['identity_sha256']}; "
                f"components={len(audit_runtime_identity['components'])}; "
                "software_versions="
                + canonical_json(audit_runtime_identity["software_versions"]),
                flush=True,
            )
        else:
            print(
                "runtime_stack_identity=skipped_on_wsl; "
                "Windows audit validates the exact ComfyUI venv and runtime files",
                flush=True,
            )
        print(audit_summary(source_manifest))
        campaign_graph_counts = {
            key: validate_derived_campaign_graphs(paired_campaign, entries_by_slug)
            for key, paired_campaign in CAMPAIGNS.items()
        }
        derived = sum(campaign_graph_counts.values())
        rendered_counts = "; ".join(
            f"{key}={count}" for key, count in campaign_graph_counts.items()
        )
        no_lora_loaders = 0 if "no_lora" in campaign_graph_counts else "not_applicable"
        print(
            f"derived_graphs_validated={derived}; {rendered_counts}; "
            "source_seed_pairs_preserved=true; "
            f"paired_campaign_seed_check={str(len(CAMPAIGNS) > 1).lower()}; "
            f"no_lora_lora_loaders={no_lora_loaders}"
        )
        return 0

    runner_lock_path = acquire_online_runner_lock()
    print(f"online_runner_lock={runner_lock_path}", flush=True)

    if args.preflight_only:
        require(args.max_new_images is None, "--preflight-only não aceita --max-new-images")

    runtime_stack_identity = initialize_runtime_stack_identity()
    print(
        "runtime_stack_identity_sha256="
        f"{runtime_stack_identity['identity_sha256']}; "
        f"components={len(runtime_stack_identity['components'])}; "
        "software_versions="
        + canonical_json(runtime_stack_identity["software_versions"]),
        flush=True,
    )

    expected_hashes: dict[str, str] | None = None
    if campaign.uses_lora:
        expected_hashes = checkpoint_hashes()
        if args.install_loras:
            install_loras(expected_hashes)
        validate_installed_loras(expected_hashes)
    else:
        require(not args.install_loras, "A campanha no_lora não aceita --install-loras")
    base_hashes = initialize_base_component_identity()
    orchestrator_hashes = initialize_orchestrator_identity()
    print(
        "base_component_sha256="
        + canonical_json(base_hashes),
        flush=True,
    )
    print(
        "orchestrator_sha256="
        + canonical_json(orchestrator_hashes),
        flush=True,
    )
    manifest = campaign_manifest(source_manifest, campaign, expected_hashes)
    previous_state = load_state(campaign)
    completed, records = validate_existing_targets(
        campaign, entries_by_slug, expected_hashes, previous_state
    )
    total_completed = sum(completed.values())
    previous_pending = None if previous_state is None else previous_state.get("pending_prompt")
    write_state(
        campaign,
        completed,
        "preflighting",
        "Validando servidor, grafos, nós e catálogos; ainda não está ready",
        previous_pending,
    )

    # The online check deliberately precedes every "ready" write.  It validates
    # every derived graph against the live node and file catalogs.
    device_name, derived_online = online_preflight(campaign, entries_by_slug)
    persist_manifest(campaign, manifest)
    persist_output_manifest(campaign, entries_by_slug, records, expected_hashes)
    reconcile_pending_prompt(
        campaign,
        previous_state,
        entries_by_slug,
        completed,
        records,
        expected_hashes,
        args.acknowledge_lost_pending,
    )
    total_completed = sum(completed.values())
    if args.preflight_only:
        write_state(
            campaign,
            completed,
            "ready" if total_completed < TOTAL_IMAGES else "complete",
        )
        lora_status = (
            f"LoRAs={len(CLASSES)}" if campaign.uses_lora else "LoraLoader=ausente"
        )
        log(
            campaign,
            f"Preflight online {campaign.key} concluído em {device_name}: fontes={TOTAL_IMAGES}, "
            f"grafos={derived_online}, {lora_status}, saídas válidas="
            f"{total_completed}/{TOTAL_IMAGES}; nós/modelos/catálogos=ok"
        )
        return 0

    if args.max_new_images is not None:
        require(args.max_new_images >= 1, "--max-new-images deve ser positivo")
        generation_limit = min(args.max_new_images, TOTAL_IMAGES - total_completed)
    else:
        generation_limit = TOTAL_IMAGES - total_completed

    log(
        campaign,
        f"Campanha={campaign.key}; ComfyUI disponível em {device_name}; "
        f"já concluídas={total_completed}; "
        f"gerar agora={generation_limit}; guidance={EXPECTED_GUIDANCE}; "
        f"{EXPECTED_SAMPLER}/Flux2Scheduler={EXPECTED_STEPS}"
    )
    write_state(campaign, completed, "running")
    generated_now = 0
    pending_prompt: dict[str, Any] | None = None

    try:
        for spec in CLASSES:
            entries = entries_by_slug[spec.slug]
            start = completed[spec.slug]
            for local_index in range(start, IMAGES_PER_CLASS):
                if generated_now >= generation_limit:
                    break
                entry = entries[local_index]
                prompt = target_prompt(campaign, spec, entry)
                pending_prompt = make_pending_prompt(campaign, spec, entry, prompt)
                # Keep the two mutable external inputs as close to POST as
                # possible.  Both gates run before persisting a new local
                # intent, so their failure cannot create an orphan pending.
                require_empty_queue_before_new_post(campaign)
                require_reference_inventory_unchanged(spec, entry)
                require_runtime_identities(campaign, expected_hashes)
                write_state(
                    campaign,
                    completed,
                    "running",
                    "Intent persistido atomicamente antes do POST",
                    pending_prompt,
                )
                response = api_json(
                    "/prompt",
                    {"prompt": prompt, "client_id": pending_prompt["client_id"]},
                )
                response_prompt_id = response.get("prompt_id")
                pending_prompt = dict(pending_prompt)
                pending_prompt["phase"] = "post_response_received"
                pending_prompt["prompt_id"] = (
                    str(response_prompt_id) if response_prompt_id else None
                )
                pending_prompt["post_response_at"] = datetime.now().isoformat(
                    timespec="seconds"
                )
                write_state(
                    campaign,
                    completed,
                    "running",
                    "Resposta do POST persistida atomicamente",
                    pending_prompt,
                )
                node_errors = response.get("node_errors") or {}
                require(
                    not node_errors,
                    f"Validação ComfyUI falhou em {spec.slug}/{local_index + 1}: "
                    f"{json.dumps(node_errors, ensure_ascii=False)}",
                )
                prompt_id = pending_prompt["prompt_id"]
                require(bool(prompt_id), f"Resposta sem prompt_id: {response}")
                history_item = wait_for_prompt(str(prompt_id), args.timeout)
                pending_prompt["phase"] = "history_completed"
                pending_prompt["history_completed_at"] = datetime.now().isoformat(
                    timespec="seconds"
                )
                write_state(
                    campaign,
                    completed,
                    "running",
                    "Conclusão remota persistida; validando PNG",
                    pending_prompt,
                )
                require_runtime_identities(campaign, expected_hashes)
                filename = generated_filename(history_item)
                expected_name = (
                    f"{campaign.target_prefix(spec)}_{local_index + 1:05d}_.png"
                )
                require(
                    filename == expected_name,
                    f"Nome inesperado: {filename!r}; esperado {expected_name!r}",
                )
                path = OUTPUT_DIR / filename
                target_hash, target_prompt_hash = validate_target_file(
                    campaign, spec, entry, path
                )
                record = output_record(
                    campaign,
                    spec,
                    entry,
                    entries,
                    path,
                    target_hash,
                    target_prompt_hash,
                    expected_hashes,
                )
                records[filename] = record
                persist_output_manifest(
                    campaign, entries_by_slug, records, expected_hashes
                )
                completed[spec.slug] = local_index + 1
                generated_now += 1
                pending_prompt = None
                write_state(campaign, completed, "running", pending_prompt=None)
                log(
                    campaign,
                    f"{sum(completed.values())}/{TOTAL_IMAGES}: {filename}; "
                    f"ref={entry.reference_filename}; variante={entry.variant_index}; "
                    f"source={entry.source_png}"
                )
            if generated_now >= generation_limit:
                break
    except Exception as exc:
        write_state(campaign, completed, "error", str(exc), pending_prompt)
        log(campaign, f"ERRO após {sum(completed.values())}/{TOTAL_IMAGES}: {exc}")
        raise

    final_total = sum(completed.values())
    final_status = "complete" if final_total == TOTAL_IMAGES else "paused_after_limit"
    write_state(campaign, completed, final_status)
    log(
        campaign,
        f"Execução {campaign.key} encerrada: status={final_status}; "
        f"concluídas={final_total}/{TOTAL_IMAGES}",
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrompido pelo usuário", file=sys.stderr)
        raise SystemExit(130)
