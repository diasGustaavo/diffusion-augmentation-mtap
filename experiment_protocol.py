"""Canonical classifier protocol shared by every experiment launcher."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
from datetime import datetime, timedelta
from pathlib import Path


CANONICAL_IMAGE_SIZE = 224
CANONICAL_BATCH_SIZE = 32
CANONICAL_EPOCHS = 300
CANONICAL_LEARNING_RATE = 3e-4
CANONICAL_N_SPLITS = 5
CANONICAL_SEED = 42
CANONICAL_EARLY_STOPPING_PATIENCE = 50
CANONICAL_EARLY_STOPPING_MIN_DELTA = 1e-4
CANONICAL_USE_IMAGENET_WEIGHTS = False
CANONICAL_FREEZE_BASE = False
CANONICAL_OPTIMIZER_NAME = "adamw"
CANONICAL_MOMENTUM = 0.9
CANONICAL_WEIGHT_DECAY = 1e-4
CANONICAL_REDUCE_LR_FACTOR = 0.5
CANONICAL_REDUCE_LR_PATIENCE = 15
CANONICAL_REDUCE_LR_MIN_LR = 1e-6
CANONICAL_REDUCE_LR_MIN_DELTA = 1e-4
CANONICAL_STOP_ON_MIN_LR_PATIENCE = 15
CANONICAL_AUGMENTATION_ROTATION_DEG = 5.0
CANONICAL_AUGMENTATION_WIDTH_SHIFT = 0.1
CANONICAL_AUGMENTATION_HEIGHT_SHIFT = 0.1
CANONICAL_AUGMENTATION_SHEAR = 0.1
CANONICAL_AUGMENTATION_ZOOM = 0.1
CANONICAL_AUGMENTATION_HORIZONTAL_FLIP = True
CANONICAL_AUGMENTATION_FILL_MODE = "nearest"
CANONICAL_LOAD_IMAGES_INTO_MEMORY = True
CANONICAL_IMAGE_LOADING_BACKEND = "pillow_uint8_preload"
CANONICAL_IMAGE_RESIZE_METHOD = "PIL.Image.Resampling.BILINEAR"
CLASSIFIER_PROTOCOL_REVISION = "2026-08-25-lineage-safe-v4"
_CANONICAL_UTC_TIMESTAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z"
)


def is_canonical_utc_timestamp(value: object) -> bool:
    """Accept a real ISO-8601 UTC instant written only in canonical ``Z`` form."""

    if not isinstance(value, str) or _CANONICAL_UTC_TIMESTAMP.fullmatch(value) is None:
        return False
    try:
        parsed = datetime.fromisoformat(f"{value[:-1]}+00:00")
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == timedelta(0)


def dependency_versions() -> dict[str, str]:
    packages = (
        "tensorflow",
        "keras",
        "scikit-learn",
        "numpy",
        "scipy",
        "pandas",
        "pillow",
        "matplotlib",
        "seaborn",
        "jsonschema",
        "PyYAML",
    )
    return {name: importlib.metadata.version(name) for name in packages}


def classifier_code_fingerprint() -> str:
    code_root = Path(__file__).resolve().parent
    file_names = (
        "efficientnetv2b0_kfold_runner.py",
        "lineage_cv.py",
        "experiment_protocol.py",
        "variant_protocol.py",
        "lineage_manifest.schema.json",
    )
    hashes: dict[str, str] = {}
    for name in file_names:
        digest = hashlib.sha256((code_root / name).read_bytes()).hexdigest()
        hashes[name] = digest
    canonical = json.dumps(hashes, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


CANONICAL_PROTOCOL = {
    "protocol_revision": CLASSIFIER_PROTOCOL_REVISION,
    "image_size": CANONICAL_IMAGE_SIZE,
    "batch_size": CANONICAL_BATCH_SIZE,
    "epochs": CANONICAL_EPOCHS,
    "learning_rate": CANONICAL_LEARNING_RATE,
    "n_splits": CANONICAL_N_SPLITS,
    "seed": CANONICAL_SEED,
    "early_stopping_patience": CANONICAL_EARLY_STOPPING_PATIENCE,
    "early_stopping_min_delta": CANONICAL_EARLY_STOPPING_MIN_DELTA,
    "use_imagenet_weights": CANONICAL_USE_IMAGENET_WEIGHTS,
    "freeze_base": CANONICAL_FREEZE_BASE,
    "optimizer_name": CANONICAL_OPTIMIZER_NAME,
    "momentum": CANONICAL_MOMENTUM,
    "weight_decay": CANONICAL_WEIGHT_DECAY,
    "reduce_lr_factor": CANONICAL_REDUCE_LR_FACTOR,
    "reduce_lr_patience": CANONICAL_REDUCE_LR_PATIENCE,
    "reduce_lr_min_lr": CANONICAL_REDUCE_LR_MIN_LR,
    "reduce_lr_min_delta": CANONICAL_REDUCE_LR_MIN_DELTA,
    "stop_on_min_lr_patience": CANONICAL_STOP_ON_MIN_LR_PATIENCE,
    "augmentation_rotation_deg": CANONICAL_AUGMENTATION_ROTATION_DEG,
    "augmentation_width_shift": CANONICAL_AUGMENTATION_WIDTH_SHIFT,
    "augmentation_height_shift": CANONICAL_AUGMENTATION_HEIGHT_SHIFT,
    "augmentation_shear": CANONICAL_AUGMENTATION_SHEAR,
    "augmentation_zoom": CANONICAL_AUGMENTATION_ZOOM,
    "augmentation_horizontal_flip": CANONICAL_AUGMENTATION_HORIZONTAL_FLIP,
    "augmentation_fill_mode": CANONICAL_AUGMENTATION_FILL_MODE,
    "load_images_into_memory": CANONICAL_LOAD_IMAGES_INTO_MEMORY,
    "image_loading_backend": CANONICAL_IMAGE_LOADING_BACKEND,
    "image_resize_method": CANONICAL_IMAGE_RESIZE_METHOD,
    "max_train_samples_per_class": None,
    "max_eval_samples_per_class": None,
}
