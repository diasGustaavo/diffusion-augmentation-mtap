"""Pure, TensorFlow-free definition of the seven predeclared classifier heads."""

from __future__ import annotations


BACKBONE_FEATURE_COUNT = 1280

VARIANT_SPECS = [
    {"variant_name": "Variant_A", "dense_units": [512, 256], "dropout_rate": 0.2},
    {"variant_name": "Variant_B", "dense_units": [256, 128], "dropout_rate": 0.2},
    {"variant_name": "Variant_C", "dense_units": [512, 256, 128], "dropout_rate": 0.2},
    {"variant_name": "Variant_D", "dense_units": [128], "dropout_rate": 0.2},
    {"variant_name": "Variant_E", "dense_units": [96], "dropout_rate": 0.2},
    {"variant_name": "Variant_G", "dense_units": [64], "dropout_rate": 0.0},
    {"variant_name": "Variant_H", "dense_units": [64], "dropout_rate": 0.2},
]

# Historical tables used F for two incompatible 64-unit heads.  It is never a
# runnable/output alias in the corrected protocol.
RETIRED_VARIANT_IDS = {
    "Variant_F": "retired/reserved: historically ambiguous; use Variant_G or Variant_H",
}

VARIANT_SPECS_BY_NAME = {str(spec["variant_name"]): spec for spec in VARIANT_SPECS}


def head_parameter_count(dense_units: list[int] | tuple[int, ...], class_count: int) -> int:
    if class_count <= 0:
        raise ValueError("class_count must be positive")
    previous = BACKBONE_FEATURE_COUNT
    count = 0
    for units in dense_units:
        count += (previous + 1) * int(units)
        previous = int(units)
    return count + (previous + 1) * class_count
