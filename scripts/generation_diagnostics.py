#!/usr/bin/env python3
"""Compute audited full-pool FID and Inception Score diagnostics.

This command deliberately refuses classifier subsets (for example 2:1 or
5:1).  Each declared dataset x adapter pool must be complete, source-balanced,
and predeclared with ``--expected-group ADAPTER:POOL_ID=N``.  FID comparisons
therefore use the same synthetic N within one invocation; the smaller real
outer-training reference is fixed and its finite-sample sensitivity is stated
explicitly in the output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import scipy
from scipy import linalg
import tensorflow as tf

from lineage_cv import (
    GenerationRun,
    attach_manifest_to_inventory,
    collect_dataset_inventory,
    load_lineage_manifest,
    sha256_file,
    validate_lineage,
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class SyntheticGroup:
    adapter_condition: str
    pool_id: str
    pool_ratio: str
    base_model_sha256: str
    text_encoder_sha256: str
    vae_sha256: str
    paths: tuple[Path, ...]
    source_ids: tuple[str, ...]
    generation_ids: tuple[str, ...]
    generation_seeds: tuple[int, ...]
    caption_seeds: tuple[int, ...]
    generation_slot_ids: tuple[str, ...]
    generation_intent_sha256s: tuple[str, ...]
    guidances: tuple[float, ...]
    steps: tuple[int, ...]
    samplers: tuple[str, ...]
    schedulers: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.adapter_condition}:{self.pool_id}"

    @property
    def filename_key(self) -> str:
        return hashlib.sha256(self.key.encode("utf-8")).hexdigest()[:16]


def parse_expected_group(value: str) -> tuple[str, int]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            "Expected group must use ADAPTER:POOL_ID=COUNT syntax."
        )
    key, raw_count = value.rsplit("=", 1)
    if ":" not in key or not key.strip():
        raise argparse.ArgumentTypeError(
            "Expected group must use ADAPTER:POOL_ID=COUNT syntax."
        )
    try:
        count = int(raw_count)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected pool count must be an integer.") from error
    if count < 2:
        raise argparse.ArgumentTypeError("Expected pool count must be at least two.")
    return key.strip(), count


def coalesce_execution_cohorts(grouped: dict) -> tuple[dict, dict]:
    """Compare full adapter conditions while retaining their execution cohorts.

    A retried controller may create a second pool_id for the remaining slots.
    Such a cohort is not itself a complete 10:1 experimental condition. Never
    rewrite the input manifest or discard the retry cohort to obtain balance.
    Different ratios or model components remain separate and are rejected by
    the full-pool contract if they cannot form exactly two paired conditions.
    """
    conditions: dict[tuple, list[tuple]] = {}
    for key, members in grouped.items():
        adapter, pool_id, ratio, base, text, vae = key
        conditions.setdefault((adapter, ratio, base, text, vae), []).append(
            (pool_id, members)
        )
    merged = {}
    provenance = {}
    for condition, cohorts in sorted(conditions.items()):
        adapter, ratio, base, text, vae = condition
        cohorts.sort(key=lambda item: item[0])
        pool_ids = [pool_id for pool_id, _ in cohorts]
        condition_id = (
            pool_ids[0] if len(pool_ids) == 1 else
            "diagnostic-condition:sha256:" + sha256_bytes(canonical_json(pool_ids).encode())
        )
        merged[(adapter, condition_id, ratio, base, text, vae)] = [
            member for _, members in cohorts for member in members
        ]
        provenance[f"{adapter}:{condition_id}"] = {
            pool_id: len(members) for pool_id, members in cohorts
        }
    return merged, provenance


def load_audited_inputs(
    manifest_path: Path, dataset_root: Path
) -> tuple[tuple[Path, ...], tuple[str, ...], tuple[SyntheticGroup, ...], dict[str, Any]]:
    inventory = collect_dataset_inventory(dataset_root)
    manifest_records, runs, metadata = load_lineage_manifest(manifest_path, dataset_root)
    records = attach_manifest_to_inventory(inventory, manifest_records)
    lineage_audit = validate_lineage(records, runs, check_real_hashes=True)

    real_rows = records[(records["split"] == "train") & (records["role"] == "real")].copy()
    real_rows = real_rows.sort_values(["class_name", "source_id", "path"], kind="stable")
    require(not real_rows.empty, "Manifest contains no real outer-training rows.")
    real_paths = tuple(Path(value) for value in real_rows["path"].astype(str))
    real_source_ids = tuple(real_rows["source_id"].astype(str))
    require(len(real_paths) == len(set(real_paths)), "Duplicate real paths in diagnostic input.")
    require(
        len(real_source_ids) == len(set(real_source_ids)),
        "Duplicate real source IDs in diagnostic input.",
    )

    grouped: dict[
        tuple[str, str, str, str, str, str],
        list[tuple[Path, str, str, int, int, str, str, float, int, str, str]],
    ] = {}
    synthetic_rows = records[
        (records["split"] == "train") & (records["role"] == "synthetic")
    ]
    for row in synthetic_rows.itertuples(index=False):
        run: GenerationRun = runs[str(row.generation_id)]
        key = (
            str(run.adapter_condition),
            run.pool_id,
            run.pool_ratio,
            str(run.base_model_sha256),
            str(run.text_encoder_sha256),
            str(run.vae_sha256),
        )
        grouped.setdefault(key, []).append(
            (
                Path(str(row.path)),
                str(row.source_id),
                str(row.generation_id),
                int(run.generation_seed),
                int(run.caption_seed),
                str(run.generation_slot_id),
                str(run.generation_intent_sha256),
                float(run.guidance),
                int(run.steps),
                str(run.sampler),
                str(run.scheduler),
            )
        )
    require(bool(grouped), "Manifest contains no synthetic outer-training rows.")

    grouped, execution_cohorts = coalesce_execution_cohorts(grouped)

    groups: list[SyntheticGroup] = []
    for key, members in sorted(grouped.items()):
        members.sort(key=lambda item: (str(item[0]), item[1], item[2]))
        paths = tuple(item[0] for item in members)
        source_ids = tuple(item[1] for item in members)
        generation_ids = tuple(item[2] for item in members)
        generation_seeds = tuple(item[3] for item in members)
        caption_seeds = tuple(item[4] for item in members)
        generation_slot_ids = tuple(item[5] for item in members)
        generation_intent_sha256s = tuple(item[6] for item in members)
        guidances = tuple(item[7] for item in members)
        steps = tuple(item[8] for item in members)
        samplers = tuple(item[9] for item in members)
        schedulers = tuple(item[10] for item in members)
        require(len(paths) == len(set(paths)), f"Duplicate synthetic paths in {key[:2]}.")
        require(
            len(generation_ids) == len(set(generation_ids)),
            f"Generation IDs must identify exactly one image in full pool {key[:2]}.",
        )
        counts = Counter(source_ids)
        require(
            set(counts) == set(real_source_ids),
            f"Full pool {key[:2]} does not cover exactly every real training source.",
        )
        require(
            len(set(counts.values())) == 1,
            f"Full pool {key[:2]} is not source-balanced: {sorted(set(counts.values()))}.",
        )
        actual_ratio = next(iter(counts.values()))
        require(
            key[2] == f"{actual_ratio}:1",
            f"Pool {key[:2]} declares pool_ratio={key[2]!r}, but bytes/lineages realize "
            f"{actual_ratio}:1.",
        )
        groups.append(
            SyntheticGroup(
                adapter_condition=key[0],
                pool_id=key[1],
                pool_ratio=key[2],
                base_model_sha256=key[3],
                text_encoder_sha256=key[4],
                vae_sha256=key[5],
                paths=paths,
                source_ids=source_ids,
                generation_ids=generation_ids,
                generation_seeds=generation_seeds,
                caption_seeds=caption_seeds,
                generation_slot_ids=generation_slot_ids,
                generation_intent_sha256s=generation_intent_sha256s,
                guidances=guidances,
                steps=steps,
                samplers=samplers,
                schedulers=schedulers,
            )
        )
    return real_paths, real_source_ids, tuple(groups), {
        "manifest_metadata": metadata,
        "lineage_audit": lineage_audit,
        "execution_cohorts": execution_cohorts,
    }


def validate_full_pool_contract(
    groups: tuple[SyntheticGroup, ...], expected_groups: dict[str, int]
) -> dict[str, Any]:
    observed = {group.key: len(group.paths) for group in groups}
    require(
        observed == expected_groups,
        "Observed diagnostic groups/counts do not exactly equal the predeclared full pools; "
        f"observed={observed}, expected={expected_groups}.",
    )
    require(
        len({len(group.paths) for group in groups}) == 1,
        "FID adapter comparisons require identical synthetic N; split invocations by dataset "
        "and never compare variable-N pools.",
    )
    require(
        {group.pool_ratio for group in groups} == {"10:1"},
        "Generation diagnostics are restricted to complete 10:1 pools; 2:1/5:1 subsets are rejected.",
    )
    require(
        len(groups) == 2
        and {group.adapter_condition for group in groups} == {"lora", "no_lora"},
        "The LoRA generation ablation requires exactly two full pools: one lora and one "
        "no_lora condition. A single condition or additional conditions are not comparable.",
    )
    require(
        len(
            {
                (
                    group.base_model_sha256,
                    group.text_encoder_sha256,
                    group.vae_sha256,
                )
                for group in groups
            }
        )
        == 1,
        "LoRA/no-LoRA diagnostics require identical base-model, text-encoder, and VAE bytes.",
    )

    # Pair every generation slot by its real source and seed.  This is stricter
    # than comparing only source histograms: both conditions must instantiate
    # the same ten stochastic draws for every source, so the adapter is the
    # only intended generative factor that changes.
    paired_slots: list[Counter[tuple[Any, ...]]] = []
    for group in groups:
        require(
            len(group.source_ids)
            == len(group.generation_seeds)
            == len(group.caption_seeds)
            == len(group.generation_slot_ids)
            == len(group.generation_intent_sha256s)
            == len(group.guidances)
            == len(group.steps)
            == len(group.samplers)
            == len(group.schedulers)
            == len(group.paths),
            f"{group.key}: generation-intent inventories have different lengths.",
        )
        slots = Counter(
            zip(
                group.source_ids,
                group.generation_slot_ids,
                group.generation_seeds,
                group.caption_seeds,
                group.generation_intent_sha256s,
                group.guidances,
                group.steps,
                group.samplers,
                group.schedulers,
            )
        )
        require(
            all(count == 1 for count in slots.values()),
            f"{group.key}: duplicate source/slot/intent generation records prevent pairing.",
        )
        paired_slots.append(slots)
    require(
        paired_slots[0] == paired_slots[1],
        "LoRA/no-LoRA pools differ in source/slot, noise/caption seed, prompt intent, "
        "guidance, steps, sampler, or scheduler.",
    )
    pairing_rows = [list(values) for values in sorted(paired_slots[0])]
    return {
        "expected_groups": dict(sorted(expected_groups.items())),
        "observed_groups": dict(sorted(observed.items())),
        "exactly_two_lora_no_lora_pools": True,
        "identical_synthetic_n": True,
        "full_pool_ratio": "10:1",
        "base_text_vae_components_equal": True,
        "source_slot_noise_caption_intent_settings_equal": True,
        "pairing_record_count": len(pairing_rows),
        "pairing_inventory_sha256": sha256_bytes(
            canonical_json(pairing_rows).encode("utf-8")
        ),
    }


def assert_files(paths: Iterable[Path]) -> None:
    for path in paths:
        require(path.is_file(), f"Diagnostic input is missing: {path}")


def make_dataset(paths: tuple[Path, ...], batch_size: int) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices([str(path) for path in paths])

    def load(path: tf.Tensor) -> tf.Tensor:
        contents = tf.io.read_file(path)
        image = tf.io.decode_image(contents, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (299, 299), method="bilinear", antialias=True)
        return tf.keras.applications.inception_v3.preprocess_input(
            tf.cast(image, tf.float32)
        )

    return dataset.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(2)


def build_inception_model(weights_path: Path) -> tf.keras.Model:
    inception = tf.keras.applications.InceptionV3(include_top=True, weights=None)
    inception.load_weights(weights_path)
    return tf.keras.Model(
        inputs=inception.input,
        outputs=[inception.get_layer("avg_pool").output, inception.output],
        name="inception_v3_features_and_probabilities",
    )


def infer(
    model: tf.keras.Model, paths: tuple[Path, ...], batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for batch in make_dataset(paths, batch_size):
        batch_features, batch_probabilities = model(batch, training=False)
        features.append(np.asarray(batch_features, dtype=np.float64))
        probabilities.append(np.asarray(batch_probabilities, dtype=np.float64))
    feature_array = np.concatenate(features, axis=0)
    probability_array = np.concatenate(probabilities, axis=0)
    require(feature_array.shape == (len(paths), 2048), "Unexpected Inception feature shape.")
    require(
        probability_array.shape == (len(paths), 1000),
        "Unexpected Inception probability shape.",
    )
    require(np.isfinite(feature_array).all(), "Non-finite Inception features.")
    require(np.isfinite(probability_array).all(), "Non-finite Inception probabilities.")
    return feature_array, probability_array


def frechet_distance(real_features: np.ndarray, synthetic_features: np.ndarray) -> float:
    require(
        len(real_features) >= 2 and len(synthetic_features) >= 2,
        "FID needs at least two samples per set.",
    )
    real_mean = np.mean(real_features, axis=0)
    synthetic_mean = np.mean(synthetic_features, axis=0)
    real_covariance = np.cov(real_features, rowvar=False)
    synthetic_covariance = np.cov(synthetic_features, rowvar=False)
    covariance_mean = linalg.sqrtm(real_covariance @ synthetic_covariance)
    if np.iscomplexobj(covariance_mean):
        maximum_imaginary = float(np.max(np.abs(np.imag(covariance_mean))))
        require(maximum_imaginary < 1e-3, f"FID covariance square root is complex ({maximum_imaginary}).")
        covariance_mean = np.real(covariance_mean)
    difference = real_mean - synthetic_mean
    score = difference @ difference + np.trace(
        real_covariance + synthetic_covariance - 2.0 * covariance_mean
    )
    require(np.isfinite(score), "FID is non-finite.")
    return float(max(score, 0.0))


def inception_score(
    probabilities: np.ndarray, split_count: int, seed: int
) -> tuple[float, float, list[float]]:
    require(len(probabilities) % split_count == 0, "IS requires equal-sized deterministic splits.")
    permutation = np.random.default_rng(seed).permutation(len(probabilities))
    shuffled = np.clip(probabilities[permutation], 1e-16, 1.0)
    scores: list[float] = []
    for split in np.split(shuffled, split_count):
        marginal = np.mean(split, axis=0, keepdims=True)
        divergence = np.sum(split * (np.log(split) - np.log(marginal)), axis=1)
        scores.append(float(np.exp(np.mean(divergence))))
    return float(np.mean(scores)), float(np.std(scores, ddof=1)), scores


def array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    descriptor = canonical_json(
        {"dtype": str(contiguous.dtype), "shape": list(contiguous.shape)}
    ).encode("ascii")
    return sha256_bytes(descriptor + contiguous.tobytes(order="C"))


def save_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--inception-weights", required=True)
    parser.add_argument(
        "--expected-inception-sha256",
        required=True,
        help="Predeclared SHA-256 of the exact InceptionV3 weights file.",
    )
    parser.add_argument(
        "--expected-group",
        action="append",
        type=parse_expected_group,
        required=True,
        help="Repeat ADAPTER:POOL_ID=COUNT for every full 10:1 pool in the manifest.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--is-splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    require(args.batch_size >= 1, "--batch-size must be positive.")
    require(args.is_splits >= 2, "--is-splits must be at least two.")
    expected_groups = dict(args.expected_group)
    require(
        len(expected_groups) == len(args.expected_group),
        "--expected-group keys must be unique.",
    )
    manifest_path = Path(args.manifest).expanduser().resolve()
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    weights_path = Path(args.inception_weights).expanduser().resolve()
    require(manifest_path.is_file(), f"Manifest not found: {manifest_path}")
    require(dataset_root.is_dir(), f"Dataset root not found: {dataset_root}")
    require(weights_path.is_file(), f"Inception weights not found: {weights_path}")
    expected_weights_sha256 = str(args.expected_inception_sha256).strip().lower()
    require(
        len(expected_weights_sha256) == 64
        and all(character in "0123456789abcdef" for character in expected_weights_sha256),
        "--expected-inception-sha256 must contain exactly 64 hexadecimal characters.",
    )
    require(
        sha256_file(weights_path) == expected_weights_sha256,
        "Inception weights bytes do not match --expected-inception-sha256.",
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    real_paths, real_source_ids, groups, input_audit = load_audited_inputs(
        manifest_path, dataset_root
    )
    pairing_contract = validate_full_pool_contract(groups, expected_groups)
    assert_files(real_paths)
    for group in groups:
        assert_files(group.paths)
        require(
            len(group.paths) % args.is_splits == 0,
            f"{group.key}: {len(group.paths)} samples cannot form {args.is_splits} equal IS splits.",
        )

    tf.keras.utils.set_random_seed(args.seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass
    model = build_inception_model(weights_path)
    real_features, _ = infer(model, real_paths, args.batch_size)

    results: list[dict[str, Any]] = []
    for group in groups:
        synthetic_features, synthetic_probabilities = infer(model, group.paths, args.batch_size)
        fid = frechet_distance(real_features, synthetic_features)
        is_mean, is_sd, is_values = inception_score(
            synthetic_probabilities, args.is_splits, args.seed
        )
        artifact_path = output_dir / f"{group.filename_key}_inception_arrays.npz"
        save_npz_atomic(
            artifact_path,
            real_features=real_features,
            synthetic_features=synthetic_features,
            synthetic_probabilities=synthetic_probabilities,
        )
        results.append(
            {
                "adapter_condition": group.adapter_condition,
                "pool_id": group.pool_id,
                "execution_pool_counts": input_audit["execution_cohorts"][group.key],
                "pool_ratio": group.pool_ratio,
                "full_pool_verified": True,
                "fid": fid,
                "inception_score_mean": is_mean,
                "inception_score_sample_sd": is_sd,
                "inception_score_splits": is_values,
                "real_sample_count": len(real_paths),
                "synthetic_sample_count": len(group.paths),
                "is_split_count": args.is_splits,
                "is_samples_per_split": len(group.paths) // args.is_splits,
                "base_model_sha256": group.base_model_sha256,
                "text_encoder_sha256": group.text_encoder_sha256,
                "vae_sha256": group.vae_sha256,
                "generation_ids_sha256": sha256_bytes(canonical_json(group.generation_ids).encode()),
                "synthetic_paths_sha256": sha256_bytes(
                    canonical_json([str(path) for path in group.paths]).encode()
                ),
                "real_features_sha256": array_sha256(real_features),
                "synthetic_features_sha256": array_sha256(synthetic_features),
                "synthetic_probabilities_sha256": array_sha256(synthetic_probabilities),
                "array_artifact": str(artifact_path),
                "array_artifact_sha256": sha256_file(artifact_path),
            }
        )

    payload = {
        "schema_version": 2,
        "diagnostics_code_sha256": sha256_file(Path(__file__).resolve()),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "dataset_root": str(dataset_root),
        "dataset_content_fingerprint": input_audit["lineage_audit"][
            "dataset_content_fingerprint"
        ],
        "real_source_ids_sha256": sha256_bytes(canonical_json(real_source_ids).encode()),
        "expected_groups": dict(sorted(expected_groups.items())),
        "execution_cohorts": input_audit["execution_cohorts"],
        "pairing_contract": pairing_contract,
        "pairing_contract_sha256": sha256_bytes(
            canonical_json(pairing_contract).encode("utf-8")
        ),
        "protocol": {
            "scope": "full 10:1 generation pools only; classifier subsets are rejected",
            "inception": "TensorFlow/Keras InceptionV3 include_top=True",
            "inception_weights_path": str(weights_path),
            "inception_weights_sha256": sha256_file(weights_path),
            "resize": "299x299 bilinear with antialiasing",
            "preprocessing": "tf.keras.applications.inception_v3.preprocess_input",
            "fid_features": "avg_pool (2048 dimensions)",
            "is_probabilities": "predictions (1000-class softmax)",
            "is_splits": args.is_splits,
            "is_permutation_seed": args.seed,
            "fid_real_reference": "all role=real, split=train records",
            "fid_comparability": (
                "Within this dataset invocation every adapter pool has identical synthetic N. "
                "FID is not compared across 2:1/5:1/10:1 subsets or across datasets. The fixed, "
                "smaller real reference means absolute FID remains a finite-sample diagnostic."
            ),
        },
        "lineage_audit": input_audit["lineage_audit"],
        "software": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "results": results,
    }
    output_path = output_dir / "generation_diagnostics.json"
    temporary = output_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    temporary.replace(output_path)
    print(json.dumps(payload, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
