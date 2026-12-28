from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import re
import signal
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("TF_XLA_FLAGS", "--tf_xla_auto_jit=0 --tf_xla_enable_xla_devices=false")

import matplotlib

if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold

from experiment_protocol import (
    CLASSIFIER_PROTOCOL_REVISION,
    classifier_code_fingerprint,
    dependency_versions,
    is_canonical_utc_timestamp,
    CANONICAL_BATCH_SIZE,
    CANONICAL_EARLY_STOPPING_MIN_DELTA,
    CANONICAL_EARLY_STOPPING_PATIENCE,
    CANONICAL_EPOCHS,
    CANONICAL_FREEZE_BASE,
    CANONICAL_IMAGE_SIZE,
    CANONICAL_IMAGE_LOADING_BACKEND,
    CANONICAL_IMAGE_RESIZE_METHOD,
    CANONICAL_LEARNING_RATE,
    CANONICAL_MOMENTUM,
    CANONICAL_N_SPLITS,
    CANONICAL_OPTIMIZER_NAME,
    CANONICAL_REDUCE_LR_FACTOR,
    CANONICAL_REDUCE_LR_MIN_DELTA,
    CANONICAL_REDUCE_LR_MIN_LR,
    CANONICAL_REDUCE_LR_PATIENCE,
    CANONICAL_STOP_ON_MIN_LR_PATIENCE,
    CANONICAL_SEED,
    CANONICAL_USE_IMAGENET_WEIGHTS,
    CANONICAL_WEIGHT_DECAY,
)
from lineage_cv import (
    attach_manifest_to_inventory,
    build_lineage_plan,
    collect_dataset_inventory,
    load_lineage_manifest,
    persist_lineage_plan,
    resolve_split_directories,
    sha256_file,
)
from select_global_head import (
    load_selection_certificate,
    validate_selection_plan_predeclaration,
    validate_test_selection_gate,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class PipelineConfig:
    dataset_root: str
    output_dir: str
    image_size: int = CANONICAL_IMAGE_SIZE
    batch_size: int = CANONICAL_BATCH_SIZE
    epochs: int = CANONICAL_EPOCHS
    learning_rate: float = CANONICAL_LEARNING_RATE
    n_splits: int = CANONICAL_N_SPLITS
    seed: int = CANONICAL_SEED
    dropout_rate: float = 0.2
    early_stopping_patience: int = CANONICAL_EARLY_STOPPING_PATIENCE
    early_stopping_min_delta: float = CANONICAL_EARLY_STOPPING_MIN_DELTA
    use_imagenet_weights: bool = CANONICAL_USE_IMAGENET_WEIGHTS
    freeze_base: bool = CANONICAL_FREEZE_BASE
    explainability_examples: int = 4
    max_train_samples_per_class: int | None = None
    max_eval_samples_per_class: int | None = None
    verbose: int = 1
    dense_units: tuple[int, ...] = (128,)
    optimizer_name: str = CANONICAL_OPTIMIZER_NAME
    momentum: float = CANONICAL_MOMENTUM
    weight_decay: float = CANONICAL_WEIGHT_DECAY
    reduce_lr_factor: float = CANONICAL_REDUCE_LR_FACTOR
    reduce_lr_patience: int = CANONICAL_REDUCE_LR_PATIENCE
    reduce_lr_min_lr: float = CANONICAL_REDUCE_LR_MIN_LR
    reduce_lr_min_delta: float = CANONICAL_REDUCE_LR_MIN_DELTA
    stop_on_min_lr_patience: int = CANONICAL_STOP_ON_MIN_LR_PATIENCE
    augmentation_mode: str = "none"
    augmentation_rotation_deg: float = 5.0
    augmentation_width_shift: float = 0.1
    augmentation_height_shift: float = 0.1
    augmentation_shear: float = 0.1
    augmentation_zoom: float = 0.1
    augmentation_horizontal_flip: bool = True
    augmentation_fill_mode: str = "nearest"
    variant_name: str = "default_variant"
    variant_aliases: tuple[str, ...] = ()
    resume_training: bool = True
    dataset_num_parallel_calls: int = -1
    dataset_prefetch_buffer: int = -1
    state_save_frequency_epochs: int = 5
    load_images_into_memory: bool = True
    image_loading_backend: str = CANONICAL_IMAGE_LOADING_BACKEND
    image_resize_method: str = CANONICAL_IMAGE_RESIZE_METHOD
    lineage_manifest_path: str | None = None
    allow_legacy_ungrouped_cv: bool = False
    check_real_source_hashes: bool = True
    strict_generator_fold_isolation: bool = False
    evaluate_test: bool = False
    post_selection_sensitivity: bool = False
    global_head_selection_path: str | None = None
    global_head_dataset_id: str | None = None
    selection_plan_path: str | None = None
    selection_campaign_id: str | None = None
    selection_cell_id: str | None = None
    partial_fold_resume_policy: str = "restart_fold"
    protocol_revision: str = CLASSIFIER_PROTOCOL_REVISION


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.config.experimental.enable_op_determinism()


def derive_fold_seed(base_seed: int, fold_index: int) -> int:
    """Return the predeclared seed used independently at every fold boundary."""

    if fold_index < 1:
        raise ValueError("fold_index must be >= 1")
    return base_seed


def configure_tensorflow_runtime() -> None:
    try:
        tf.config.optimizer.set_jit(False)
    except Exception:
        pass

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("[runtime] TensorFlow started with no visible GPU. Training will run on CPU.")
        return

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    logical_gpus = tf.config.list_logical_devices("GPU")
    print(f"[runtime] GPUs fisicas detectadas: {len(gpus)}")
    print(f"[runtime] GPUs logicas detectadas: {len(logical_gpus)}")
    for index, gpu in enumerate(gpus):
        print(f"[runtime] GPU {index}: {gpu.name}")


def runtime_environment_audit() -> dict[str, Any]:
    build_info = {
        str(key): value if isinstance(value, (str, int, float, bool, type(None))) else str(value)
        for key, value in tf.sysconfig.get_build_info().items()
    }
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependency_versions": dependency_versions(),
        "tensorflow_build_info": build_info,
        "physical_gpus": [device.name for device in tf.config.list_physical_devices("GPU")],
        "visible_cuda_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "tf_xla_flags": os.environ.get("TF_XLA_FLAGS"),
        "op_determinism_enabled_by_runner": True,
        "seed_policy": "seed reset to configured seed at every fold boundary",
        "bitwise_reproducibility_claimed": False,
    }


def clean_class_name(name: str) -> str:
    return re.sub(r"^\s*\d+\s*-\s*", "", name).strip()


def collect_split_records(
    split_dir: Path,
    seed: int,
    class_to_index: dict[str, int] | None = None,
    max_samples_per_class: int | None = None,
) -> pd.DataFrame:
    if not split_dir.exists():
        return pd.DataFrame(columns=["path", "label", "class_name", "display_name"])

    rng = np.random.default_rng(seed)
    class_dirs = sorted([item for item in split_dir.iterdir() if item.is_dir()], key=lambda item: item.name)

    if class_to_index is None:
        class_to_index = {directory.name: idx for idx, directory in enumerate(class_dirs)}

    rows: list[dict[str, Any]] = []
    for class_dir in class_dirs:
        if class_dir.name not in class_to_index:
            continue

        files = sorted(
            [file for file in class_dir.rglob("*") if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS],
            key=lambda file: file.name,
        )
        if max_samples_per_class is not None and len(files) > max_samples_per_class:
            sampled = rng.choice(files, size=max_samples_per_class, replace=False)
            files = sorted(sampled, key=lambda file: file.name)

        for file in files:
            rows.append(
                {
                    "path": str(file),
                    "label": class_to_index[class_dir.name],
                    "class_name": class_dir.name,
                    "display_name": clean_class_name(class_dir.name),
                }
            )

    return pd.DataFrame(rows)


def add_classification_columns(
    records: pd.DataFrame,
    class_to_index: dict[str, int],
) -> pd.DataFrame:
    unknown_classes = sorted(set(records["class_name"].astype(str)) - set(class_to_index))
    if unknown_classes:
        raise ValueError(f"Dataset splits contain classes absent from training: {unknown_classes}")
    enriched = records.copy()
    enriched["label"] = enriched["class_name"].map(class_to_index).astype(int)
    enriched["display_name"] = enriched["class_name"].map(clean_class_name)
    return enriched


def resolve_lineage_manifest_path(config: PipelineConfig, dataset_root: Path) -> Path | None:
    if config.lineage_manifest_path:
        return Path(config.lineage_manifest_path).expanduser().resolve()
    conventional_path = dataset_root / "lineage_manifest.json"
    if conventional_path.is_file():
        return conventional_path.resolve()
    return None


def build_run_fingerprint(config: PipelineConfig, lineage_fingerprint: str | None) -> str:
    payload = asdict(config)
    # Moving an otherwise identical output directory does not change the run.
    payload.pop("output_dir", None)
    # Test inference is a post-training gate: after validation-only head
    # selection, the selected head may reuse the exact same fold checkpoints.
    payload.pop("evaluate_test", None)
    payload.pop("post_selection_sensitivity", None)
    payload.pop("global_head_selection_path", None)
    selection_plan_path = payload.pop("selection_plan_path", None)
    if selection_plan_path:
        payload["selection_plan_sha256"] = sha256_file(Path(str(selection_plan_path)).expanduser().resolve())
    payload["lineage_fingerprint"] = lineage_fingerprint
    payload["classifier_code_fingerprint"] = classifier_code_fingerprint()
    payload["dependency_versions"] = dependency_versions()
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_image_data_generator(config: PipelineConfig, training: bool):
    if training and config.augmentation_mode == "traditional":
        return tf.keras.preprocessing.image.ImageDataGenerator(
            preprocessing_function=tf.keras.applications.efficientnet_v2.preprocess_input,
            rotation_range=config.augmentation_rotation_deg,
            width_shift_range=config.augmentation_width_shift,
            height_shift_range=config.augmentation_height_shift,
            shear_range=config.augmentation_shear,
            zoom_range=config.augmentation_zoom,
            horizontal_flip=config.augmentation_horizontal_flip,
            fill_mode=config.augmentation_fill_mode,
        )

    return tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet_v2.preprocess_input,
    )


def build_image_data_generator(
    records: pd.DataFrame,
    config: PipelineConfig,
    training: bool,
    class_names: list[str],
):
    if records.empty:
        raise ValueError("No images found to build the generator.")

    dataframe = records.copy()
    dataframe["class_text"] = dataframe["display_name"]
    generator = make_image_data_generator(config=config, training=training)
    iterator = generator.flow_from_dataframe(
        dataframe=dataframe,
        x_col="path",
        y_col="class_text",
        classes=class_names,
        target_size=(config.image_size, config.image_size),
        color_mode="rgb",
        interpolation="bilinear",
        class_mode="sparse",
        batch_size=config.batch_size,
        shuffle=training,
        seed=config.seed,
    )
    iterator.workers = max(1, config.dataset_num_parallel_calls if config.dataset_num_parallel_calls > 0 else 4)
    iterator.max_queue_size = max(
        1, config.dataset_prefetch_buffer if config.dataset_prefetch_buffer > 0 else 2
    )
    iterator.use_multiprocessing = False
    return iterator


def load_images_to_numpy(records: pd.DataFrame, image_size: int) -> tuple[np.ndarray, np.ndarray]:
    if records.empty:
        raise ValueError("No images found to load into memory.")

    # Keep images as uint8 to avoid blowing up RAM for larger folds.
    images = np.empty((len(records), image_size, image_size, 3), dtype=np.uint8)
    labels = records["label"].astype(np.int32).to_numpy()

    for index, image_path in enumerate(records["path"].astype(str).tolist()):
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
            images[index] = np.asarray(image, dtype=np.uint8)

    return images, labels


def derive_effective_verbose(config: PipelineConfig) -> int:
    # Keras progress bars explode log I/O when stdout is redirected.
    # In non-interactive runs, prefer one line per epoch.
    if config.verbose == 1 and not sys.stdout.isatty():
        return 2
    return config.verbose


def build_numpy_image_data_generator(
    images: np.ndarray,
    labels: np.ndarray,
    config: PipelineConfig,
    training: bool,
):
    generator = make_image_data_generator(config=config, training=training)
    return generator.flow(
        x=images,
        y=labels,
        batch_size=config.batch_size,
        shuffle=training,
        seed=config.seed,
    )


def build_tf_dataset_from_arrays(
    images: np.ndarray,
    labels: np.ndarray,
    config: PipelineConfig,
    training: bool,
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        dataset = dataset.shuffle(buffer_size=len(labels), seed=config.seed, reshuffle_each_iteration=True)

    def preprocess_image(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = tf.cast(image, tf.float32)
        image = tf.keras.applications.efficientnet_v2.preprocess_input(image)
        return image, label

    parallel_calls = tf.data.AUTOTUNE if config.dataset_num_parallel_calls <= 0 else config.dataset_num_parallel_calls
    prefetch_buffer = tf.data.AUTOTUNE if config.dataset_prefetch_buffer <= 0 else config.dataset_prefetch_buffer

    dataset = dataset.map(preprocess_image, num_parallel_calls=parallel_calls)
    dataset = dataset.batch(config.batch_size)
    dataset = dataset.prefetch(prefetch_buffer)
    return dataset


def build_tf_dataset(records: pd.DataFrame, config: PipelineConfig, training: bool) -> tf.data.Dataset:
    if records.empty:
        raise ValueError("No images found to build the dataset.")

    paths = records["path"].astype(str).tolist()
    labels = records["label"].astype(np.int32).to_numpy()

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(buffer_size=len(records), seed=config.seed, reshuffle_each_iteration=True)

    def load_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (config.image_size, config.image_size), antialias=True)
        image = tf.cast(image, tf.float32)
        image = tf.keras.applications.efficientnet_v2.preprocess_input(image)
        return image, label

    parallel_calls = tf.data.AUTOTUNE if config.dataset_num_parallel_calls <= 0 else config.dataset_num_parallel_calls
    prefetch_buffer = tf.data.AUTOTUNE if config.dataset_prefetch_buffer <= 0 else config.dataset_prefetch_buffer

    dataset = dataset.map(load_image, num_parallel_calls=parallel_calls)
    dataset = dataset.batch(config.batch_size)
    dataset = dataset.prefetch(prefetch_buffer)
    return dataset


def apply_backbone_with_correct_mode(base_model: Any, inputs: Any, freeze_base: bool) -> Any:
    """Freeze uses inference mode; trainable models inherit fit/eval context."""

    return base_model(inputs, training=False) if freeze_base else base_model(inputs)


def build_model(config: PipelineConfig, num_classes: int) -> tf.keras.Model:
    weights = "imagenet" if config.use_imagenet_weights else None
    base_model = tf.keras.applications.EfficientNetV2B0(
        include_top=False,
        weights=weights,
        input_shape=(config.image_size, config.image_size, 3),
    )

    base_model.trainable = not config.freeze_base

    inputs = tf.keras.Input(shape=(config.image_size, config.image_size, 3), name="image")
    x = inputs
    # A trainable backbone must inherit Keras' outer train/eval context. Passing
    # training=True here would keep BatchNorm/stochastic layers in training mode
    # even during validation and ensemble inference.
    x = apply_backbone_with_correct_mode(base_model, x, config.freeze_base)
    x = tf.keras.layers.Activation("linear", name="gradcam_target")(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="avg_pool")(x)
    for layer_index, units in enumerate(config.dense_units, start=1):
        x = tf.keras.layers.Dense(units, activation="relu", name=f"dense_{layer_index}")(x)
        x = tf.keras.layers.Dropout(config.dropout_rate, name=f"dropout_{layer_index}")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="efficientnetv2b0_classifier")
    optimizer_name = config.optimizer_name.lower()
    if optimizer_name == "sgd":
        optimizer = tf.keras.optimizers.SGD(
            learning_rate=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    elif optimizer_name == "adam":
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    elif optimizer_name == "adamw":
        optimizer = tf.keras.optimizers.AdamW(
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    else:
        raise ValueError(f"Unsupported optimizer: {config.optimizer_name}")

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
        jit_compile=False,
    )
    return model


def save_json(path: Path, payload: Any) -> None:
    """Atomically replace a JSON artifact so an interrupted write is never accepted."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(payload, temporary_file, indent=2, ensure_ascii=True)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def release_memory(*objects: Any) -> None:
    for obj in objects:
        try:
            del obj
        except Exception:
            pass
    tf.keras.backend.clear_session()
    gc.collect()


class FoldStateCallback(tf.keras.callbacks.Callback):
    def __init__(
        self,
        state_path: Path,
        history_path: Path,
        initial_history: dict[str, list[float]],
        initial_epoch: int,
        save_every_epochs: int,
        run_fingerprint: str,
        fold_seed: int,
    ) -> None:
        super().__init__()
        self.state_path = state_path
        self.history_path = history_path
        self.history = {key: [float(value) for value in values] for key, values in initial_history.items()}
        self.initial_epoch = initial_epoch
        self.save_every_epochs = max(1, save_every_epochs)
        self.run_fingerprint = run_fingerprint
        self.fold_seed = fold_seed

    def on_train_begin(self, logs=None) -> None:
        save_json(
            self.state_path,
            {
                "status": "running",
                "completed_epochs": self.initial_epoch,
                "run_fingerprint": self.run_fingerprint,
                "fold_seed": self.fold_seed,
            },
        )

    def on_epoch_end(self, epoch: int, logs=None) -> None:
        logs = logs or {}
        for key, value in logs.items():
            self.history.setdefault(key, []).append(float(value))
        if (epoch + 1) % self.save_every_epochs == 0:
            save_json(self.history_path, self.history)
            save_json(
                self.state_path,
                {
                    "status": "running",
                    "completed_epochs": epoch + 1,
                    "run_fingerprint": self.run_fingerprint,
                    "fold_seed": self.fold_seed,
                },
            )

    def mark_interrupted(self) -> None:
        completed_epochs = len(self.history.get("loss", []))
        save_json(self.history_path, self.history)
        save_json(
            self.state_path,
            {
                "status": "interrupted",
                "completed_epochs": completed_epochs,
                "run_fingerprint": self.run_fingerprint,
                "fold_seed": self.fold_seed,
            },
        )

    def mark_completed(self, summary: dict[str, Any]) -> None:
        completed_epochs = len(self.history.get("loss", []))
        save_json(self.history_path, self.history)
        save_json(
            self.state_path,
            {
                "status": "completed",
                "completed_epochs": completed_epochs,
                "summary": summary,
                "run_fingerprint": self.run_fingerprint,
                "fold_seed": self.fold_seed,
            },
        )


class GracefulInterruptHandler:
    def __init__(self) -> None:
        self.interrupted = False
        self._previous_handler = None

    def __enter__(self) -> "GracefulInterruptHandler":
        self._previous_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._handle_signal)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        signal.signal(signal.SIGINT, self._previous_handler)

    def _handle_signal(self, signum, frame) -> None:
        self.interrupted = True
        print("\n[warning] Interrupt received. Training will pause safely at the end of the current batch/epoch.")


class StopOnInterruptCallback(tf.keras.callbacks.Callback):
    def __init__(self, interrupt_handler: GracefulInterruptHandler) -> None:
        super().__init__()
        self.interrupt_handler = interrupt_handler

    def on_train_batch_end(self, batch: int, logs=None) -> None:
        if self.interrupt_handler.interrupted:
            self.model.stop_training = True


class StopOnMinLRStagnation(tf.keras.callbacks.Callback):
    """Historical secondary stop used by every canonical rerun launcher."""

    def __init__(self, monitor: str, min_lr: float, min_delta: float, patience: int) -> None:
        super().__init__()
        self.monitor = monitor
        self.min_lr = min_lr
        self.min_delta = min_delta
        self.patience = patience
        self.best = float("inf")
        self.stagnant_epochs = 0

    def on_train_begin(self, logs=None) -> None:
        self.best = float("inf")
        self.stagnant_epochs = 0

    def on_epoch_end(self, epoch: int, logs=None) -> None:
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None:
            return
        current = float(current)
        learning_rate = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        if current < self.best - self.min_delta:
            self.best = current
            self.stagnant_epochs = 0
            return
        if learning_rate <= self.min_lr + 1e-12:
            self.stagnant_epochs += 1
        else:
            self.stagnant_epochs = 0
        if self.stagnant_epochs >= self.patience:
            print(
                f"\n[early-stop] {self.monitor} stagnant for {self.stagnant_epochs} epochs "
                f"at minimum learning rate {learning_rate:.1e}.",
                flush=True,
            )
            self.model.stop_training = True


def maybe_show_figure() -> None:
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()


def plot_training_curves(histories: list[dict[str, list[float]]], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for fold_index, history in enumerate(histories, start=1):
        epochs = range(1, len(history["accuracy"]) + 1)
        axes[0].plot(epochs, history["accuracy"], marker="o", label=f"Fold {fold_index} train")
        axes[0].plot(epochs, history["val_accuracy"], marker="x", linestyle="--", label=f"Fold {fold_index} validation")
        axes[1].plot(epochs, history["loss"], marker="o", label=f"Fold {fold_index} train")
        axes[1].plot(epochs, history["val_loss"], marker="x", linestyle="--", label=f"Fold {fold_index} validation")

    axes[0].set_title("Curvas de acuracia")
    axes[0].set_xlabel("Epoca")
    axes[0].set_ylabel("Acuracia")
    axes[1].set_title("Curvas de loss")
    axes[1].set_xlabel("Epoca")
    axes[1].set_ylabel("Loss")

    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    maybe_show_figure()
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], output_path: Path) -> None:
    matrix = confusion_matrix(y_true, y_pred)
    fig, axis = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axis,
    )
    axis.set_title("Confusion matrix - test set")
    axis.set_xlabel("Predito")
    axis.set_ylabel("Real")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    maybe_show_figure()
    plt.close(fig)


def load_image_array(image_path: Path, image_size: int) -> tuple[np.ndarray, np.ndarray]:
    image = Image.open(image_path).convert("RGB")
    display_image = np.array(image)
    resized = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    model_input = np.array(resized, dtype=np.float32)
    model_input = tf.keras.applications.efficientnet_v2.preprocess_input(model_input)
    return model_input, display_image


def make_gradcam_heatmap(
    model: tf.keras.Model,
    image_array: np.ndarray,
    target_class_index: int,
) -> np.ndarray:
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer("gradcam_target").output, model.output],
    )

    inputs = tf.convert_to_tensor(image_array[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(inputs, training=False)
        class_channel = predictions[:, target_class_index]

    gradients = tape.gradient(class_channel, conv_outputs)
    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_gradients, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    maximum = tf.reduce_max(heatmap)
    if float(maximum) == 0.0:
        return np.zeros_like(heatmap.numpy())
    heatmap = heatmap / maximum
    return heatmap.numpy()


def overlay_heatmap(display_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    heatmap_image = Image.fromarray(np.uint8(255 * heatmap)).resize(
        (display_image.shape[1], display_image.shape[0]),
        resample=Image.Resampling.BILINEAR,
    )
    heatmap_array = np.array(heatmap_image, dtype=np.float32) / 255.0
    cmap = plt.get_cmap("jet")
    colored = cmap(heatmap_array)[..., :3]
    overlay = np.clip((display_image / 255.0) * (1 - alpha) + colored * alpha, 0, 1)
    return overlay


def choose_interesting_cases(
    records: pd.DataFrame,
    probabilities: np.ndarray,
    predicted_labels: np.ndarray,
    num_examples: int,
) -> pd.DataFrame:
    results = records.copy()
    results["predicted_label"] = predicted_labels
    results["confidence"] = probabilities.max(axis=1)
    results["correct"] = results["label"] == results["predicted_label"]

    results["source_id"] = results["source_id"].astype(str)
    chosen_indexes: list[int] = []
    selection_reasons: dict[int, str] = {}
    num_examples = max(0, min(int(num_examples), 4))
    if num_examples == 0:
        results["selection_reason"] = pd.Series(dtype=str)
        return results.iloc[0:0].copy()

    confident_errors = results[~results["correct"]].sort_values(
        ["confidence", "source_id"], ascending=[False, True], kind="stable"
    ).head(2)
    confident_correct = results[results["correct"]].sort_values(
        ["confidence", "source_id"], ascending=[False, True], kind="stable"
    ).head(2)
    uncertain_cases = results.sort_values(
        ["confidence", "source_id"], ascending=[True, True], kind="stable"
    ).head(num_examples)

    for reason, frame in (
        ("highest_confidence_error", confident_errors),
        ("highest_confidence_correct", confident_correct),
        ("lowest_confidence", uncertain_cases),
    ):
        for index in frame.index.tolist():
            if index not in chosen_indexes:
                chosen_indexes.append(index)
                selection_reasons[index] = reason
            if len(chosen_indexes) >= num_examples:
                break
        if len(chosen_indexes) >= num_examples:
            break

    selected = results.loc[chosen_indexes].copy()
    selected["selection_reason"] = [selection_reasons[index] for index in selected.index]
    return selected


def filter_gradcam_rights_allowlist(
    records: pd.DataFrame,
    rights_declaration: dict[str, Any],
    dataset_id: str,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    rights_path = Path(str(rights_declaration.get("path", ""))).expanduser().resolve()
    if (
        not rights_path.is_file()
        or sha256_file(rights_path) != rights_declaration.get("sha256")
    ):
        raise ValueError("Frozen Grad-CAM rights manifest is missing or hash-mismatched.")
    payload = json.loads(rights_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("dataset_id") != dataset_id:
        raise ValueError("Frozen Grad-CAM rights manifest has the wrong identity.")
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise ValueError("Frozen Grad-CAM rights entries are malformed.")
    records_by_source = records.assign(source_id=records["source_id"].astype(str)).set_index(
        "source_id", drop=False
    )
    if records_by_source.index.duplicated().any():
        raise ValueError("Test source IDs are not unique for Grad-CAM rights matching.")
    rights_by_source: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {
            "source_id",
            "image_sha256",
            "rights_basis",
            "rights_evidence_path",
            "rights_evidence_sha256",
            "human_verified_by",
            "human_verified_at_utc",
            "authorized_for_publication",
        }:
            raise ValueError("Grad-CAM rights manifest contains a malformed entry.")
        source_id = str(entry.get("source_id", "")).strip()
        if source_id in rights_by_source or source_id not in records_by_source.index:
            raise ValueError("Grad-CAM rights manifest contains duplicate/non-test source IDs.")
        row = records_by_source.loc[source_id]
        image_path = Path(str(row["path"])).expanduser().resolve()
        evidence_path = Path(str(entry.get("rights_evidence_path", ""))).expanduser()
        if not evidence_path.is_absolute():
            evidence_path = (rights_path.parent / evidence_path).resolve()
        else:
            evidence_path = evidence_path.resolve()
        if (
            entry.get("authorized_for_publication") is not True
            or not str(entry.get("rights_basis", "")).strip()
            or not str(entry.get("human_verified_by", "")).strip()
            or not is_canonical_utc_timestamp(entry.get("human_verified_at_utc"))
            or not image_path.is_file()
            or sha256_file(image_path) != str(entry.get("image_sha256", "")).lower()
            or not evidence_path.is_file()
            or sha256_file(evidence_path)
            != str(entry.get("rights_evidence_sha256", "")).lower()
        ):
            raise ValueError(
                f"Grad-CAM rights/source/image hash validation failed for {source_id}."
            )
        rights_by_source[source_id] = {**entry, "rights_evidence_path": str(evidence_path)}
    eligible_mask = records["source_id"].astype(str).isin(rights_by_source).to_numpy()
    eligible = records.loc[eligible_mask].copy().reset_index(drop=True)
    if not eligible.empty:
        eligible["rights_basis"] = [
            rights_by_source[source_id]["rights_basis"]
            for source_id in eligible["source_id"].astype(str)
        ]
        eligible["rights_image_sha256"] = [
            rights_by_source[source_id]["image_sha256"]
            for source_id in eligible["source_id"].astype(str)
        ]
        eligible["rights_evidence_path"] = [
            rights_by_source[source_id]["rights_evidence_path"]
            for source_id in eligible["source_id"].astype(str)
        ]
        eligible["rights_evidence_sha256"] = [
            rights_by_source[source_id]["rights_evidence_sha256"]
            for source_id in eligible["source_id"].astype(str)
        ]
        eligible["human_verified_by"] = [
            rights_by_source[source_id]["human_verified_by"]
            for source_id in eligible["source_id"].astype(str)
        ]
        eligible["human_verified_at_utc"] = [
            rights_by_source[source_id]["human_verified_at_utc"]
            for source_id in eligible["source_id"].astype(str)
        ]
    eligible_source_ids = sorted(eligible["source_id"].astype(str).tolist())
    excluded_source_ids = sorted(
        records.loc[~eligible_mask, "source_id"].astype(str).tolist()
    )
    return eligible, eligible_mask, {
        "rights_manifest_path": str(rights_path),
        "rights_manifest_sha256": sha256_file(rights_path),
        "test_count": len(records),
        "eligible_count": int(eligible_mask.sum()),
        "excluded_count": int((~eligible_mask).sum()),
        "eligible_source_ids": eligible_source_ids,
        "excluded_source_ids": excluded_source_ids,
        "filter_applied_before_case_selection": True,
        "zero_eligible_policy": "omit_gradcam_outputs",
    }


def plot_explainability_cases(
    records: pd.DataFrame,
    predicted_labels: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    model_path: Path,
    config: PipelineConfig,
    output_path: Path,
    rights_audit: dict[str, Any],
) -> dict[str, Any] | None:
    selected = choose_interesting_cases(records, probabilities, predicted_labels, config.explainability_examples)
    if selected.empty:
        print("[warning] No cases available for explainability.")
        return None

    # Explainability is tiny compared to training; keep it on CPU to avoid
    # post-training CUDA/cuDNN instability during long experiment runs.
    with tf.device("/CPU:0"):
        model = tf.keras.models.load_model(model_path)

        columns = 2
        rows = len(selected)
        fig, axes = plt.subplots(rows, columns, figsize=(12, 4 * rows))
        if rows == 1:
            axes = np.array([axes])

        for row_index, (_, row) in enumerate(selected.iterrows()):
            image_array, display_image = load_image_array(Path(row["path"]), config.image_size)
            target_class_index = int(row["predicted_label"])
            heatmap = make_gradcam_heatmap(model, image_array, target_class_index)
            overlay = overlay_heatmap(display_image, heatmap)

            true_label = class_names[int(row["label"])]
            predicted_label = class_names[int(row["predicted_label"])]
            confidence = float(row["confidence"])

            axes[row_index, 0].imshow(display_image)
            axes[row_index, 0].set_title(f"Original\nReal: {true_label}\nPredito: {predicted_label} ({confidence:.2%})")
            axes[row_index, 0].axis("off")

            axes[row_index, 1].imshow(overlay)
            axes[row_index, 1].set_title("Grad-CAM")
            axes[row_index, 1].axis("off")

        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        maybe_show_figure()
        plt.close(fig)
    release_memory(model)
    case_rows: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        image_path = Path(str(row["path"])).expanduser().resolve()
        case_rows.append(
            {
                "source_id": str(row["source_id"]),
                "path": str(image_path),
                "image_sha256": sha256_file(image_path),
                "true_class_index": int(row["label"]),
                "true_class_name": class_names[int(row["label"])],
                "target_class_index": int(row["predicted_label"]),
                "target_class_name": class_names[int(row["predicted_label"])],
                "ensemble_confidence": float(row["confidence"]),
                "correct": bool(row["correct"]),
                "selection_reason": str(row["selection_reason"]),
                "rights_basis": str(row["rights_basis"]),
                "rights_image_sha256": str(row["rights_image_sha256"]),
                "rights_evidence_path": str(row["rights_evidence_path"]),
                "rights_evidence_sha256": str(row["rights_evidence_sha256"]),
                "human_verified_by": str(row["human_verified_by"]),
                "human_verified_at_utc": str(row["human_verified_at_utc"]),
            }
        )
    csv_path = output_path.with_suffix(".cases.csv")
    pd.DataFrame(case_rows).to_csv(csv_path, index=False)
    audit = {
        "case_selection_predictions": "five_fold_probability_mean_ensemble",
        "case_selection_order": (
            "up to two highest-confidence errors, then up to two highest-confidence correct cases; "
            "lowest-confidence cases only fill remaining slots; ties by source_id; unique cases; maximum four"
        ),
        "case_selection_quota": {
            "highest_confidence_errors_maximum": 2,
            "highest_confidence_correct_maximum": 2,
            "lowest_confidence_policy": "fill_remaining_slots_only",
            "total_maximum": 4,
        },
        "attribution_model_scope": "single_fold_checkpoint",
        "attribution_target": "five_fold_ensemble_predicted_class",
        "overlay_alpha": 0.35,
        "resize_resampling": "PIL.Image.Resampling.BILINEAR",
        "interpretation_scope": "illustrative selected examples; no global absence-of-spurious-correlation claim",
        "rights_audit": rights_audit,
        "cases": case_rows,
        "cases_csv_path": str(csv_path),
        "cases_csv_sha256": sha256_file(csv_path),
        "figure_path": str(output_path),
        "figure_sha256": sha256_file(output_path),
    }
    sidecar_path = output_path.with_suffix(".audit.json")
    save_json(sidecar_path, audit)
    audit["sidecar_path"] = str(sidecar_path)
    audit["sidecar_sha256"] = sha256_file(sidecar_path)
    return audit


def load_frozen_validation_evaluation(
    selection_audit: dict[str, Any],
    class_names: list[str],
) -> dict[str, Any]:
    """Reuse, without rewriting, the validation evidence frozen at head selection."""

    source_path = Path(
        str(selection_audit.get("validation_only_artifact_path", ""))
    ).expanduser().resolve()
    expected_source_hash = str(
        selection_audit.get("validation_only_artifact_sha256", "")
    )
    if not source_path.is_file() or sha256_file(source_path) != expected_source_hash:
        raise ValueError("Frozen validation-only artifact changed during test evaluation.")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if source.get("config", {}).get("evaluate_test") is not False:
        raise ValueError("Frozen validation evidence was not produced in deferred-test mode.")
    if source.get("class_names") != class_names:
        raise ValueError("Frozen validation class order differs from the current test-stage class order.")

    prediction_audit = source.get("saved_files", {}).get("validation_predictions")
    metrics = source.get("validation_metrics")
    if not isinstance(prediction_audit, dict) or not isinstance(metrics, dict):
        raise ValueError("Frozen validation artifact lacks metrics/prediction evidence.")
    if metrics.get("available", True) is False:
        raise ValueError("Frozen validation metrics are unavailable.")
    expected_hashes = {
        "csv": selection_audit.get("validation_predictions_csv_sha256"),
        "npz": selection_audit.get("validation_predictions_npz_sha256"),
    }
    for kind, expected_hash in expected_hashes.items():
        evidence_path = Path(str(prediction_audit.get(f"{kind}_path", ""))).expanduser().resolve()
        declared_hash = prediction_audit.get(f"{kind}_sha256")
        if (
            not evidence_path.is_file()
            or not isinstance(expected_hash, str)
            or declared_hash != expected_hash
            or sha256_file(evidence_path) != expected_hash
        ):
            raise ValueError(f"Frozen validation {kind.upper()} evidence changed during test evaluation.")
    if prediction_audit.get("class_index_to_name") != {
        str(index): name for index, name in enumerate(class_names)
    }:
        raise ValueError("Frozen validation prediction class mapping changed.")
    return {
        "metrics": json.loads(json.dumps(metrics, ensure_ascii=True)),
        "prediction_audit": json.loads(json.dumps(prediction_audit, ensure_ascii=True)),
        "reused_frozen_selection_evidence": True,
        "frozen_source_artifact_path": str(source_path),
        "frozen_source_artifact_sha256": expected_source_hash,
    }


def evaluate_ensemble(
    model_paths: list[Path],
    records: pd.DataFrame,
    config: PipelineConfig,
    split_name: str,
    class_names: list[str],
    output_dir: Path,
    preloaded_images: np.ndarray | None = None,
    preloaded_labels: np.ndarray | None = None,
) -> dict[str, Any]:
    if records.empty:
        return {"split": split_name, "available": False}

    print(
        f"[postprocess] Starting ensemble evaluation of split '{split_name}' with "
        f"{len(model_paths)} folds e {len(records)} amostras.",
        flush=True,
    )

    if preloaded_images is not None and preloaded_labels is not None:
        eval_images = preloaded_images
        eval_labels = preloaded_labels
        eval_inputs = tf.keras.applications.efficientnet_v2.preprocess_input(eval_images.astype(np.float32, copy=False))
        dataset = None
    elif config.load_images_into_memory:
        eval_images, eval_labels = load_images_to_numpy(records, config.image_size)
        eval_inputs = tf.keras.applications.efficientnet_v2.preprocess_input(eval_images.astype(np.float32, copy=False))
        dataset = None
    else:
        eval_images = None
        eval_labels = None
        eval_inputs = None
        dataset = build_tf_dataset(records, config=config, training=False)
    probabilities_per_fold: list[np.ndarray] = []

    for model_index, model_path in enumerate(model_paths, start=1):
        print(
            f"[postprocess] Split '{split_name}': inference of fold {model_index}/{len(model_paths)} "
            f"usando {Path(model_path).name}.",
            flush=True,
        )
        # Run inference on CPU in eager numpy batches to avoid XLA CPU JIT
        # compilation which can hang silently for hours inside model.predict().
        with tf.device("/CPU:0"):
            model = tf.keras.models.load_model(model_path)
            if eval_inputs is not None:
                batches = [
                    model(eval_inputs[i : i + config.batch_size], training=False).numpy()
                    for i in range(0, len(eval_inputs), config.batch_size)
                ]
                probabilities = np.concatenate(batches, axis=0)
            else:
                batches = [model(batch[0], training=False).numpy() for batch in dataset]
                probabilities = np.concatenate(batches, axis=0)
        probabilities_per_fold.append(probabilities)
        release_memory(model)

    mean_probabilities = np.mean(probabilities_per_fold, axis=0)
    y_true = records["label"].astype(int).to_numpy()
    y_pred = mean_probabilities.argmax(axis=1)

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )
    metrics = {
        "split": split_name,
        "available": True,
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "classification_report": report,
    }
    prediction_audit = save_prediction_audit(
        records=records,
        y_true=y_true,
        y_pred=y_pred,
        mean_probabilities=mean_probabilities,
        probabilities_per_fold=probabilities_per_fold,
        class_names=class_names,
        split_name=split_name,
        output_dir=output_dir,
    )
    metrics["prediction_audit"] = prediction_audit

    if split_name == "test":
        plot_confusion(
            y_true=y_true,
            y_pred=y_pred,
            class_names=class_names,
            output_path=output_dir / "confusion_matrix_test.png",
        )
        print("[postprocess] Test confusion matrix generated.", flush=True)

    result = {
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "probabilities": mean_probabilities,
        "prediction_audit": prediction_audit,
    }
    print(
        f"[postprocess] Ensemble evaluation of split '{split_name}' completed. "
        f"accuracy={metrics['accuracy']:.4f}",
        flush=True,
    )
    release_memory(dataset, eval_images, eval_labels, eval_inputs)
    return result


def save_prediction_audit(
    records: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mean_probabilities: np.ndarray,
    probabilities_per_fold: list[np.ndarray],
    class_names: list[str],
    split_name: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Persist one auditable prediction row per external image.

    Both ensemble and per-fold probabilities are retained so paired tests such
    as McNemar can later be computed on exactly aligned observations.
    """

    sample_count = len(records)
    class_count = len(class_names)
    if len(y_true) != sample_count or len(y_pred) != sample_count:
        raise ValueError("Prediction audit arrays do not match the record count.")
    if mean_probabilities.shape != (sample_count, class_count):
        raise ValueError("Ensemble probability matrix has an unexpected shape.")
    for fold_index, fold_probabilities in enumerate(probabilities_per_fold, start=1):
        if fold_probabilities.shape != (sample_count, class_count):
            raise ValueError(f"Fold {fold_index} probability matrix has an unexpected shape.")

    source_ids = (
        records["source_id"].astype(str).to_numpy()
        if "source_id" in records.columns
        else np.full(sample_count, "", dtype=str)
    )
    paths = records["path"].astype(str).to_numpy()
    audit_frame = pd.DataFrame(
        {
            "path": paths,
            "source_id": source_ids,
            "true_label_index": y_true.astype(int),
            "true_label": [class_names[int(label)] for label in y_true],
            "predicted_label_index": y_pred.astype(int),
            "predicted_label": [class_names[int(label)] for label in y_pred],
            "correct": y_true.astype(int) == y_pred.astype(int),
            "ensemble_confidence": mean_probabilities.max(axis=1),
        }
    )
    for class_index in range(class_count):
        audit_frame[f"ensemble_probability_class_{class_index:03d}"] = mean_probabilities[:, class_index]
    for fold_index, fold_probabilities in enumerate(probabilities_per_fold, start=1):
        for class_index in range(class_count):
            audit_frame[
                f"fold_{fold_index:02d}_probability_class_{class_index:03d}"
            ] = fold_probabilities[:, class_index]

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"predictions_{split_name}.csv"
    npz_path = output_dir / f"predictions_{split_name}.npz"
    audit_frame.to_csv(csv_path, index=False)
    np.savez_compressed(
        npz_path,
        paths=np.asarray(paths, dtype=str),
        source_ids=np.asarray(source_ids, dtype=str),
        class_names=np.asarray(class_names, dtype=str),
        y_true=np.asarray(y_true, dtype=np.int64),
        y_pred=np.asarray(y_pred, dtype=np.int64),
        mean_probabilities=np.asarray(mean_probabilities, dtype=np.float64),
        fold_probabilities=np.stack(probabilities_per_fold, axis=0).astype(np.float64),
    )
    return {
        "sample_count": sample_count,
        "class_index_to_name": {str(index): name for index, name in enumerate(class_names)},
        "csv_path": str(csv_path),
        "csv_sha256": sha256_file(csv_path),
        "npz_path": str(npz_path),
        "npz_sha256": sha256_file(npz_path),
        "includes_per_fold_probabilities": True,
    }


def print_dataset_summary(train_records: pd.DataFrame, validation_records: pd.DataFrame, test_records: pd.DataFrame) -> None:
    print("Dataset summary:")
    print(f"- total train: {len(train_records)}")
    print(f"- total external validation: {len(validation_records)}")
    print(f"- total test: {len(test_records)}")
    print("- images per class in training:")
    print(train_records["display_name"].value_counts().sort_index().to_string())


def derive_condition_audit(
    records: pd.DataFrame,
    generation_runs: dict[str, Any],
    augmentation_mode: str,
) -> dict[str, Any]:
    train = records[records["split"] == "train"]
    real_source_ids = sorted(train.loc[train["role"] == "real", "source_id"].astype(str).unique())

    def descendant_counts(role: str) -> tuple[int | None, dict[str, int]]:
        counts = (
            train.loc[train["role"] == role, "source_id"].astype(str).value_counts().to_dict()
        )
        complete = {source_id: int(counts.get(source_id, 0)) for source_id in real_source_ids}
        unique_counts = set(complete.values())
        return (next(iter(unique_counts)) if len(unique_counts) == 1 else None), complete

    synthetic_per_source, synthetic_counts = descendant_counts("synthetic")
    traditional_per_source, traditional_counts = descendant_counts("traditional")
    total_counts = {
        source_id: synthetic_counts[source_id] + traditional_counts[source_id]
        for source_id in real_source_ids
    }
    unique_total_counts = set(total_counts.values())
    if len(unique_total_counts) != 1:
        raise ValueError(f"Condition has a non-uniform total augmentation ratio: {total_counts}")
    total_added_per_source = next(iter(unique_total_counts), 0)
    has_synthetic = any(value > 0 for value in synthetic_counts.values())
    has_materialized_traditional = any(value > 0 for value in traditional_counts.values())
    has_traditional = has_materialized_traditional or augmentation_mode == "traditional"
    if has_synthetic and has_traditional:
        strategy = "combined"
    elif has_synthetic:
        strategy = "generative"
    elif has_traditional:
        strategy = "traditional"
    else:
        strategy = "real_only"

    referenced_generation_ids = set(
        train.loc[train["role"] == "synthetic", "generation_id"].dropna().astype(str)
    )
    adapter_conditions = {
        str(generation_runs[generation_id].adapter_condition)
        for generation_id in referenced_generation_ids
    }
    adapter_condition = "none" if not adapter_conditions else next(iter(adapter_conditions))
    if len(adapter_conditions) > 1:
        raise ValueError(f"Condition mixes adapter conditions: {sorted(adapter_conditions)}")
    generation_ratios = sorted(
        {
            str(generation_runs[generation_id].pool_ratio)
            for generation_id in referenced_generation_ids
        }
    )
    if len(generation_ratios) > 1:
        raise ValueError(f"Condition mixes synthetic generation-pool ratios: {generation_ratios}")
    generation_pool_ratio = generation_ratios[0] if generation_ratios else "none"
    synthetic_total = sum(synthetic_counts.values())
    traditional_total = sum(traditional_counts.values())
    if has_materialized_traditional and augmentation_mode == "traditional":
        control_condition = "materialized_plus_dynamic_traditional"
    elif has_synthetic and has_materialized_traditional:
        control_condition = (
            "materialized_50_50"
            if synthetic_total == traditional_total
            else "materialized_mixed_non_50_50"
        )
    elif has_materialized_traditional:
        control_condition = "materialized_traditional"
    elif augmentation_mode == "traditional":
        control_condition = "dynamic_traditional"
    else:
        control_condition = "none"
    return {
        "strategy": strategy,
        "ratio": f"{total_added_per_source}:1",
        "adapter_condition": adapter_condition,
        "control_condition": control_condition,
        "generation_pool_ratio": generation_pool_ratio,
        "synthetic_per_source": synthetic_per_source,
        "traditional_per_source": traditional_per_source,
        "total_added_per_source": total_added_per_source,
        "synthetic_counts_by_source": synthetic_counts,
        "traditional_counts_by_source": traditional_counts,
        "synthetic_total": synthetic_total,
        "traditional_total": traditional_total,
        "materialized_synthetic_fraction": (
            synthetic_total / (synthetic_total + traditional_total)
            if synthetic_total + traditional_total
            else 0.0
        ),
        "generation_pool_ratios": generation_ratios,
    }


def manifest_cell_matches_selection(
    declared_cell_id: object,
    selection_dataset_id: str | None,
    selection_cell_id: str | None,
) -> bool:
    """Match a manifest-local cell id to its namespaced selection-plan id."""
    if selection_cell_id is None:
        return True
    if declared_cell_id == selection_cell_id:
        return True
    return bool(selection_dataset_id) and (
        f"{selection_dataset_id}__{declared_cell_id}" == selection_cell_id
    )


def validate_manifest_dataset_condition(
    records: pd.DataFrame,
    generation_runs: dict[str, Any],
    manifest_metadata: dict[str, Any],
    selection_dataset_id: str | None,
    selection_cell_id: str | None,
) -> dict[str, Any] | None:
    declared = manifest_metadata.get("dataset_condition")
    if declared is None:
        return None
    materialized = derive_condition_audit(records, generation_runs, "none")
    train = records[records["split"] == "train"]
    real_count = int((train["role"] == "real").sum())
    synthetic_count = int((train["role"] == "synthetic").sum())
    traditional_count = int((train["role"] == "traditional").sum())

    def aggregate_ratio(count: int) -> str:
        if real_count <= 0:
            raise ValueError("dataset_condition cannot be checked without real training roots.")
        if count % real_count == 0:
            return f"{count // real_count}:1"
        return f"{count / real_count:.12f}".rstrip("0").rstrip(".") + ":1"

    expected = {
        "strategy": materialized["strategy"],
        "added_to_real_ratio": aggregate_ratio(synthetic_count + traditional_count),
        "synthetic_to_real_ratio": aggregate_ratio(synthetic_count),
        "traditional_to_real_ratio": aggregate_ratio(traditional_count),
        "adapter_condition": materialized["adapter_condition"],
        "control_condition": materialized["control_condition"],
    }
    if any(declared.get(key) != value for key, value in expected.items()):
        raise ValueError(
            f"Manifest dataset_condition disagrees with materialized records: "
            f"declared={declared}, expected={expected}."
        )
    if not manifest_cell_matches_selection(
        declared.get("cell_id"), selection_dataset_id, selection_cell_id
    ):
        raise ValueError(
            "Manifest dataset_condition.cell_id disagrees with the predeclared selection cell."
        )
    return {**declared, "validated_against_materialized_records": True}


def summarize_variant(config: PipelineConfig) -> None:
    aliases = ", ".join(config.variant_aliases) if config.variant_aliases else "no aliases"
    dense_text = " -> ".join(str(unit) for unit in config.dense_units)
    print("\nExperiment configuration:")
    print(f"- variant: {config.variant_name}")
    print(f"- aliases: {aliases}")
    print(f"- dense layers: {dense_text}")
    print(f"- dropout: {config.dropout_rate}")
    print(f"- data augmentation: {config.augmentation_mode}")
    print(f"- batch size: {config.batch_size}")
    print(f"- max epochs: {config.epochs}")
    print(f"- learning rate: {config.learning_rate}")
    print(f"- momentum: {config.momentum}")
    print(f"- weight decay: {config.weight_decay}")
    print(f"- automatic resume: {config.resume_training}")
    print(f"- lineage manifest: {config.lineage_manifest_path or 'dataset_root/lineage_manifest.json'}")
    print(f"- legacy ungrouped CV explicitly allowed: {config.allow_legacy_ungrouped_cv}")


def build_fold_summary(history_dict: dict[str, list[float]], fold_index: int, fold_train: pd.DataFrame, fold_val: pd.DataFrame, checkpoint_path: Path) -> dict[str, Any]:
    best_epoch_index = int(np.argmax(history_dict["val_accuracy"]))
    summary = {
        "fold": fold_index,
        "train_samples": int(len(fold_train)),
        "validation_samples": int(len(fold_val)),
        "best_val_accuracy": float(history_dict["val_accuracy"][best_epoch_index]),
        "best_val_loss": float(history_dict["val_loss"][best_epoch_index]),
        "best_epoch": best_epoch_index + 1,
        "model_path": str(checkpoint_path),
    }
    if "source_id" in fold_train.columns and "source_id" in fold_val.columns:
        summary.update(
            {
                "train_source_groups": int(fold_train["source_id"].nunique()),
                "validation_source_groups": int(fold_val["source_id"].nunique()),
                "validation_role_counts": {
                    str(role): int(count) for role, count in fold_val["role"].value_counts().items()
                },
            }
        )
    return summary


def build_interrupted_artifacts(
    config: PipelineConfig,
    dataset_root: Path,
    output_dir: Path,
    class_names: list[str],
    fold_summaries: list[dict[str, Any]],
    histories: list[dict[str, list[float]]],
    interrupted_fold: int,
    run_fingerprint: str,
    lineage_safe_cv: bool,
    lineage_fingerprint: str | None,
    lineage_manifest_sha256: str | None,
    dataset_content_fingerprint: str | None,
    cv_interpretation: str,
    end_to_end_independent_cv: bool,
) -> dict[str, Any]:
    if histories:
        plot_training_curves(histories, output_dir / "training_curves.png")

    artifacts = {
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "config": asdict(config),
        "variant_name": config.variant_name,
        "variant_aliases": list(config.variant_aliases),
        "class_names": class_names,
        "fold_summaries": fold_summaries,
        "run_fingerprint": run_fingerprint,
        "classifier_code_fingerprint": classifier_code_fingerprint(),
        "runtime_environment": runtime_environment_audit(),
        "image_input_pipeline": {
            "load_images_into_memory": config.load_images_into_memory,
            "backend": config.image_loading_backend,
            "resize_method": config.image_resize_method,
        },
        "callback_protocol": {
            "early_stopping": {
                "monitor": "val_loss",
                "patience": config.early_stopping_patience,
                "min_delta": config.early_stopping_min_delta,
                "restore_best_weights": True,
            },
            "reduce_lr_on_plateau": {
                "monitor": "val_loss",
                "factor": config.reduce_lr_factor,
                "patience": config.reduce_lr_patience,
                "min_lr": config.reduce_lr_min_lr,
                "min_delta": config.reduce_lr_min_delta,
            },
            "stop_on_min_lr_stagnation": {
                "monitor": "val_loss",
                "min_lr": config.reduce_lr_min_lr,
                "min_delta": config.reduce_lr_min_delta,
                "patience": config.stop_on_min_lr_patience,
                "lr_threshold_epsilon": 1e-12,
            },
        },
        "backbone_call_mode": "propagated_train_eval_context",
        "lineage_safe_cv": end_to_end_independent_cv,
        "classifier_lineage_safe_cv": lineage_safe_cv,
        "cv_interpretation": cv_interpretation,
        "end_to_end_independent_cv": end_to_end_independent_cv,
        "lineage_audit_fingerprint": lineage_fingerprint,
        "lineage_manifest_sha256": lineage_manifest_sha256,
        "dataset_content_fingerprint": dataset_content_fingerprint,
        "validation_metrics": {"available": False},
        "test_metrics": {"available": False},
        "best_model_path": None,
        "saved_files": {
            "curves": str(output_dir / "training_curves.png"),
            "confusion_matrix": str(output_dir / "confusion_matrix_test.png"),
            "explainability": str(output_dir / "gradcam_explainability_cases.png"),
            "fold_results": str(output_dir / "fold_results.json"),
            "lineage_audit": str(output_dir / "lineage_audit.json") if lineage_safe_cv else None,
            "fold_assignments": str(output_dir / "fold_assignments.csv") if lineage_safe_cv else None,
        },
        "interrupted": True,
        "interrupted_fold": interrupted_fold,
        "partial_fold_resume_policy": "restart_fold",
        "resume_hint": (
            "Run again with the same output_dir. Completed folds are reused; the interrupted fold "
            "restarts at epoch 0 so callback state remains scientifically equivalent to a clean run."
        ),
    }
    save_json(output_dir / "fold_results.json", fold_summaries)
    save_json(output_dir / "artifacts_summary.json", artifacts)
    return artifacts


def run_pipeline(config: PipelineConfig) -> dict[str, Any]:
    if config.post_selection_sensitivity and not config.evaluate_test:
        raise ValueError("post_selection_sensitivity is valid only with evaluate_test=True.")
    if config.partial_fold_resume_policy != "restart_fold":
        raise ValueError(
            "Only partial_fold_resume_policy='restart_fold' is scientifically supported because Keras "
            "EarlyStopping/ReduceLROnPlateau state is not serialized with a model checkpoint."
        )
    if (
        config.load_images_into_memory is not True
        or config.image_loading_backend != CANONICAL_IMAGE_LOADING_BACKEND
        or config.image_resize_method != CANONICAL_IMAGE_RESIZE_METHOD
    ):
        raise ValueError(
            "Protocol v4 fixes image loading to Pillow uint8 preloading with "
            "PIL.Image.Resampling.BILINEAR; alternate streaming/resize backends are rejected."
        )
    if config.evaluate_test:
        if not config.global_head_selection_path or not config.global_head_dataset_id:
            raise ValueError(
                "Test evaluation requires --global-head-selection and --global-head-dataset-id. "
                "Only the globally external-validation-selected head may inspect test data."
            )
        selection_certificate = load_selection_certificate(Path(config.global_head_selection_path))
        selected_datasets = [
            item
            for item in selection_certificate["datasets"]
            if item.get("dataset_id") == config.global_head_dataset_id
        ]
        if len(selected_datasets) != 1 or (
            selected_datasets[0].get("selected_head") != config.variant_name
            and not config.post_selection_sensitivity
        ):
            frozen = selected_datasets[0].get("selected_head") if len(selected_datasets) == 1 else None
            raise ValueError(
                f"Test evaluation rejected for {config.variant_name}: frozen head for "
                f"{config.global_head_dataset_id!r} is {frozen!r}."
            )
        config.selection_plan_path = str(selection_certificate["plan_path"])
        config.selection_campaign_id = str(selected_datasets[0]["campaign_id"])
    elif not config.allow_legacy_ungrouped_cv:
        if not all(
            (
                config.selection_plan_path,
                config.global_head_dataset_id,
                config.selection_campaign_id,
                config.selection_cell_id,
            )
        ):
            raise ValueError(
                "Validation-only publication runs require a frozen --selection-plan, "
                "--global-head-dataset-id, --selection-campaign-id and --selection-cell-id."
            )
    set_global_seed(config.seed)
    tf.get_logger().setLevel("ERROR")
    configure_tensorflow_runtime()

    dataset_root = Path(config.dataset_root).expanduser().resolve()
    output_dir = Path(config.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not config.evaluate_test:
        forbidden_test_artifacts = [
            output_dir / "artifacts_summary_test.json",
            output_dir / "predictions_test.csv",
            output_dir / "predictions_test.npz",
            output_dir / "confusion_matrix_test.png",
            output_dir / "gradcam_explainability_cases.png",
            output_dir / "gradcam_explainability_cases.cases.csv",
            output_dir / "gradcam_explainability_cases.audit.json",
        ]
        prior_artifacts = load_json(output_dir / "artifacts_summary.json", {})
        if prior_artifacts.get("test_metrics", {}).get("available") is True:
            raise RuntimeError(
                "Deferred-test selection cannot reuse an output directory whose test was already evaluated."
            )
        residues = [str(path) for path in forbidden_test_artifacts if path.exists()]
        if residues:
            raise RuntimeError(
                "Deferred-test selection requires a test-blind output directory; stale test artifacts exist: "
                + ", ".join(residues)
            )

    split_directories = resolve_split_directories(dataset_root)
    training_root = split_directories["train"]
    validation_root = split_directories["val"]
    test_root = split_directories["test"]

    class_directories = sorted([item for item in training_root.iterdir() if item.is_dir()], key=lambda item: item.name)
    class_to_index = {directory.name: idx for idx, directory in enumerate(class_directories)}
    class_names = [clean_class_name(directory.name) for directory in class_directories]

    lineage_manifest_path = resolve_lineage_manifest_path(config, dataset_root)
    lineage_plan = None
    dataset_content_fingerprint = None
    comparison_split_fingerprints = None
    condition_audit = None
    lineage_manifest_sha256 = None
    global_head_selection_audit = None
    selection_predeclaration_audit = None
    real_source_counts_by_split_class = None
    if lineage_manifest_path is not None:
        if config.max_train_samples_per_class is not None or config.max_eval_samples_per_class is not None:
            raise ValueError(
                "Per-class record caps are disabled with lineage-safe CV because they can sever a source from "
                "its descendants. Use a deliberately small manifest/dataset for smoke audits instead."
            )
        inventory = collect_dataset_inventory(dataset_root)
        manifest_records, generation_runs, manifest_metadata = load_lineage_manifest(
            lineage_manifest_path,
            dataset_root,
        )
        all_records = attach_manifest_to_inventory(inventory, manifest_records)
        all_records = add_classification_columns(all_records, class_to_index=class_to_index)
        lineage_plan = build_lineage_plan(
            all_records,
            generation_runs,
            n_splits=config.n_splits,
            seed=config.seed,
            manifest_metadata=manifest_metadata,
            check_real_hashes=config.check_real_source_hashes,
            strict_generator_fold_isolation=config.strict_generator_fold_isolation,
        )
        train_records = all_records[all_records["split"] == "train"].reset_index(drop=True)
        validation_records = all_records[all_records["split"] == "val"].reset_index(drop=True)
        test_records = (
            all_records[all_records["split"] == "test"].reset_index(drop=True)
            if config.evaluate_test
            else all_records.iloc[0:0].copy()
        )
        fold_partitions = []
        for fold_plan in lineage_plan.folds:
            allowed_train_paths = set(all_records.loc[list(fold_plan.train_positions), "path"].astype(str))
            allowed_val_paths = set(all_records.loc[list(fold_plan.validation_positions), "path"].astype(str))
            train_index = np.flatnonzero(train_records["path"].isin(allowed_train_paths).to_numpy())
            val_index = np.flatnonzero(train_records["path"].isin(allowed_val_paths).to_numpy())
            fold_partitions.append((fold_plan.fold, train_index, val_index))
        lineage_fingerprint = lineage_plan.fingerprint
        dataset_content_fingerprint = lineage_plan.audit["validation"].get(
            "dataset_content_fingerprint"
        )
        comparison_split_fingerprints = lineage_plan.audit["validation"].get(
            "comparison_split_fingerprints"
        )
        lineage_manifest_sha256 = lineage_plan.audit["manifest"].get("manifest_sha256")
        condition_audit = derive_condition_audit(all_records, generation_runs, config.augmentation_mode)
        manifest_dataset_condition_audit = validate_manifest_dataset_condition(
            all_records,
            generation_runs,
            manifest_metadata,
            config.global_head_dataset_id,
            config.selection_cell_id,
        )
        real_records = all_records[all_records["role"] == "real"].copy()
        real_records["display_name"] = real_records["class_name"].map(clean_class_name)
        real_source_counts_by_split_class = {
            split: {
                str(name): int(count)
                for name, count in real_records[real_records["split"] == split]
                .groupby("display_name")["source_id"]
                .nunique()
                .sort_index()
                .items()
            }
            for split in ("train", "val", "test")
        }
        print(f"[lineage] Leakage-safe manifest accepted: {lineage_manifest_path}")
        print(f"[lineage] Audit fingerprint: {lineage_fingerprint}")
        if lineage_plan.audit["cv_interpretation"] == "conditional_on_fixed_generator":
            print(
                "[lineage-warning] Classifier folds are source-disjoint, but generator_fit_source_ids "
                "overlap internal fold validation. Internal CV is conditional_on_fixed_generator, not "
                "end-to-end independent. External validation/test remain strictly disjoint.",
                flush=True,
            )
    else:
        if config.evaluate_test:
            raise ValueError("Test evaluation is forbidden in legacy ungrouped CV mode.")
        if not config.allow_legacy_ungrouped_cv:
            raise ValueError(
                "Leakage-safe CV requires --lineage-manifest (or dataset_root/lineage_manifest.json). "
                "The runner will not infer real/synthetic ancestry from filenames. For a verified real-only "
                "dataset, create a manifest explicitly with lineage_cv.py --create-all-real-manifest. "
                "Use --allow-legacy-ungrouped-cv only to reproduce old, scientifically non-equivalent runs."
            )
        print(
            "[warning] Explicit legacy mode: StratifiedKFold is splitting files, not source lineages. "
            "Do not report this run as leakage-safe.",
            flush=True,
        )
        train_records = collect_split_records(
            training_root,
            seed=config.seed,
            class_to_index=class_to_index,
            max_samples_per_class=config.max_train_samples_per_class,
        )
        validation_records = collect_split_records(
            validation_root,
            seed=config.seed,
            class_to_index=class_to_index,
            max_samples_per_class=config.max_eval_samples_per_class,
        )
        test_records = (
            collect_split_records(
                test_root,
                seed=config.seed,
                class_to_index=class_to_index,
                max_samples_per_class=config.max_eval_samples_per_class,
            )
            if config.evaluate_test
            else pd.DataFrame(columns=train_records.columns)
        )
        splitter = StratifiedKFold(n_splits=config.n_splits, shuffle=True, random_state=config.seed)
        fold_partitions = [
            (fold, train_index, val_index)
            for fold, (train_index, val_index) in enumerate(
                splitter.split(train_records["path"], train_records["label"]),
                start=1,
            )
        ]
        lineage_fingerprint = None

    if config.evaluate_test:
        if (
            dataset_content_fingerprint is None
            or not isinstance(comparison_split_fingerprints, dict)
            or not isinstance(condition_audit, dict)
        ):
            raise ValueError("Test evaluation requires a complete lineage/content/condition audit.")
        global_head_selection_audit = validate_test_selection_gate(
            selection_path=Path(str(config.global_head_selection_path)),
            dataset_id=str(config.global_head_dataset_id),
            expected_head=config.variant_name,
            dataset_root=dataset_root,
            class_count=len(class_names),
            current_config=json.loads(json.dumps(asdict(config), ensure_ascii=True)),
            dataset_content_fingerprint=dataset_content_fingerprint,
            comparison_split_fingerprints=comparison_split_fingerprints,
            condition_audit=condition_audit,
            real_source_counts_by_split_class=real_source_counts_by_split_class,
            allow_post_selection_sensitivity=config.post_selection_sensitivity,
        )
        config.selection_cell_id = str(global_head_selection_audit["cell_id"])

    if lineage_plan is not None:
        selection_predeclaration_audit = validate_selection_plan_predeclaration(
            plan_path=Path(str(config.selection_plan_path)),
            dataset_id=str(config.global_head_dataset_id),
            campaign_id=str(config.selection_campaign_id),
            cell_id=str(config.selection_cell_id),
            dataset_root=dataset_root,
            class_count=len(class_names),
            current_config=json.loads(json.dumps(asdict(config), ensure_ascii=True)),
            real_source_counts_by_split_class=real_source_counts_by_split_class,
            condition_audit=condition_audit,
        )

    run_fingerprint = build_run_fingerprint(config, lineage_fingerprint)
    for fold_index in range(1, config.n_splits + 1):
        state_path = output_dir / f"fold_{fold_index}" / "fold_state.json"
        state = load_json(state_path, {})
        if state and not config.resume_training:
            raise RuntimeError(
                "resume_training=False requires a fresh output directory; existing fold state "
                f"was found for fold {fold_index}."
            )
        if state and state.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError(
                f"Output directory contains fold {fold_index} state from a different code/configuration/"
                "dataset fingerprint. No audit files were overwritten; use a fresh output directory."
            )
    if lineage_plan is not None:
        persist_lineage_plan(lineage_plan, output_dir)
    effective_verbose = derive_effective_verbose(config)
    train_images_all = None
    train_labels_all = None
    validation_images_all = None
    validation_labels_all = None
    test_images_all = None
    test_labels_all = None

    if config.load_images_into_memory:
        print("[io] Preloading dataset into memory to avoid re-reading from disk between folds.")
        train_images_all, train_labels_all = load_images_to_numpy(train_records, config.image_size)
        validation_images_all, validation_labels_all = load_images_to_numpy(validation_records, config.image_size)
        if config.evaluate_test:
            test_images_all, test_labels_all = load_images_to_numpy(test_records, config.image_size)

    print_dataset_summary(train_records, validation_records, test_records)
    summarize_variant(config)

    histories: list[dict[str, list[float]]] = []
    fold_summaries: list[dict[str, Any]] = []
    model_paths: list[Path] = []

    for fold_index, train_index, val_index in fold_partitions:
        fold_seed = derive_fold_seed(config.seed, fold_index)
        set_global_seed(fold_seed)
        print(f"\n========== Fold {fold_index}/{config.n_splits} ==========")
        fold_dir = output_dir / f"fold_{fold_index}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = fold_dir / "best_model.keras"
        history_path = fold_dir / "history.json"
        state_path = fold_dir / "fold_state.json"

        fold_train = train_records.iloc[train_index].reset_index(drop=True)
        fold_val = train_records.iloc[val_index].reset_index(drop=True)
        state = load_json(state_path, {})
        if state and state.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError(
                f"Fold {fold_index} contains checkpoints from a different configuration or lineage plan. "
                "Use a new output directory; stale file-level-CV checkpoints must not be resumed."
            )
        if lineage_plan is not None:
            train_groups = set(fold_train["source_id"].astype(str))
            validation_groups = set(fold_val["source_id"].astype(str))
            if train_groups & validation_groups:
                raise AssertionError(f"Fold {fold_index} has source lineage overlap after record materialization.")
            if set(fold_val["role"].astype(str)) != {"real"}:
                raise AssertionError(f"Fold {fold_index} internal validation is not real-only.")
        train_images = None
        train_labels = None
        val_images = None
        val_labels = None

        if (
            config.resume_training
            and state.get("status") == "completed"
            and checkpoint_path.exists()
            and history_path.exists()
            and "summary" in state
        ):
            expected_checkpoint_sha256 = state["summary"].get("checkpoint_sha256")
            if (
                not expected_checkpoint_sha256
                or sha256_file(checkpoint_path) != expected_checkpoint_sha256
            ):
                raise RuntimeError(
                    f"Completed fold {fold_index} checkpoint is missing, corrupt, or was replaced. "
                    "Use a fresh output directory."
                )
            print(f"[resume] Fold {fold_index} ja concluido. Reutilizando artefatos salvos.")
            fold_history = load_json(history_path, {})
            summary = dict(state["summary"])
            summary["model_path"] = str(checkpoint_path)
            histories.append(fold_history)
            fold_summaries.append(summary)
            model_paths.append(checkpoint_path)
            continue

        if config.augmentation_mode == "traditional":
            if config.load_images_into_memory:
                train_images = train_images_all[train_index]
                train_labels = train_labels_all[train_index]
                val_images = train_images_all[val_index]
                val_labels = train_labels_all[val_index]
                train_dataset = build_numpy_image_data_generator(
                    train_images,
                    train_labels,
                    config=config,
                    training=True,
                )
                val_dataset = build_numpy_image_data_generator(
                    val_images,
                    val_labels,
                    config=config,
                    training=False,
                )
            else:
                train_dataset = build_image_data_generator(
                    fold_train,
                    config=config,
                    training=True,
                    class_names=class_names,
                )
                val_dataset = build_image_data_generator(
                    fold_val,
                    config=config,
                    training=False,
                    class_names=class_names,
                )
        else:
            if config.load_images_into_memory:
                train_images = train_images_all[train_index]
                train_labels = train_labels_all[train_index]
                val_images = train_images_all[val_index]
                val_labels = train_labels_all[val_index]
                train_dataset = build_tf_dataset_from_arrays(train_images, train_labels, config=config, training=True)
                val_dataset = build_tf_dataset_from_arrays(val_images, val_labels, config=config, training=False)
            else:
                train_dataset = build_tf_dataset(fold_train, config=config, training=True)
                val_dataset = build_tf_dataset(fold_val, config=config, training=False)

        initial_history: dict[str, list[float]] = {}
        initial_epoch = 0

        if config.resume_training and state.get("status") in {"running", "interrupted"}:
            print(
                f"[resume] Fold {fold_index} was partial. Restarting this fold at epoch 1; "
                "completed folds remain cached and callback state is reset consistently.",
                flush=True,
            )
        model = build_model(config=config, num_classes=len(class_names))

        state_callback = FoldStateCallback(
            state_path=state_path,
            history_path=history_path,
            initial_history=initial_history,
            initial_epoch=initial_epoch,
            save_every_epochs=config.state_save_frequency_epochs,
            run_fingerprint=run_fingerprint,
            fold_seed=fold_seed,
        )
        interrupt_handler = GracefulInterruptHandler()
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=config.early_stopping_patience,
                min_delta=config.early_stopping_min_delta,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=checkpoint_path,
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=config.reduce_lr_factor,
                patience=config.reduce_lr_patience,
                min_lr=config.reduce_lr_min_lr,
                min_delta=config.reduce_lr_min_delta,
                verbose=1,
            ),
            StopOnInterruptCallback(interrupt_handler),
            StopOnMinLRStagnation(
                monitor="val_loss",
                min_lr=config.reduce_lr_min_lr,
                min_delta=config.reduce_lr_min_delta,
                patience=config.stop_on_min_lr_patience,
            ),
        ]
        callbacks.append(state_callback)

        fit_history = None
        try:
            with interrupt_handler:
                fit_history = model.fit(
                    train_dataset,
                    validation_data=val_dataset,
                    epochs=config.epochs,
                    initial_epoch=initial_epoch,
                    callbacks=callbacks,
                    verbose=effective_verbose,
                )
        except KeyboardInterrupt:
            if state_callback is not None:
                state_callback.mark_interrupted()
            print(f"\n[interrupted] Training paused at fold {fold_index}.")
            release_memory(
                model,
                train_dataset,
                val_dataset,
                train_images,
                train_labels,
                val_images,
                val_labels,
            )
            return build_interrupted_artifacts(
                config=config,
                dataset_root=dataset_root,
                output_dir=output_dir,
                class_names=class_names,
                fold_summaries=fold_summaries,
                histories=histories,
                interrupted_fold=fold_index,
                run_fingerprint=run_fingerprint,
                lineage_safe_cv=lineage_plan is not None,
                lineage_fingerprint=lineage_fingerprint,
                lineage_manifest_sha256=lineage_manifest_sha256,
                dataset_content_fingerprint=dataset_content_fingerprint,
                cv_interpretation=(
                    lineage_plan.audit["cv_interpretation"] if lineage_plan is not None else "legacy_file_level"
                ),
                end_to_end_independent_cv=(
                    lineage_plan.audit["end_to_end_independent_cv"] if lineage_plan is not None else False
                ),
            )

        if interrupt_handler.interrupted:
            if state_callback is not None:
                state_callback.mark_interrupted()
                partial_history = state_callback.history
            else:
                partial_history = {
                    key: [float(value) for value in values]
                    for key, values in (fit_history.history if fit_history is not None else {}).items()
                }
            print(f"\n[interrupted] Training paused at fold {fold_index}.")
            release_memory(
                model,
                train_dataset,
                val_dataset,
                train_images,
                train_labels,
                val_images,
                val_labels,
            )
            return build_interrupted_artifacts(
                config=config,
                dataset_root=dataset_root,
                output_dir=output_dir,
                class_names=class_names,
                fold_summaries=fold_summaries,
                histories=histories + [partial_history],
                interrupted_fold=fold_index,
                run_fingerprint=run_fingerprint,
                lineage_safe_cv=lineage_plan is not None,
                lineage_fingerprint=lineage_fingerprint,
                lineage_manifest_sha256=lineage_manifest_sha256,
                dataset_content_fingerprint=dataset_content_fingerprint,
                cv_interpretation=(
                    lineage_plan.audit["cv_interpretation"] if lineage_plan is not None else "legacy_file_level"
                ),
                end_to_end_independent_cv=(
                    lineage_plan.audit["end_to_end_independent_cv"] if lineage_plan is not None else False
                ),
            )

        if state_callback is not None:
            history_dict = state_callback.history
        else:
            history_dict = {
                key: [float(value) for value in values]
                for key, values in (fit_history.history if fit_history is not None else {}).items()
            }
        save_json(history_path, history_dict)
        histories.append(history_dict)

        summary = build_fold_summary(
            history_dict=history_dict,
            fold_index=fold_index,
            fold_train=fold_train,
            fold_val=fold_val,
            checkpoint_path=checkpoint_path,
        )
        summary["run_fingerprint"] = run_fingerprint
        summary["fold_seed"] = fold_seed
        summary["checkpoint_sha256"] = sha256_file(checkpoint_path)
        summary["checkpoint_size_bytes"] = checkpoint_path.stat().st_size
        if state_callback is not None:
            state_callback.mark_completed(summary)
        fold_summaries.append(summary)
        model_paths.append(checkpoint_path)
        print(summary)
        release_memory(
            model,
            train_dataset,
            val_dataset,
            fold_train,
            fold_val,
            train_images,
            train_labels,
            val_images,
            val_labels,
        )

    print("[postprocess] Saving fold summary.", flush=True)
    save_json(output_dir / "fold_results.json", fold_summaries)
    print("[postprocess] Generating training curves.", flush=True)
    plot_training_curves(histories, output_dir / "training_curves.png")

    # Disable XLA/tf.function tracing for ensemble inference to avoid multi-hour
    # CPU JIT compilations that block post-processing silently.
    tf.config.run_functions_eagerly(True)

    if config.evaluate_test:
        print(
            "[postprocess] Reusing hash-frozen external-validation predictions without rewriting them.",
            flush=True,
        )
        validation_eval = load_frozen_validation_evaluation(
            global_head_selection_audit,
            class_names,
        )
        print("[postprocess] Evaluating ensemble on the test set.", flush=True)
        test_eval = evaluate_ensemble(
            model_paths=model_paths,
            records=test_records,
            config=config,
            split_name="test",
            class_names=class_names,
            output_dir=output_dir,
            preloaded_images=test_images_all,
            preloaded_labels=test_labels_all,
        )
    else:
        print("[postprocess] Evaluating ensemble on external validation.", flush=True)
        validation_eval = evaluate_ensemble(
            model_paths=model_paths,
            records=validation_records,
            config=config,
            split_name="val",
            class_names=class_names,
            output_dir=output_dir,
            preloaded_images=validation_images_all,
            preloaded_labels=validation_labels_all,
        )
        print(
            "[postprocess] Test evaluation deferred; select the global head from external validation first.",
            flush=True,
        )
        test_eval = {"metrics": {"available": False, "reason": "deferred_until_global_head_selection"}}

    best_fold = max(fold_summaries, key=lambda item: item["best_val_accuracy"])
    best_model_path = Path(best_fold["model_path"])

    gradcam_case_audit = None
    gradcam_rights_audit = None
    if test_eval.get("metrics", {}).get("available", True) and global_head_selection_audit.get(
        "publication_primary", False
    ):
        eligible_records, eligible_mask, gradcam_rights_audit = filter_gradcam_rights_allowlist(
            test_records,
            global_head_selection_audit["gradcam_rights_manifest"],
            str(config.global_head_dataset_id),
        )
        if len(eligible_records):
            print("[postprocess] Generating rights-cleared Grad-CAM cases.", flush=True)
            gradcam_case_audit = plot_explainability_cases(
                records=eligible_records,
                predicted_labels=np.asarray(test_eval["y_pred"])[eligible_mask],
                probabilities=np.asarray(test_eval["probabilities"])[eligible_mask],
                class_names=class_names,
                model_path=best_model_path,
                config=config,
                output_path=output_dir / "gradcam_explainability_cases.png",
                rights_audit=gradcam_rights_audit,
            )
            print("[postprocess] Grad-CAM completed.", flush=True)
        else:
            print("[postprocess] Grad-CAM omitted: rights allow-list has zero eligible cases.")

    if config.evaluate_test:
        revalidated_validation = load_frozen_validation_evaluation(
            global_head_selection_audit,
            class_names,
        )
        if revalidated_validation != validation_eval:
            raise RuntimeError("Frozen validation evidence changed during test post-processing.")

    artifacts = {
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "config": asdict(config),
        "variant_name": config.variant_name,
        "variant_aliases": list(config.variant_aliases),
        "class_names": class_names,
        "fold_summaries": fold_summaries,
        "run_fingerprint": run_fingerprint,
        "classifier_code_fingerprint": classifier_code_fingerprint(),
        "runtime_environment": runtime_environment_audit(),
        "image_input_pipeline": {
            "load_images_into_memory": config.load_images_into_memory,
            "backend": config.image_loading_backend,
            "resize_method": config.image_resize_method,
        },
        "callback_protocol": {
            "early_stopping": {
                "monitor": "val_loss",
                "patience": config.early_stopping_patience,
                "min_delta": config.early_stopping_min_delta,
                "restore_best_weights": True,
            },
            "reduce_lr_on_plateau": {
                "monitor": "val_loss",
                "factor": config.reduce_lr_factor,
                "patience": config.reduce_lr_patience,
                "min_lr": config.reduce_lr_min_lr,
                "min_delta": config.reduce_lr_min_delta,
            },
            "stop_on_min_lr_stagnation": {
                "monitor": "val_loss",
                "min_lr": config.reduce_lr_min_lr,
                "min_delta": config.reduce_lr_min_delta,
                "patience": config.stop_on_min_lr_patience,
                "lr_threshold_epsilon": 1e-12,
            },
        },
        "backbone_call_mode": "propagated_train_eval_context",
        "lineage_safe_cv": (
            lineage_plan.audit["end_to_end_independent_cv"] if lineage_plan is not None else False
        ),
        "classifier_lineage_safe_cv": lineage_plan is not None,
        "cv_interpretation": (
            lineage_plan.audit["cv_interpretation"] if lineage_plan is not None else "legacy_file_level"
        ),
        "end_to_end_independent_cv": (
            lineage_plan.audit["end_to_end_independent_cv"] if lineage_plan is not None else False
        ),
        "lineage_audit_fingerprint": lineage_fingerprint,
        "lineage_manifest_sha256": lineage_manifest_sha256,
        "dataset_content_fingerprint": dataset_content_fingerprint,
        "comparison_split_fingerprints": comparison_split_fingerprints,
        "condition_audit": condition_audit,
        "manifest_dataset_condition_audit": (
            manifest_dataset_condition_audit if lineage_plan is not None else None
        ),
        "real_source_counts_by_split_class": real_source_counts_by_split_class,
        "global_head_selection": global_head_selection_audit,
        "test_evaluation_role": (
            global_head_selection_audit.get("evaluation_role")
            if global_head_selection_audit is not None
            else None
        ),
        "gradcam_rights_audit": gradcam_rights_audit,
        "selection_predeclaration": selection_predeclaration_audit,
        "partial_fold_resume_policy": config.partial_fold_resume_policy,
        "validation_metrics": validation_eval.get("metrics", {"available": False}),
        "test_metrics": test_eval.get("metrics", {"available": False}),
        "best_model_path": str(best_model_path),
        "saved_files": {
            "curves": str(output_dir / "training_curves.png"),
            "confusion_matrix": str(output_dir / "confusion_matrix_test.png"),
            "explainability": (
                str(output_dir / "gradcam_explainability_cases.png")
                if gradcam_case_audit
                else None
            ),
            "explainability_cases": (
                gradcam_case_audit.get("cases_csv_path") if gradcam_case_audit else None
            ),
            "explainability_audit": (
                gradcam_case_audit.get("sidecar_path") if gradcam_case_audit else None
            ),
            "fold_results": str(output_dir / "fold_results.json"),
            "lineage_audit": str(output_dir / "lineage_audit.json") if lineage_plan is not None else None,
            "fold_assignments": str(output_dir / "fold_assignments.csv") if lineage_plan is not None else None,
            "validation_predictions": validation_eval.get("prediction_audit"),
            "test_predictions": test_eval.get("prediction_audit"),
        },
        "gradcam_audit": (
            {
                **(gradcam_case_audit or {}),
                "generated": True,
                "attribution_fold": int(best_fold["fold"]),
                "attribution_checkpoint_sha256": sha256_file(best_model_path),
                "selection_basis": "highest_internal_validation_accuracy_among_completed_folds",
                "global_head_selection": global_head_selection_audit,
            }
            if gradcam_case_audit is not None
            else (
                {
                    "generated": False,
                    "omission_reason": "rights_allowlist_has_zero_eligible_test_cases",
                    "rights_audit": gradcam_rights_audit,
                    "global_head_selection": global_head_selection_audit,
                }
                if test_eval.get("metrics", {}).get("available", True)
                and global_head_selection_audit.get("publication_primary", False)
                else None
            )
        ),
        "interrupted": False,
    }
    artifacts_filename = "artifacts_summary_test.json" if config.evaluate_test else "artifacts_summary.json"
    print(f"[postprocess] Saving {artifacts_filename}.", flush=True)
    save_json(output_dir / artifacts_filename, artifacts)

    print("\nFinal summary:")
    print(json.dumps(artifacts["validation_metrics"], indent=2, ensure_ascii=True))
    print(json.dumps(artifacts["test_metrics"], indent=2, ensure_ascii=True))

    release_memory(
        train_records,
        validation_records,
        test_records,
        train_images_all,
        train_labels_all,
        validation_images_all,
        validation_labels_all,
        test_images_all,
        test_labels_all,
    )

    return artifacts


def apply_smoke_test_defaults(config: PipelineConfig) -> PipelineConfig:
    return PipelineConfig(
        dataset_root=config.dataset_root,
        output_dir=config.output_dir,
        image_size=min(config.image_size, 96),
        batch_size=min(config.batch_size, 8),
        epochs=1,
        learning_rate=config.learning_rate,
        n_splits=config.n_splits,
        seed=config.seed,
        dropout_rate=config.dropout_rate,
        early_stopping_patience=1,
        early_stopping_min_delta=config.early_stopping_min_delta,
        use_imagenet_weights=False,
        freeze_base=True,
        explainability_examples=min(config.explainability_examples, 3),
        max_train_samples_per_class=config.max_train_samples_per_class or 8,
        max_eval_samples_per_class=config.max_eval_samples_per_class or 2,
        verbose=config.verbose,
        dense_units=config.dense_units,
        optimizer_name=config.optimizer_name,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
        reduce_lr_factor=config.reduce_lr_factor,
        reduce_lr_patience=1,
        reduce_lr_min_lr=config.reduce_lr_min_lr,
        reduce_lr_min_delta=config.reduce_lr_min_delta,
        stop_on_min_lr_patience=config.stop_on_min_lr_patience,
        augmentation_mode=config.augmentation_mode,
        augmentation_rotation_deg=config.augmentation_rotation_deg,
        augmentation_width_shift=config.augmentation_width_shift,
        augmentation_height_shift=config.augmentation_height_shift,
        augmentation_shear=config.augmentation_shear,
        augmentation_zoom=config.augmentation_zoom,
        augmentation_horizontal_flip=config.augmentation_horizontal_flip,
        augmentation_fill_mode=config.augmentation_fill_mode,
        variant_name=config.variant_name,
        variant_aliases=config.variant_aliases,
        resume_training=config.resume_training,
        dataset_num_parallel_calls=-1,
        dataset_prefetch_buffer=-1,
        state_save_frequency_epochs=min(config.state_save_frequency_epochs, 1),
        load_images_into_memory=config.load_images_into_memory,
        image_loading_backend=config.image_loading_backend,
        image_resize_method=config.image_resize_method,
        lineage_manifest_path=config.lineage_manifest_path,
        allow_legacy_ungrouped_cv=config.allow_legacy_ungrouped_cv,
        check_real_source_hashes=config.check_real_source_hashes,
        strict_generator_fold_isolation=config.strict_generator_fold_isolation,
        evaluate_test=config.evaluate_test,
        post_selection_sensitivity=config.post_selection_sensitivity,
        global_head_selection_path=config.global_head_selection_path,
        global_head_dataset_id=config.global_head_dataset_id,
        selection_plan_path=config.selection_plan_path,
        selection_campaign_id=config.selection_campaign_id,
        selection_cell_id=config.selection_cell_id,
        partial_fold_resume_policy=config.partial_fold_resume_policy,
        protocol_revision=config.protocol_revision,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EfficientNetV2B0 with 5-fold cross-validation on folder-structured datasets.")
    parser.add_argument("--dataset-root", required=True, help="Dataset base folder containing the training, validation and test splits.")
    parser.add_argument("--output-dir", default=None, help="Output folder for models and figures.")
    parser.add_argument("--image-size", type=int, default=CANONICAL_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=CANONICAL_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=CANONICAL_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=CANONICAL_LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=CANONICAL_SEED)
    parser.add_argument("--n-splits", type=int, default=CANONICAL_N_SPLITS)
    parser.add_argument("--dropout-rate", type=float, default=0.2)
    parser.add_argument("--early-stopping-patience", type=int, default=CANONICAL_EARLY_STOPPING_PATIENCE)
    parser.add_argument("--early-stopping-min-delta", type=float, default=CANONICAL_EARLY_STOPPING_MIN_DELTA)
    parser.add_argument("--max-train-samples-per-class", type=int, default=None)
    parser.add_argument("--max-eval-samples-per-class", type=int, default=None)
    parser.add_argument("--explainability-examples", type=int, default=4)
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--dense-units", nargs="+", type=int, default=[128], help="List of neurons in the dense layers.")
    parser.add_argument("--optimizer-name", default=CANONICAL_OPTIMIZER_NAME)
    parser.add_argument("--momentum", type=float, default=CANONICAL_MOMENTUM)
    parser.add_argument("--weight-decay", type=float, default=CANONICAL_WEIGHT_DECAY)
    parser.add_argument("--reduce-lr-factor", type=float, default=CANONICAL_REDUCE_LR_FACTOR)
    parser.add_argument("--reduce-lr-patience", type=int, default=CANONICAL_REDUCE_LR_PATIENCE)
    parser.add_argument("--reduce-lr-min-lr", type=float, default=CANONICAL_REDUCE_LR_MIN_LR)
    parser.add_argument("--reduce-lr-min-delta", type=float, default=CANONICAL_REDUCE_LR_MIN_DELTA)
    parser.add_argument("--augmentation-mode", choices=["none", "traditional"], default="none")
    parser.add_argument("--augmentation-rotation-deg", type=float, default=5.0)
    parser.add_argument("--augmentation-width-shift", type=float, default=0.1)
    parser.add_argument("--augmentation-height-shift", type=float, default=0.1)
    parser.add_argument("--augmentation-shear", type=float, default=0.1)
    parser.add_argument("--augmentation-zoom", type=float, default=0.1)
    parser.add_argument("--augmentation-fill-mode", default="nearest")
    parser.add_argument("--no-augmentation-horizontal-flip", action="store_true")
    parser.add_argument("--variant-name", default="default_variant")
    parser.add_argument("--variant-alias", action="append", default=[])
    parser.add_argument("--no-resume-training", action="store_true")
    parser.add_argument("--dataset-num-parallel-calls", type=int, default=-1, help="-1 usa tf.data.AUTOTUNE.")
    parser.add_argument("--dataset-prefetch-buffer", type=int, default=-1, help="-1 usa tf.data.AUTOTUNE.")
    parser.add_argument("--state-save-frequency-epochs", type=int, default=5)
    parser.add_argument("--no-load-images-into-memory", action="store_true")
    weights_group = parser.add_mutually_exclusive_group()
    weights_group.add_argument(
        "--use-imagenet-weights",
        dest="use_imagenet_weights",
        action="store_true",
        default=CANONICAL_USE_IMAGENET_WEIGHTS,
    )
    weights_group.add_argument(
        "--no-imagenet-weights",
        dest="use_imagenet_weights",
        action="store_false",
        help="Legacy explicit spelling for the canonical random initialization.",
    )
    freeze_group = parser.add_mutually_exclusive_group()
    freeze_group.add_argument(
        "--freeze-base",
        dest="freeze_base",
        action="store_true",
        default=CANONICAL_FREEZE_BASE,
    )
    freeze_group.add_argument(
        "--unfreeze-base",
        dest="freeze_base",
        action="store_false",
        help="Legacy explicit spelling for the canonical trainable backbone.",
    )
    parser.add_argument(
        "--lineage-manifest",
        default="",
        help="Strict JSON manifest mapping every image to a real source lineage and generation run.",
    )
    parser.add_argument(
        "--allow-legacy-ungrouped-cv",
        action="store_true",
        help="Explicitly reproduce unsafe file-level StratifiedKFold when no lineage manifest exists.",
    )
    parser.add_argument("--skip-real-source-hash-check", action="store_true")
    parser.add_argument(
        "--strict-generator-fold-isolation",
        action="store_true",
        help="Reject any generator_fit_source_ids overlap with an internal fold validation set.",
    )
    test_group = parser.add_mutually_exclusive_group()
    test_group.add_argument(
        "--defer-test-evaluation",
        dest="defer_test_evaluation",
        action="store_true",
        help="Train/evaluate external validation only (safe default while selecting the global head).",
    )
    test_group.add_argument(
        "--evaluate-test",
        dest="defer_test_evaluation",
        action="store_false",
        help="Evaluate test only with a valid frozen global-head selection certificate.",
    )
    parser.set_defaults(defer_test_evaluation=True)
    parser.add_argument(
        "--post-selection-sensitivity",
        action="store_true",
        help="Evaluate a non-selected head only after the validation-only certificate is frozen.",
    )
    parser.add_argument(
        "--global-head-selection",
        default="",
        help="Frozen global_head_selection.json required before any test inference.",
    )
    parser.add_argument(
        "--global-head-dataset-id",
        default="",
        help="Dataset/domain identifier inside the frozen global-head selection certificate.",
    )
    parser.add_argument("--selection-plan", default="")
    parser.add_argument("--selection-campaign-id", default="")
    parser.add_argument("--selection-cell-id", default="")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else dataset_root / "outputs_efficientnetv2b0"

    config = PipelineConfig(
        dataset_root=str(dataset_root),
        output_dir=str(output_dir),
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        n_splits=args.n_splits,
        seed=args.seed,
        dropout_rate=args.dropout_rate,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        use_imagenet_weights=args.use_imagenet_weights,
        freeze_base=args.freeze_base,
        explainability_examples=args.explainability_examples,
        max_train_samples_per_class=args.max_train_samples_per_class,
        max_eval_samples_per_class=args.max_eval_samples_per_class,
        verbose=args.verbose,
        dense_units=tuple(args.dense_units),
        optimizer_name=args.optimizer_name,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        reduce_lr_factor=args.reduce_lr_factor,
        reduce_lr_patience=args.reduce_lr_patience,
        reduce_lr_min_lr=args.reduce_lr_min_lr,
        reduce_lr_min_delta=args.reduce_lr_min_delta,
        augmentation_mode=args.augmentation_mode,
        augmentation_rotation_deg=args.augmentation_rotation_deg,
        augmentation_width_shift=args.augmentation_width_shift,
        augmentation_height_shift=args.augmentation_height_shift,
        augmentation_shear=args.augmentation_shear,
        augmentation_zoom=args.augmentation_zoom,
        augmentation_horizontal_flip=not args.no_augmentation_horizontal_flip,
        augmentation_fill_mode=args.augmentation_fill_mode,
        variant_name=args.variant_name,
        variant_aliases=tuple(args.variant_alias),
        resume_training=not args.no_resume_training,
        dataset_num_parallel_calls=args.dataset_num_parallel_calls,
        dataset_prefetch_buffer=args.dataset_prefetch_buffer,
        state_save_frequency_epochs=args.state_save_frequency_epochs,
        load_images_into_memory=not args.no_load_images_into_memory,
        lineage_manifest_path=args.lineage_manifest or None,
        allow_legacy_ungrouped_cv=args.allow_legacy_ungrouped_cv,
        check_real_source_hashes=not args.skip_real_source_hash_check,
        strict_generator_fold_isolation=args.strict_generator_fold_isolation,
        evaluate_test=not args.defer_test_evaluation,
        post_selection_sensitivity=args.post_selection_sensitivity,
        global_head_selection_path=args.global_head_selection or None,
        global_head_dataset_id=args.global_head_dataset_id or None,
        selection_plan_path=args.selection_plan or None,
        selection_campaign_id=args.selection_campaign_id or None,
        selection_cell_id=args.selection_cell_id or None,
    )

    if args.smoke_test:
        config = apply_smoke_test_defaults(config)

    artifacts = run_pipeline(config)
    print("\nPipeline concluido.")
    print(json.dumps(artifacts["saved_files"], indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
