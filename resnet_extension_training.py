"""ResNet model factory with the unchanged v4 fixed-head fold implementation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import tensorflow as tf
import efficientnetv2b0_kfold_runner as legacy
import seed_robustness_training as worker
from backbone_models import ResNetPixels
from resnet_extension_protocol import read, validate_plan
from seed_robustness_protocol import validate_reference


def build_resnet_model(config, num_classes):
    if config.use_imagenet_weights or config.freeze_base or config.optimizer_name != 'adamw':
        raise ValueError('ResNet must be randomly initialized, trainable, with AdamW')
    if tf.keras.mixed_precision.global_policy().name != 'float32':
        raise ValueError('Frozen float32 policy changed')
    base = tf.keras.applications.ResNet50(include_top=False, weights=None,
        input_shape=(config.image_size, config.image_size, 3))
    base.trainable = True
    inputs = tf.keras.Input((config.image_size, config.image_size, 3), name='image')
    x = ResNetPixels(name='resnet_pixel_normalization')(inputs)
    x = legacy.apply_backbone_with_correct_mode(base, x, False)
    x = tf.keras.layers.Activation('linear', name='gradcam_target')(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name='avg_pool')(x)
    for index, units in enumerate(config.dense_units, 1):
        x = tf.keras.layers.Dense(units, activation='relu', name=f'dense_{index}')(x)
        x = tf.keras.layers.Dropout(config.dropout_rate, name=f'dropout_{index}')(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax', name='predictions')(x)
    model = tf.keras.Model(inputs, outputs, name='resnet50_classifier')
    model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=config.learning_rate,
        weight_decay=config.weight_decay), loss='sparse_categorical_crossentropy',
        metrics=['accuracy'], jit_compile=False)
    return model


@contextmanager
def resnet_factory(job, folder):
    """Process-local injection; never edit the frozen EfficientNet implementation."""
    original = legacy.build_model

    def factory(config, classes):
        model = build_resnet_model(config, classes)
        legacy.save_json(folder / 'model_spec.json', {
            'backbone': 'resnet50', 'head': job['head'], 'dense_units': list(config.dense_units),
            'dropout_rate': config.dropout_rate, 'pretrained_weights': None,
            'preprocessing': job['preprocessing'], 'warmup_epochs': 0,
            'model_parameters': model.count_params(), 'feature_width': 2048,
            'model_json': model.to_json(), 'test_evaluation': False})
        print(f"[resnet] {job['id']}; head={job['head']}; parameters={model.count_params()}", flush=True)
        return model

    legacy.build_model = factory
    try:
        yield
    finally:
        legacy.build_model = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--job-id', required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--fold', type=int, choices=range(1, 6))
    group.add_argument('--aggregate', action='store_true')
    args = parser.parse_args()
    path = Path(args.plan)
    plan = read(path)
    validate_plan(path, plan)
    matches = [job for job in plan['jobs'] if job['id'] == args.job_id]
    if len(matches) != 1:
        raise ValueError('Job not uniquely declared')
    job = matches[0]
    validate_reference(job)
    if not Path(job['physical_volume']).is_mount():
        raise RuntimeError('Output disk is not mounted')
    if args.aggregate:
        worker.aggregate(path, job)
    else:
        folder = Path(job['output_dir']) / f'fold_{args.fold}'
        with resnet_factory(job, folder):
            worker.train_fold(path, plan, job, args.fold)


if __name__ == '__main__':
    main()
