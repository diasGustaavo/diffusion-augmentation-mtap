"""One isolated fold or ensemble of the frozen supplementary seed study."""
from __future__ import annotations

import argparse
import fcntl
import json
import resource
import signal
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

import efficientnetv2b0_kfold_runner as legacy
from backbone_pilot import load_weights
from backbone_training import TrainingCheckpoint, atomic_predictions, validate_probabilities
from lineage_cv import (attach_manifest_to_inventory, build_lineage_plan,
                        collect_dataset_inventory, load_lineage_manifest, persist_lineage_plan)
from seed_robustness_protocol import (completed_fold, fingerprint, make_config, read, sha,
                                      validate_config, validate_plan, validate_reference)


def load_records(job):
    root = Path(job['dataset_root'])
    records, runs, metadata = load_lineage_manifest(root / 'lineage_manifest.json', root)
    records = attach_manifest_to_inventory(collect_dataset_inventory(root), records)
    classes = sorted(records[records.split == 'train'].class_name.unique())
    if len(classes) != job['class_count']:
        raise ValueError('Class count changed')
    records = legacy.add_classification_columns(records, {name: i for i, name in enumerate(classes)})
    lineage = build_lineage_plan(records, runs, n_splits=5, seed=job['split_seed'],
                                 manifest_metadata=metadata, check_real_hashes=True)
    if lineage.fingerprint != job['lineage_fingerprint']:
        raise ValueError('Source data or fixed seed-42 lineage plan changed')
    reference = pd.read_csv(Path(job['reference_artifact']).parent / 'fold_assignments.csv')
    if not lineage.assignment.equals(reference):
        raise ValueError('Fold assignment differs from the original seed-42 experiment')
    legacy.validate_manifest_dataset_condition(records, runs, metadata, job['dataset'], job['cell_id'])
    condition = legacy.derive_condition_audit(records, runs, job['expected_config']['augmentation_mode'])
    if any(str(condition.get(key)) != str(value) for key, value in job['factors'].items()):
        raise ValueError('Augmentation condition differs from the original experiment')
    counts = {split: {legacy.clean_class_name(name): int(value) for name, value in
        records[(records.split == split) & (records.role == 'real')].groupby('class_name').source_id.nunique().items()}
        for split in ('train', 'val', 'test')}
    if counts != job['real_source_counts']:
        raise ValueError('Real-source counts changed')
    return records, lineage, classes


def train_fold(plan_path, plan, job, fold_number):
    output = Path(job['output_dir'])
    folder = output / f'fold_{fold_number}'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if completed_fold(plan_path, job, fold_number):
            print(f'[resume] verified completed fold {fold_number}', flush=True)
            return
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        legacy.configure_tensorflow_runtime()
        if not tf.config.list_physical_devices('GPU'):
            raise RuntimeError('GPU required; refusing silent CPU fallback')
        config = make_config(job, output)
        validate_config(config, job)
        records, lineage, classes = load_records(job)
        persist_lineage_plan(lineage, output)
        fold = lineage.folds[fold_number - 1]
        train = records.loc[list(fold.train_positions)].reset_index(drop=True)
        internal = records.loc[list(fold.validation_positions)].reset_index(drop=True)
        external = records[records.split == 'val'].reset_index(drop=True)
        if set(train.source_id) & set(internal.source_id) or set(internal.role) != {'real'}:
            raise ValueError('Invalid source-grouped real-only validation')
        tf.keras.backend.clear_session()
        legacy.set_global_seed(job['training_seed'])
        train_images, train_labels = legacy.load_images_to_numpy(train, config.image_size)
        val_images, val_labels = legacy.load_images_to_numpy(internal, config.image_size)
        if config.augmentation_mode == 'traditional':
            train_data = legacy.build_numpy_image_data_generator(train_images, train_labels, config, True)
            val_data = legacy.build_numpy_image_data_generator(val_images, val_labels, config, False)
        else:
            train_data = legacy.build_tf_dataset_from_arrays(train_images, train_labels, config, True)
            val_data = legacy.build_tf_dataset_from_arrays(val_images, val_labels, config, False)
        model = legacy.build_model(config, len(classes))
        identity = fingerprint(plan_path, job, fold_number)
        checkpoint = TrainingCheckpoint(folder, identity, job)
        def interrupted(signum, frame):
            checkpoint.interrupted = True
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, interrupted)
        legacy.save_json(folder / 'config.json', {'study': plan['phase'], 'config': asdict(config),
            'split_seed': job['split_seed'], 'training_seed': job['training_seed'],
            'lineage_fingerprint': lineage.fingerprint, 'train_count': len(train),
            'train_sources': train.source_id.nunique(), 'internal_validation_count': len(internal),
            'classes': classes, 'model_parameters': model.count_params(),
            'runtime': legacy.runtime_environment_audit(), 'test_evaluation': False})
        legacy.save_json(folder / 'state.json', {'status': 'running', 'fingerprint': identity,
                         'fold': fold_number, 'test_evaluation': False})
        # Same model, optimizer, transforms, stopping and best-accuracy selection as v4.
        # Only initialization/shuffling/augmentation seeds change; split seed stays 42.
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=config.early_stopping_patience,
                min_delta=config.early_stopping_min_delta, restore_best_weights=True),
            checkpoint,
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=config.reduce_lr_factor,
                patience=config.reduce_lr_patience, min_lr=config.reduce_lr_min_lr,
                min_delta=config.reduce_lr_min_delta),
            legacy.StopOnMinLRStagnation('val_loss', config.reduce_lr_min_lr,
                                        config.reduce_lr_min_delta, config.stop_on_min_lr_patience),
            tf.keras.callbacks.TerminateOnNaN()]
        print(f"[seed-study] {job['id']} fold={fold_number}/5 training_seed={job['training_seed']} split_seed=42", flush=True)
        started = time.time()
        model.fit(train_data, validation_data=val_data, epochs=config.epochs, verbose=2, callbacks=callbacks)
        if checkpoint.interrupted:
            legacy.save_json(folder / 'state.json', {'status': 'interrupted', 'fingerprint': identity,
                                                     'fold': fold_number, 'test_evaluation': False})
            raise SystemExit(130)
        load_weights(model, folder / 'best_weights.h5', identity)
        images, labels = legacy.load_images_to_numpy(external, config.image_size)
        probabilities = model.predict(images, batch_size=config.batch_size, verbose=0)
        validate_probabilities(probabilities)
        atomic_predictions(folder / 'predictions_val.npz', probabilities, labels, external.source_id)
        prediction = probabilities.argmax(axis=1)
        result = {'status': 'completed', 'fingerprint': identity, 'fold': fold_number,
            'training_seed': job['training_seed'], 'split_seed': job['split_seed'],
            'epochs_completed': len(checkpoint.history), 'elapsed_seconds': time.time() - started,
            'validation_accuracy': accuracy_score(labels, prediction),
            'validation_macro_f1': f1_score(labels, prediction, average='macro', zero_division=0),
            'gpu_peak_bytes': tf.config.experimental.get_memory_info('GPU:0')['peak'],
            'host_max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'test_evaluation': False,
            'artifact_hashes': {name: sha(folder / name) for name in
                               ('best_weights.h5', 'history.json', 'predictions_val.npz')}}
        legacy.save_json(folder / 'state.json', result)
        print(json.dumps(result), flush=True)


def aggregate(plan_path, job):
    output = Path(job['output_dir'])
    states, values = [], []
    identifiers = labels = None
    for fold in range(1, 6):
        state = completed_fold(plan_path, job, fold)
        if state is None:
            raise ValueError('All five completed folds are required')
        states.append(state)
        with np.load(output / f'fold_{fold}' / 'predictions_val.npz', allow_pickle=False) as saved:
            if identifiers is None:
                identifiers, labels = saved['source_ids'], saved['labels']
            elif not np.array_equal(identifiers, saved['source_ids']) or not np.array_equal(labels, saved['labels']):
                raise ValueError('Prediction order differs between folds')
            validate_probabilities(saved['probabilities'])
            values.append(saved['probabilities'])
    probabilities = np.mean(values, axis=0)
    validate_probabilities(probabilities)
    atomic_predictions(output / 'predictions_val.npz', probabilities, labels, identifiers)
    result = {'status': 'completed', 'fingerprint': fingerprint(plan_path, job), 'job': job,
        'folds': states, 'validation_accuracy': accuracy_score(labels, probabilities.argmax(axis=1)),
        'validation_macro_f1': f1_score(labels, probabilities.argmax(axis=1), average='macro', zero_division=0),
        'ensemble_rule': 'arithmetic_mean_probabilities', 'test_evaluation': False,
        'predictions_sha256': sha(output / 'predictions_val.npz')}
    legacy.save_json(output / 'job_state.json', result)
    print(json.dumps(result), flush=True)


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
        raise ValueError('Job is not uniquely declared')
    job = matches[0]
    validate_reference(job)
    if not Path(job['physical_volume']).is_mount():
        raise RuntimeError('Output volume is not mounted')
    if args.aggregate:
        aggregate(path, job)
    else:
        train_fold(path, plan, job, args.fold)


if __name__ == '__main__':
    main()
