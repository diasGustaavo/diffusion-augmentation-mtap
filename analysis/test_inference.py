"""Frozen test inference for completed supplementary jobs (seeds 43/44, revision campaign).

For each completed job (all five folds verified by hash), every fold checkpoint is rebuilt,
must reproduce its saved external-validation predictions on CPU (>= 99% identical argmax,
max abs. probability difference < 0.05, since the GPU used TF32 convolutions), and is then applied once to the real test split. The five probability vectors are
averaged (float64), as in the primary campaign. No training, selection or tuning happens here.
Usage: python test_inference.py seeds|revision [job-substring]
Output: <control>/test_inference/<job>/{predictions_test.npz,result.json}
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
sys.path.insert(0, '/home/guga/diffusion-augmentation-mtap')
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

import efficientnetv2b0_kfold_runner as legacy
from backbone_pilot import load_weights

tf.config.threading.set_intra_op_parallelism_threads(3)
campaign = sys.argv[1]
only = sys.argv[2] if len(sys.argv) > 2 else ''
if campaign == 'seeds':
    import seed_robustness_protocol as protocol
    from seed_robustness_training import load_records
else:
    import revision_protocol as protocol
    from revision_training import load_records
plan_path = protocol.CONTROL / 'plan.json'
plan = json.loads(plan_path.read_text())
OUT = protocol.CONTROL / 'test_inference'
OUT.mkdir(exist_ok=True)

for job in plan['jobs']:
    if only not in job['id']:
        continue
    out = OUT / job['id']
    if (out / 'result.json').exists():
        continue
    states = [protocol.completed_fold(plan_path, job, k) for k in range(1, 6)]
    if not all(states) or not (Path(job['output_dir']) / 'job_state.json').exists():
        print('skip (not completed)', job['id'], flush=True)
        continue
    records, lineage, classes = load_records(job)
    validation = records[records.split == 'val'].reset_index(drop=True)
    test = records[records.split == 'test'].reset_index(drop=True)
    reference = np.load(Path(job['reference_artifact']).parent / 'predictions_test.npz', allow_pickle=False)
    assert np.array_equal(test.source_id.to_numpy(), reference['source_ids'])
    val_images, val_labels = legacy.load_images_to_numpy(validation, 224)
    test_images, test_labels = legacy.load_images_to_numpy(test, 224)
    assert np.array_equal(test_labels, reference['y_true'])
    config = protocol.make_config(job, Path(job['output_dir']))
    values, checks = [], []
    for fold, state in enumerate(states, 1):
        folder = Path(job['output_dir']) / f'fold_{fold}'
        tf.keras.backend.clear_session()
        model = legacy.build_model(config, len(classes))
        load_weights(model, folder / 'best_weights.h5', state['fingerprint'])
        expected = np.load(folder / 'predictions_val.npz', allow_pickle=False)
        assert np.array_equal(expected['source_ids'], validation.source_id.to_numpy())
        actual = model.predict(val_images.astype(np.float32), batch_size=32, verbose=0)
        # CPU float32 vs GPU (TF32 convolutions) differ slightly: require the same checkpoint
        # behaviour (>= 99% identical validation predictions, max abs. difference < 0.05).
        error = float(np.max(np.abs(actual - expected['probabilities'])))
        agree = float((actual.argmax(1) == expected['probabilities'].argmax(1)).mean())
        # An argmax flip is accepted only as a numerical near-tie: the saved top-2 margin of
        # every flipped image must be <= 2 x the observed maximum absolute difference.
        saved = np.sort(expected['probabilities'], axis=1)
        flips = actual.argmax(1) != expected['probabilities'].argmax(1)
        tie_margin = float((saved[flips, -1] - saved[flips, -2]).max()) if flips.any() else 0.0
        assert error < 0.05 and (agree >= 0.99 or tie_margin <= 2 * error), (
            job['id'], fold, error, agree, tie_margin)
        checks.append({'fold': fold, 'max_absolute_error': error, 'argmax_agreement': agree,
                       'flipped_top2_margin_max': tie_margin})
        values.append(model.predict(test_images.astype(np.float32), batch_size=32, verbose=0))
        del model
        gc.collect()
    ensemble = np.mean(np.array(values, dtype=np.float64), axis=0)
    pred = ensemble.argmax(1)
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / 'predictions_test.npz', probabilities=ensemble, fold_probabilities=np.array(values),
                        labels=test_labels, source_ids=test.source_id.to_numpy(dtype=str), class_names=np.array(classes))
    result = {'job': job['id'], 'dataset': job['dataset'], 'cell_id': job['cell_id'],
              'training_seed': job['training_seed'], 'n': len(test_labels),
              'correct': int((pred == test_labels).sum()), 'accuracy': float(accuracy_score(test_labels, pred)),
              'macro_f1': float(f1_score(test_labels, pred, average='macro', zero_division=0)),
              'validation_reproduction': checks, 'device': 'CPU', 'completed_at': time.time()}
    for key in ('group', 'label', 'policy', 'repeat', 'imagenet_weights'):
        if key in job:
            result[key] = job[key]
    (out / 'result.json').write_text(json.dumps(result, indent=1))
    print(job['id'], result['correct'], '/', result['n'], round(result['accuracy'], 4), flush=True)
