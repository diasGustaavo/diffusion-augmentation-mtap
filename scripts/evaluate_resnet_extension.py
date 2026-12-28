"""Separate, frozen post-training inference; never fits or selects models."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CONTROL = Path('/home/guga/resnet_test_20261019')
TRAIN_PLAN = Path('/home/guga/resnet_extension_20261013/plan.json')
PYTHON = Path('/home/guga/masters/.venv_tf/bin/python')

def read(p):
    return json.loads(Path(p).read_text())

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def write(p, value):
    from scripts.run_publication_jobs import atomic_json
    atomic_json(Path(p), value)

def verify_code(protocol):
    if sha(__file__) != protocol['inference_code_sha256']:
        amendment = read(CONTROL/'code_amendment.json')
        assert amendment['original_sha256'] == protocol['inference_code_sha256']
        assert amendment['current_sha256'] == sha(__file__)
        assert sha(CONTROL/'inference_original.py') == amendment['original_sha256']
        assert amendment['scientific_changes'] is False

def freeze():
    from scripts.run_resnet_resilient import validate_policy
    plan = validate_policy()
    assert len(plan['jobs']) == 12
    jobs = []
    for job in plan['jobs']:
        folder = Path(job['output_dir'])
        state = read(folder/'job_state.json')
        assert state['status'] == 'completed' and state['test_evaluation'] is False
        checkpoints = []
        for fold in range(1, 6):
            s = read(folder/f'fold_{fold}'/'state.json')
            assert s['status'] == 'completed'
            checkpoints.append({'fold': fold, 'sha256': s['artifact_hashes']['best_weights.h5'],
                                'fingerprint': s['fingerprint']})
        jobs.append({'id': job['id'], 'checkpoints': checkpoints})
    protocol = {'training_plan_sha256': sha(TRAIN_PLAN), 'inference_code_sha256': sha(__file__),
        'jobs': jobs, 'test_evaluation': True, 'training': False, 'seed': 42,
        'selection': 'All 12 frozen conditions; no reselection of head, seed, epoch or strategy',
        'prediction': 'Same raw pixel loader and ResNet preprocessing; batch 32; mean of five probabilities',
        'validation_gate': 'Reproduce saved validation probabilities within absolute tolerance 1e-5 and identical argmax',
        'report': 'All accuracy, macro-F1 and individual Wilson 95% intervals; descriptive contrasts only',
        'inference_scope': 'Exploratory post-hoc backbone extension on historically examined test sets; primary 38 tests unchanged',
        'contrasts': plan['analysis']['contrasts']}
    CONTROL.mkdir(exist_ok=True)
    path = CONTROL/'protocol.json'
    if path.exists():
        verify_code(read(path))
        protocol['inference_code_sha256'] = read(path)['inference_code_sha256']
        assert read(path) == protocol, 'Frozen inference protocol changed'
    else:
        write(path, protocol)
    return protocol

def infer(job_id):
    import gc
    import numpy as np
    import tensorflow as tf
    from sklearn.metrics import accuracy_score, f1_score
    from resnet_extension_protocol import validate_plan
    from resnet_extension_training import build_resnet_model
    from seed_robustness_protocol import make_config
    from seed_robustness_training import load_records
    from backbone_pilot import load_weights
    import efficientnetv2b0_kfold_runner as legacy
    protocol = read(CONTROL/'protocol.json')
    assert sha(TRAIN_PLAN) == protocol['training_plan_sha256']
    verify_code(protocol)
    plan = read(TRAIN_PLAN)
    validate_plan(TRAIN_PLAN, plan)
    job = next(j for j in plan['jobs'] if j['id'] == job_id)
    certificate = next(j for j in protocol['jobs'] if j['id'] == job_id)
    out = CONTROL/job_id
    out.mkdir(exist_ok=True)
    if (out/'result.json').exists():
        result = read(out/'result.json')
        assert result['protocol_sha256'] == sha(CONTROL/'protocol.json')
        assert sha(out/'predictions_test.npz') == result['predictions_sha256']
        print('Verified completed inference', job_id, flush=True)
        return
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    legacy.configure_tensorflow_runtime()
    assert tf.config.list_physical_devices('GPU'), 'GPU required'
    records, lineage, classes = load_records(job)
    validation = records[records.split == 'val'].reset_index(drop=True)
    test = records[records.split == 'test'].reset_index(drop=True)
    assert len(test) == {'architecture': 190, 'generalist': 80}[job['dataset']]
    reference = np.load(Path(job['reference_artifact']).parent/'predictions_test.npz', allow_pickle=False)
    assert np.array_equal(test.source_id.to_numpy(), reference['source_ids'])
    assert [legacy.clean_class_name(c) for c in classes] == reference['class_names'].tolist()
    assert classes == read(Path(job['output_dir'])/'fold_1/config.json')['classes']
    val_images, val_labels = legacy.load_images_to_numpy(validation, 224)
    test_images, test_labels = legacy.load_images_to_numpy(test, 224)
    np.testing.assert_array_equal(test_labels, reference['y_true'])
    config = make_config(job, Path(job['output_dir']))
    values, validation_checks = [], []
    for checkpoint in certificate['checkpoints']:
        fold = checkpoint['fold']
        folder = Path(job['output_dir'])/f'fold_{fold}'
        assert sha(folder/'best_weights.h5') == checkpoint['sha256']
        tf.keras.backend.clear_session()
        legacy.set_global_seed(42)
        model = build_resnet_model(config, len(classes))
        load_weights(model, folder/'best_weights.h5', checkpoint['fingerprint'])
        expected = np.load(folder/'predictions_val.npz', allow_pickle=False)
        np.testing.assert_array_equal(expected['source_ids'], validation.source_id.to_numpy())
        np.testing.assert_array_equal(expected['labels'], val_labels)
        actual = model.predict(val_images, batch_size=32, verbose=0)
        np.testing.assert_allclose(actual, expected['probabilities'], atol=1e-5, rtol=0)
        np.testing.assert_array_equal(actual.argmax(1), expected['probabilities'].argmax(1))
        validation_checks.append({'fold': fold, 'max_absolute_error': float(np.max(np.abs(actual-expected['probabilities'])))})
        probs = model.predict(test_images, batch_size=32, verbose=0)
        assert np.isfinite(probs).all() and (probs >= 0).all()
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-5)
        values.append(probs)
        print(f'{job_id}: inference fold {fold}/5 complete; validation reproduced', flush=True)
        del model
        gc.collect()
    # Match the float64 accumulation used by the primary test ensembles.
    ensemble = np.mean(np.array(values, dtype=np.float64), axis=0)
    predictions = ensemble.argmax(1)
    target = out/'predictions_test.npz'
    temp = out/'predictions_test.tmp.npz'
    np.savez_compressed(temp, probabilities=ensemble, fold_probabilities=np.array(values),
        labels=test_labels, source_ids=test.source_id.to_numpy(dtype=str), class_names=np.array(classes))
    os.replace(temp, target)
    result = {'status': 'completed', 'job': job_id, 'dataset': job['dataset'],
        'cell_id': job['cell_id'], 'head': job['head'], 'seed': 42, 'n': len(test),
        'accuracy': float(accuracy_score(test_labels, predictions)),
        'macro_f1': float(f1_score(test_labels, predictions, average='macro', zero_division=0)),
        'correct': int(np.sum(predictions == test_labels)), 'test_evaluation': True,
        'protocol_sha256': sha(CONTROL/'protocol.json'), 'predictions_sha256': sha(target),
        'validation_reproduction': validation_checks, 'completed_at': time.time()}
    write(out/'result.json', result)
    print(json.dumps(result), flush=True)

def run_all():
    from contextlib import ExitStack
    from scripts.run_publication_jobs import tensorflow_gpu_environment
    from scripts.run_resnet_resilient import LOCKS
    protocol = freeze()
    with ExitStack() as stack:
        for path in (CONTROL/'.lock', *LOCKS):
            handle = stack.enter_context(path.open('a'))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        environment = tensorflow_gpu_environment(PYTHON)
        environment.update(PYTHONHASHSEED='42', TF_FORCE_GPU_ALLOW_GROWTH='true')
        for index, job in enumerate(protocol['jobs'], 1):
            write(CONTROL/'status.json', {'status': 'running', 'job': job['id'], 'index': index, 'total':12})
            subprocess.run([str(PYTHON), __file__, '--job', job['id']], cwd=ROOT, env=environment, check=True)
        rows = [read(CONTROL/j['id']/'result.json') for j in protocol['jobs']]
        write(CONTROL/'summary.json', {'protocol_sha256':sha(CONTROL/'protocol.json'), 'rows':rows})
        write(CONTROL/'status.json', {'status':'completed', 'jobs':12, 'folds':60, 'at':time.time()})

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job')
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.job:
        infer(args.job)
    elif args.prepare:
        freeze()
    else:
        run_all()
