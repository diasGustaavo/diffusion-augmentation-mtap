"""Frozen supplementary seed study; original v4 artifacts are read-only inputs."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONTROL = Path('/home/guga/seed_robustness_20261009')
SOURCE = Path('/home/guga/publication_v4_plan/selection_plan_v4.json')
SELECTION = Path('/home/guga/publication_v4_plan/global_head_selection_v4.json')
OUTPUT = Path('/mnt/a/seed_robustness_20261009')
CELLS = ('real_only', 'traditional_10to1', 'generative_lora_10to1',
         'combined_lora_10to1', 'generative_no_lora_10to1', 'combined_no_lora_10to1')
SEEDS = (43, 44)
CODE = ('seed_robustness_protocol.py', 'seed_robustness_training.py',
        'scripts/run_seed_robustness.py', 'scripts/start_seed_robustness.py',
        'efficientnetv2b0_kfold_runner.py', 'experiment_protocol.py', 'variant_protocol.py',
        'lineage_cv.py', 'lineage_manifest.schema.json', 'select_global_head.py',
        'backbone_training.py', 'backbone_pilot.py', 'backbone_models.py',
        'backbone_runtime_revision.py', 'scripts/run_publication_jobs.py')


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def fingerprint(plan_path, job, fold=None):
    return hashlib.sha256(json.dumps({'plan': sha(plan_path), 'job': job,
                                     'fold': fold}, sort_keys=True).encode()).hexdigest()


def make_config(job, output):
    # Import lazily: planning and supervision must not allocate TensorFlow/GPU RAM.
    from efficientnetv2b0_kfold_runner import PipelineConfig
    values = dict(job['expected_config'])
    values.update(dataset_root=job['dataset_root'], output_dir=str(output),
                  seed=job['training_seed'], dense_units=tuple(job['dense_units']),
                  dropout_rate=job['dropout_rate'], variant_name=job['head'],
                  dataset_num_parallel_calls=1, dataset_prefetch_buffer=1,
                  evaluate_test=False, verbose=2)
    return PipelineConfig(**values)


def validate_config(config, job):
    values = asdict(config)
    for key, expected in job['expected_config'].items():
        if key != 'seed' and values[key] != expected:
            raise ValueError(f'Canonical training setting changed: {key}')
    if (values['seed'] != job['training_seed'] or job['split_seed'] != 42
            or tuple(values['dense_units']) != tuple(job['dense_units'])
            or values['dropout_rate'] != job['dropout_rate'] or values['evaluate_test']):
        raise ValueError('Seed/head/test contract changed')


def prepare():
    from experiment_protocol import classifier_code_fingerprint, dependency_versions
    from select_global_head import load_selection_certificate
    from variant_protocol import VARIANT_SPECS_BY_NAME
    from scripts.run_publication_jobs import atomic_json
    path = CONTROL / 'plan.json'
    if path.exists():
        plan = read(path)
        validate_plan(path, plan)
        return plan
    source = read(SOURCE)
    certificate = load_selection_certificate(SELECTION)
    if (certificate['plan_sha256'] != sha(SOURCE)
            or certificate['classifier_code_fingerprint'] != classifier_code_fingerprint()):
        raise ValueError('Original classifier or selection certificate changed')
    selected = {row['dataset_id']: row['selected_head'] for row in certificate['datasets']}
    if selected != {'architecture': 'Variant_A', 'generalist': 'Variant_G'}:
        raise ValueError('Unexpected primary heads; no new head selection is allowed')
    references = []
    for name in CELLS:
        for dataset in source['datasets']:
            cell = next(c for c in dataset['cells'] if Path(c['dataset_root']).name == name)
            head = selected[dataset['dataset_id']]
            artifact_path = Path(cell['artifacts_by_head'][head])
            artifact = read(artifact_path)
            if (artifact.get('interrupted') is not False
                    or artifact['config']['seed'] != 42
                    or not artifact['validation_metrics']['available']):
                raise ValueError(f'Invalid baseline reference: {artifact_path}')
            spec = VARIANT_SPECS_BY_NAME[head]
            for key, value in cell['expected_config'].items():
                if artifact['config'].get(key) != value:
                    raise ValueError(f'Reference protocol mismatch: {key}')
            if (artifact['config']['dense_units'] != spec['dense_units']
                    or artifact['config']['dropout_rate'] != spec['dropout_rate']):
                raise ValueError('Reference head differs from the fixed selection')
            files = [artifact_path, artifact_path.parent / 'fold_assignments.csv',
                     artifact_path.parent / 'predictions_val.npz']
            reference = {'dataset': dataset['dataset_id'], 'cell_id': cell['cell_id'],
                'dataset_root': cell['dataset_root'], 'class_count': dataset['class_count'],
                'head': head, 'dense_units': spec['dense_units'], 'dropout_rate': spec['dropout_rate'],
                'expected_config': cell['expected_config'], 'factors': cell['factors'],
                'real_source_counts': dataset['expected_real_source_counts_by_split_class'],
                'reference_artifact': str(artifact_path),
                'reference_hashes': {str(f): sha(f) for f in files},
                'manifest_sha256': sha(Path(cell['dataset_root']) / 'lineage_manifest.json'),
                'lineage_fingerprint': artifact['lineage_audit_fingerprint'],
                'validation_accuracy_seed42': artifact['validation_metrics']['accuracy'],
                'validation_macro_f1_seed42': artifact['validation_metrics']['macro_f1']}
            references.append(reference)
    jobs = []
    for seed in SEEDS:
        for reference in references:
            item = dict(reference)
            identity = f"{reference['cell_id']}__{reference['head']}__seed{seed}"
            item.update(id=identity, training_seed=seed, split_seed=42, fold_count=5,
                        output_dir=str(OUTPUT / identity), physical_volume='/mnt/a')
            jobs.append(item)
    plan = {'phase': 'supplementary_seed_sensitivity', 'created_at': datetime.now(timezone.utc).isoformat(),
        'source_plan_path': str(SOURCE), 'source_plan_sha256': sha(SOURCE),
        'selection_path': str(SELECTION), 'selection_sha256': sha(SELECTION),
        'code_hashes': {name: sha(ROOT / name) for name in CODE},
        'dependencies': dependency_versions(), 'training_seeds': list(SEEDS), 'split_seed': 42,
        'reference_seed': 42, 'selected_heads': selected, 'jobs': jobs, 'test_evaluation': False,
        'analysis': {'unit': 'five-fold probability ensemble per training seed',
            'outcomes': ['accuracy', 'macro_f1'],
            'contrasts': ['combined_lora_10to1 - real_only',
                'combined_lora_10to1 - traditional_10to1',
                'combined_lora_10to1 - generative_lora_10to1',
                'combined_no_lora_10to1 - traditional_10to1',
                'combined_no_lora_10to1 - generative_no_lora_10to1',
                'combined_lora_10to1 - combined_no_lora_10to1',
                'generative_lora_10to1 - generative_no_lora_10to1'],
            'report': 'All seed values, paired gains, mean and sample SD; no seed selection or seed ensembling',
            'limitations': 'Fixed data partitions/generator; not independent dataset repeats. Seed 42 selected the heads; report this selection origin. Supplemental design chosen after primary results. Test inference is deferred until all jobs and the analysis specification are frozen.'},
        'operations': {'checkpoint': 'atomic weights only; fresh optimizer for partial-fold restart',
            'isolated_fold_processes': True, 'physical_output_volume': '/mnt/a',
            'estimated_output_budget_gib': 8, 'output_reserve_gib': 12,
            'windows_c_reserve_gib': 10, 'original_backbone_campaign': 'paused_by_author'}}
    CONTROL.mkdir(exist_ok=True)
    atomic_json(path, plan)
    return plan


def validate_plan(path, plan):
    from experiment_protocol import dependency_versions
    if (plan['phase'] != 'supplementary_seed_sensitivity' or plan['test_evaluation'] is not False
            or plan['training_seeds'] != [43, 44] or plan['split_seed'] != 42
            or len(plan['jobs']) != 24):
        raise ValueError('Supplementary study contract changed')
    for field, hash_field in (('source_plan_path', 'source_plan_sha256'),
                              ('selection_path', 'selection_sha256')):
        if sha(plan[field]) != plan[hash_field]:
            raise ValueError(f'Frozen reference changed: {field}')
    for name, expected in plan['code_hashes'].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f'Frozen code changed: {name}')
    if dependency_versions() != plan['dependencies']:
        raise ValueError('Frozen dependency environment changed')


def validate_reference(job):
    for name, expected in job['reference_hashes'].items():
        if sha(name) != expected:
            raise ValueError(f'Original reference changed: {name}')
    if sha(Path(job['dataset_root']) / 'lineage_manifest.json') != job['manifest_sha256']:
        raise ValueError('Frozen dataset manifest changed')


def completed_fold(plan_path, job, fold):
    folder = Path(job['output_dir']) / f'fold_{fold}'
    path = folder / 'state.json'
    if not path.exists():
        return None
    state = read(path)
    if state.get('fingerprint') != fingerprint(plan_path, job, fold):
        raise ValueError('Fold fingerprint mismatch')
    if state.get('status') != 'completed':
        return None
    if (state.get('test_evaluation') is not False or state.get('fold') != fold
            or set(state.get('artifact_hashes', {})) != {'best_weights.h5', 'predictions_val.npz', 'history.json'}):
        raise ValueError('Incomplete fold evidence')
    for name, expected in state['artifact_hashes'].items():
        if sha(folder / name) != expected:
            raise ValueError(f'Corrupt completed fold artifact: {folder / name}')
    return state
