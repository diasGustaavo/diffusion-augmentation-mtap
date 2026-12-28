"""Frozen plan for the MTAP R2 revision experiments (December 2026).

Groups, in execution order:
  factorial  - 2x2 {synthetic images} x {online traditional transforms}. The new cells are
               real-only data, with or without the dynamic geometric policy, repeated so
               that each epoch has the same number of updates as the 10:1 cells
               (repeat=11). Epoch-matched real+dynamic cells (repeat=1) are also included.
               Seeds 42, 43 and 44.
  seeds      - the six main conditions at 10:1 with training seeds 45 and 46.
  pretrained - ImageNet-initialised EfficientNetV2-B0, architecture only (the generalist
               classes belong to ImageNet itself), seed 42.
  baselines  - RandAugment, AugMix, MixUp and CutMix on real data (step-matched), plus
               generative-with-LoRA 10:1 data with RandAugment, seed 42.
Heads, partitions (split seed 42), generators and the optimiser/callbacks stay those of
the v4 campaign. Training is test-blind; test inference is a separate frozen step.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONTROL = Path('/home/guga/revision_mtap_20261207')
SOURCE = Path('/home/guga/publication_v4_plan/selection_plan_v4.json')
SELECTION = Path('/home/guga/publication_v4_plan/global_head_selection_v4.json')
OUTPUT = Path('/mnt/a/revision_mtap_20261207')
MAIN_CELLS = ('real_only', 'traditional_10to1', 'generative_lora_10to1',
              'combined_lora_10to1', 'generative_no_lora_10to1', 'combined_no_lora_10to1')
CUSTOM_POLICIES = ('randaugment', 'augmix', 'mixup', 'cutmix')
POLICIES = ('native', 'none', 'traditional') + CUSTOM_POLICIES
STEP_REPEAT = 11  # 10:1 stores eleven times the real training count
CODE = ('revision_protocol.py', 'revision_training.py', 'scripts/run_revision_campaign.py',
        'efficientnetv2b0_kfold_runner.py', 'experiment_protocol.py', 'variant_protocol.py',
        'lineage_cv.py', 'backbone_training.py', 'backbone_pilot.py')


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


def effective_mode(job):
    if job['policy'] == 'native':
        return job['expected_config']['augmentation_mode']
    return 'traditional' if job['policy'] == 'traditional' else 'none'


def make_config(job, output, epochs=None):
    from efficientnetv2b0_kfold_runner import PipelineConfig
    values = dict(job['expected_config'])
    values.update(dataset_root=job['dataset_root'], output_dir=str(output),
                  seed=job['training_seed'], dense_units=tuple(job['dense_units']),
                  dropout_rate=job['dropout_rate'], variant_name=job['head'],
                  augmentation_mode=effective_mode(job),
                  use_imagenet_weights=job['imagenet_weights'],
                  dataset_num_parallel_calls=1, dataset_prefetch_buffer=1,
                  evaluate_test=False, verbose=2)
    if epochs is not None:
        values['epochs'] = epochs
    return PipelineConfig(**values)


def validate_config(config, job):
    values = asdict(config)
    overridden = {'seed', 'augmentation_mode', 'use_imagenet_weights'}
    for key, expected in job['expected_config'].items():
        if key not in overridden and values[key] != expected:
            raise ValueError(f'Canonical training setting changed: {key}')
    if (values['seed'] != job['training_seed'] or job['split_seed'] != 42
            or values['augmentation_mode'] != effective_mode(job)
            or values['use_imagenet_weights'] != job['imagenet_weights']
            or tuple(values['dense_units']) != tuple(job['dense_units'])
            or values['dropout_rate'] != job['dropout_rate'] or values['evaluate_test']):
        raise ValueError('Seed/head/policy/test contract changed')


def job_specs():
    specs = []
    for seed in (42, 43, 44):
        for dataset in ('architecture', 'generalist'):
            specs += [('factorial', dataset, 'real_only', 'none', STEP_REPEAT, False, seed, 'real_stepmatched'),
                      ('factorial', dataset, 'real_only', 'traditional', STEP_REPEAT, False, seed, 'realdyn_stepmatched'),
                      ('factorial', dataset, 'real_only', 'traditional', 1, False, seed, 'realdyn_epochmatched')]
    for seed in (45, 46):
        for dataset in ('architecture', 'generalist'):
            specs += [('seeds', dataset, cell, 'native', 1, False, seed, cell) for cell in MAIN_CELLS]
    specs += [('pretrained', 'architecture', cell, 'native', 1, True, 42, f'{cell}_imagenet')
              for cell in MAIN_CELLS]
    for dataset in ('architecture', 'generalist'):
        specs += [('baselines', dataset, 'real_only', policy, STEP_REPEAT, False, 42, f'real_{policy}_stepmatched')
                  for policy in CUSTOM_POLICIES]
        specs.append(('baselines', dataset, 'generative_lora_10to1', 'randaugment', 1, False, 42,
                      'generative_lora_10to1_randaugment'))
    return specs


def prepare():
    from experiment_protocol import dependency_versions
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
    selected = {row['dataset_id']: row['selected_head'] for row in certificate['datasets']}
    if selected != {'architecture': 'Variant_A', 'generalist': 'Variant_G'}:
        raise ValueError('Unexpected primary heads; no new head selection is allowed')
    references = {}
    for dataset in source['datasets']:
        for cell in dataset['cells']:
            name = Path(cell['dataset_root']).name
            if name not in MAIN_CELLS:
                continue
            head = selected[dataset['dataset_id']]
            artifact_path = Path(cell['artifacts_by_head'][head])
            artifact = read(artifact_path)
            if artifact.get('interrupted') is not False or artifact['config']['seed'] != 42:
                raise ValueError(f'Invalid seed-42 reference: {artifact_path}')
            spec = VARIANT_SPECS_BY_NAME[head]
            files = [artifact_path, artifact_path.parent / 'fold_assignments.csv']
            references[(dataset['dataset_id'], name)] = {
                'dataset': dataset['dataset_id'], 'cell_id': cell['cell_id'],
                'dataset_root': cell['dataset_root'], 'class_count': dataset['class_count'],
                'head': head, 'dense_units': spec['dense_units'], 'dropout_rate': spec['dropout_rate'],
                'expected_config': cell['expected_config'], 'factors': cell['factors'],
                'real_source_counts': dataset['expected_real_source_counts_by_split_class'],
                'reference_artifact': str(artifact_path),
                'reference_hashes': {str(f): sha(f) for f in files},
                'manifest_sha256': sha(Path(cell['dataset_root']) / 'lineage_manifest.json'),
                'lineage_fingerprint': artifact['lineage_audit_fingerprint']}
    jobs = []
    for group, dataset, cell, policy, repeat, imagenet, seed, label in job_specs():
        item = dict(references[(dataset, cell)])
        identity = f'{group}__{dataset}__{label}__{item["head"]}__seed{seed}'
        item.update(id=identity, group=group, label=label, policy=policy, repeat=repeat,
                    imagenet_weights=imagenet, training_seed=seed, split_seed=42, fold_count=5,
                    output_dir=str(OUTPUT / identity), physical_volume='/mnt/a')
        jobs.append(item)
    if len({job['id'] for job in jobs}) != len(jobs):
        raise ValueError('Duplicate job identifiers')
    plan = {'phase': 'mtap_revision_r2', 'created_at': datetime.now(timezone.utc).isoformat(),
        'source_plan_path': str(SOURCE), 'source_plan_sha256': sha(SOURCE),
        'selection_path': str(SELECTION), 'selection_sha256': sha(SELECTION),
        'code_hashes': {name: sha(ROOT / name) for name in CODE},
        'dependencies': dependency_versions(), 'split_seed': 42, 'selected_heads': selected,
        'step_repeat': STEP_REPEAT, 'jobs': jobs, 'test_evaluation': False,
        'notes': ('Reviewer-driven controls specified after the v4 results were known; all jobs '
                  'are reported. Step matching equalises updates per epoch, not total updates '
                  'under early stopping; actual epochs are recorded. Augmentation layers: '
                  'Keras 3 RandAugment(num_ops=2,factor=0.5), AugMix(defaults), '
                  'MixUp(alpha=0.2), CutMix(factor=1.0) with categorical cross-entropy.')}
    CONTROL.mkdir(exist_ok=True)
    atomic_json(path, plan)
    return plan


def validate_plan(path, plan):
    from experiment_protocol import dependency_versions
    if plan['phase'] != 'mtap_revision_r2' or plan['test_evaluation'] is not False:
        raise ValueError('Revision study contract changed')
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
    if set(state.get('artifact_hashes', {})) != {'best_weights.h5', 'predictions_val.npz', 'history.json'}:
        raise ValueError('Incomplete fold evidence')
    for name, expected in state['artifact_hashes'].items():
        if sha(folder / name) != expected:
            raise ValueError(f'Corrupt completed fold artifact: {folder / name}')
    return state
