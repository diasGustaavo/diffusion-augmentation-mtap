"""Reduced ResNet replication of the published fixed-head v4 comparisons.

Original campaigns and code remain read-only. The old seed-study worker is
reused with an explicitly scoped ResNet model factory in a separate process.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import shutil

import seed_robustness_protocol as original
from seed_robustness_protocol import completed_fold, fingerprint, read, sha
from experiment_protocol import dependency_versions
from scripts.run_publication_jobs import atomic_json

ROOT = Path(__file__).resolve().parent
CONTROL = Path('/home/guga/resnet_extension_20261013')
OUTPUT = Path('/mnt/a/resnet_extension_20261013')
REFERENCE_PLAN = Path('/home/guga/seed_robustness_20261009/plan.json')
CELLS = ('real_only', 'traditional_10to1', 'generative_lora_10to1',
         'generative_no_lora_10to1', 'combined_lora_10to1', 'combined_no_lora_10to1')
CODE = tuple(dict.fromkeys((*original.CODE, 'resnet_extension_protocol.py',
    'resnet_extension_training.py', 'scripts/run_resnet_extension.py',
    'scripts/supervise_seed_recovery.py')))


def expected_jobs(reference):
    jobs = []
    for cell in CELLS:
        for dataset in ('architecture', 'generalist'):
            matches = [j for j in reference['jobs'] if j['training_seed'] == 43
                       and j['cell_id'] == f'{dataset}__{cell}']
            if len(matches) != 1:
                raise ValueError('Reference condition must occur exactly once')
            item = deepcopy(matches[0])
            identity = f"resnet50__{dataset}__{cell}__{item['head']}__seed42"
            item.update(id=identity, backbone='resnet50', training_seed=42,
                split_seed=42, fold_count=5, warmup_epochs=0,
                output_dir=str(OUTPUT / identity), physical_volume='/mnt/a',
                preprocessing='keras.applications.resnet.preprocess_input')
            # These metrics describe EfficientNet references, never ResNet runs.
            item.pop('validation_accuracy_seed42', None)
            item.pop('validation_macro_f1_seed42', None)
            jobs.append(item)
    return jobs


def validate_plan(path, plan):
    reference = read(REFERENCE_PLAN)
    if (plan.get('phase') != 'supplementary_resnet_fixed_heads'
            or plan.get('test_evaluation') is not False
            or plan.get('training_seeds') != [42]
            or plan.get('split_seed') != 42
            or plan.get('reference_plan_sha256') != sha(REFERENCE_PLAN)
            or plan.get('jobs') != expected_jobs(reference)):
        raise ValueError('Frozen ResNet scope/configuration changed')
    original.validate_plan(REFERENCE_PLAN, reference)
    if set(plan['code_hashes']) != set(CODE):
        raise ValueError('Incomplete code integrity contract')
    for name, expected in plan['code_hashes'].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f'Frozen code changed: {name}')
    if plan['dependencies'] != dependency_versions():
        raise ValueError('Frozen dependency environment changed')
    for job in plan['jobs']:
        original.validate_reference(job)


def disk_problems(reserve_a=12, reserve_c=10):
    problems = {}
    for name, reserve in (('/mnt/a', reserve_a), ('/mnt/c', reserve_c)):
        volume = Path(name)
        if not volume.is_mount():
            problems[name] = 'not_mounted'
        elif shutil.disk_usage(volume).free < reserve * 1024**3:
            problems[name] = round(shutil.disk_usage(volume).free / 1024**3, 2)
    return problems


def prepare():
    CONTROL.mkdir(exist_ok=True)
    path = CONTROL / 'plan.json'
    if path.exists():
        plan = read(path)
        validate_plan(path, plan)
        return plan
    original.validate_plan(REFERENCE_PLAN, read(REFERENCE_PLAN))
    if disk_problems(reserve_a=20):
        raise RuntimeError('Need 8 GiB output budget plus physical disk reserves')
    plan = {
        'phase': 'supplementary_resnet_fixed_heads',
        'created_at': datetime.now(timezone.utc).isoformat(),
        'reference_plan': str(REFERENCE_PLAN), 'reference_plan_sha256': sha(REFERENCE_PLAN),
        'code_hashes': {name: sha(ROOT / name) for name in CODE},
        'dependencies': dependency_versions(), 'training_seeds': [42], 'split_seed': 42,
        'jobs': expected_jobs(read(REFERENCE_PLAN)), 'test_evaluation': False,
        'scientific_changes': ['EfficientNetV2-B0 -> ResNet-50',
            'architecture-specific input preprocessing; ResNet RGB -> centered BGR'],
        'unchanged': ['random initialization; all backbone layers trainable',
            'A/G head layer widths and dropout; no new head selection',
            'source-grouped folds, real-only internal/external validation',
            'seed 42, 224 pixels, batch 32, float32, AdamW 3e-4, weight decay 1e-4',
            'max 300 epochs, early stopping 50, LR patience 15, LR floor 1e-6',
            'no warmup, augmentation policies, five-fold probability averaging'],
        'analysis': {
            'unit': 'five-fold probability ensemble; folds are not independent replicates',
            'outcomes': ['accuracy', 'macro_f1'],
            'contrasts': ['combined_lora_10to1 - real_only',
                'combined_lora_10to1 - traditional_10to1',
                'combined_lora_10to1 - generative_lora_10to1',
                'combined_no_lora_10to1 - traditional_10to1',
                'combined_no_lora_10to1 - generative_no_lora_10to1',
                'combined_lora_10to1 - combined_no_lora_10to1',
                'generative_lora_10to1 - generative_no_lora_10to1'],
            'validation_report': 'Report all 12 ensembles and all within-ResNet gains, including negative findings. No significance claims from folds.',
            'test_gate': 'No test pixels or predictions in training. Any test inference is a separate post-completion action, using all frozen conditions, not selected winners.',
            'limitations': ['One training seed; not a seed-robustness study.',
                'Design specified after EfficientNet results and exploratory linear-head ResNet calibration.',
                'Head layouts transferred from EfficientNet selection, not optimized for ResNet.',
                'Backbone feature widths and therefore head parameter counts differ.',
                'Fixed generator and original folds; inherited generator/CV limitations remain.',
                'Traditional fixed/dynamic policies and unequal update counts remain.',
                'Not a search for the best architecture; no guarantee of reduced overfitting.']},
        'operations': {'estimated_output_budget_gib': 8, 'reserve_a_gib': 12,
            'reserve_c_gib': 10, 'isolated_fold_processes': True,
            'partial_fold_resume_policy': 'restart_fold', 'cuda_retries_per_fold': 3,
            'checkpoint': 'atomic best weights only; no latest/full-optimizer copies',
            'old_campaigns': 'paused; artifacts preserved; common locks held'},
    }
    validate_plan(path, plan)
    atomic_json(path, plan)
    return plan
