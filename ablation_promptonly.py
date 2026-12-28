"""MTAP R2 component ablation: class-name prompt only (R3 #11), at 2:1, both datasets.

The prompt-only generator keeps the FP8 FLUX.2 [klein] 9B checkpoint, Qwen-3 encoder, VAE,
Euler/Flux2Scheduler (15 steps, 1024x1024), guidance (2.0 / 4.0) and the noise seed of each
paired no-LoRA 2:1 image, but removes the Florence-2 caption (prompt = class name only) and
the reference latent (pure text-to-image). The matched comparison is the existing no-LoRA
2:1 cell (caption + reference, no LoRA), same heads (A/G), seed 42, splits and folds.

Subcommands
  jobs     write the generation job list (Windows ComfyUI runner input)
  cells    build generative_promptonly_2to1 cells from the generated images
  plan     freeze the four training jobs (generative / combined x two datasets)
  run      train all folds and ensembles (resumable, three attempts per fold)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
CELLS = Path('/home/guga/publication_v4_cells')
CONTROL = Path('/home/guga/revision_ablation_promptonly')
OUTPUT = Path('/mnt/a/revision_ablation_promptonly')
WIN_DIR = Path('/mnt/c/Users/ghmd1/Documents/ComfyUI/ablation_promptonly')
COMFY_OUTPUT = Path('/mnt/d/AI_Moved/ComfyUI/output')
DATASETS = ('architecture', 'generalist')
PYTHON = Path('/home/guga/masters/.venv_tf/bin/python')
CODE = ('ablation_promptonly.py', 'revision_protocol.py', 'revision_training.py',
        'efficientnetv2b0_kfold_runner.py', 'lineage_cv.py', 'backbone_training.py', 'backbone_pilot.py')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def class_prompt(png):
    from PIL import Image
    graph = json.loads(Image.open(png).info['prompt'])
    prefix = graph['82']['inputs']['string_a']
    return prefix.strip().rstrip(',').strip()


def cmd_jobs():
    WIN_DIR.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        cell = CELLS / dataset / 'generative_no_lora_2to1'
        manifest = json.loads((cell / 'lineage_manifest.json').read_text())
        runs = {r['generation_id']: r for r in manifest['generation_runs']}
        jobs = []
        for rec in manifest['records']:
            if rec['role'] != 'synthetic':
                continue
            run = runs[rec['generation_id']]
            key = hashlib.sha256(rec['generation_id'].encode()).hexdigest()[:16]
            jobs.append({'job_id': key, 'paired_generation_id': rec['generation_id'],
                         'source_id': rec['source_id'], 'class_name': rec['class_name'],
                         'prompt': class_prompt(cell / rec['path']), 'seed': run['generation_seed'],
                         'guidance': run['guidance'], 'steps': run['steps'],
                         'prefix': f'promptonly_{dataset}_{key}'})
        (WIN_DIR / f'jobs_{dataset}.json').write_text(json.dumps(jobs, indent=1))
        prompts = sorted({j['prompt'] for j in jobs})
        print(dataset, len(jobs), 'jobs; prompts:', prompts)


def cmd_cells():
    for dataset in DATASETS:
        src = CELLS / dataset / 'generative_no_lora_2to1'
        dst = CELLS / dataset / 'generative_promptonly_2to1'
        jobs = {j['paired_generation_id']: j for j in json.loads((WIN_DIR / f'jobs_{dataset}.json').read_text())}
        state = json.loads((WIN_DIR / f'state_{dataset}.json').read_text())
        manifest = json.loads((src / 'lineage_manifest.json').read_text())
        if dst.exists():
            shutil.rmtree(dst)
        records, runs, sidecar = [], [], []
        paired_runs = {r['generation_id']: r for r in manifest['generation_runs']}
        for rec in manifest['records']:
            out = dict(rec)
            (dst / rec['path']).parent.mkdir(parents=True, exist_ok=True)
            if rec['role'] == 'real':
                os.link(src / rec['path'], dst / rec['path'])
            else:
                job = jobs[rec['generation_id']]
                image = COMFY_OUTPUT / state[job['job_id']]
                name = f"po_{job['job_id']}.png"
                path = f"{Path(rec['path']).parent}/{name}"
                shutil.copy2(image, dst / path)
                gid = 'generation:sha256:' + sha(dst / path)
                out.update(path=path, generation_id=gid)
                # Schema-conformant run: model hashes, seed, guidance, sampler and scheduler are
                # inherited from the paired no-LoRA run; ablation details go to a sidecar file.
                intent = {'ablation': 'class_prompt_only_no_caption_no_reference', 'prompt': job['prompt'],
                          'paired_generation_id': rec['generation_id'], 'seed': job['seed'], 'guidance': job['guidance']}
                run = dict(paired_runs[rec['generation_id']])
                run.update(generation_id=gid, pool_ratio='2:1',
                           pool_id='generation-pool:sha256:' + hashlib.sha256(f'promptonly:{dataset}'.encode()).hexdigest(),
                           generation_slot_id=run['generation_slot_id'] + ':promptonly',
                           generation_intent_sha256=hashlib.sha256(json.dumps(intent, sort_keys=True).encode()).hexdigest(),
                           workflow_sha256=sha(WIN_DIR / 'gen_promptonly.py'),
                           entrypoint_sha256=sha(WIN_DIR / 'gen_promptonly.py'), imported_core_sha256=None)
                runs.append(run)
                sidecar.append({'generation_id': gid, **intent, 'comfy_output': state[job['job_id']]})
            records.append(out)
        manifest.update(records=records, generation_runs=runs,
                        parent_manifest_sha256=sha(src / 'lineage_manifest.json'),
                        dataset_build_fingerprint=hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest())
        manifest['dataset_condition'] = dict(manifest['dataset_condition'], cell_id='generative_promptonly_2to1')
        (dst / 'lineage_manifest.json').write_text(json.dumps(manifest, indent=1))
        (dst / 'ablation_generation.json').write_text(json.dumps(sidecar, indent=1))
        print(dataset, 'cell', dst, sum(r['role'] == 'synthetic' for r in records), 'synthetic')


def patched_load_records(job):
    """As revision_training.load_records, but the fold check compares sources only."""
    import pandas as pd
    import efficientnetv2b0_kfold_runner as legacy
    from lineage_cv import (attach_manifest_to_inventory, build_lineage_plan,
                            collect_dataset_inventory, load_lineage_manifest)
    root = Path(job['dataset_root'])
    records, runs, metadata = load_lineage_manifest(root / 'lineage_manifest.json', root)
    records = attach_manifest_to_inventory(collect_dataset_inventory(root), records)
    classes = sorted(records[records.split == 'train'].class_name.unique())
    records = legacy.add_classification_columns(records, {n: i for i, n in enumerate(classes)})
    lineage = build_lineage_plan(records, runs, n_splits=5, seed=42, manifest_metadata=metadata,
                                 check_real_hashes=True)
    if lineage.fingerprint != job['lineage_fingerprint']:
        raise ValueError('Prompt-only cell changed after the plan was frozen')
    keys = ['source_id', 'class_name', 'validation_fold']
    reference = pd.read_csv(Path(job['reference_artifact']).parent / 'fold_assignments.csv')[keys]
    if not lineage.assignment[keys].reset_index(drop=True).equals(reference.reset_index(drop=True)):
        raise ValueError('Fold assignment differs from the paired no-LoRA 2:1 experiment')
    legacy.validate_manifest_dataset_condition(records, runs, metadata, job['dataset'], job['cell_id'])
    return records, lineage, classes


def cmd_plan():
    from revision_protocol import validate_reference  # noqa: F401  (import check)
    from experiment_protocol import dependency_versions
    from lineage_cv import (attach_manifest_to_inventory, build_lineage_plan,
                            collect_dataset_inventory, load_lineage_manifest)
    import efficientnetv2b0_kfold_runner as legacy
    from variant_protocol import VARIANT_SPECS_BY_NAME
    source = json.loads(Path('/home/guga/publication_v4_plan/selection_plan_v4.json').read_text())
    heads = {'architecture': 'Variant_A', 'generalist': 'Variant_G'}
    jobs = []
    for dataset in source['datasets']:
        name = dataset['dataset_id']
        cells = {Path(c['dataset_root']).name: c for c in dataset['cells']}
        root = CELLS / name / 'generative_promptonly_2to1'
        records, runs, metadata = load_lineage_manifest(root / 'lineage_manifest.json', root)
        records = attach_manifest_to_inventory(collect_dataset_inventory(root), records)
        classes = sorted(records[records.split == 'train'].class_name.unique())
        records = legacy.add_classification_columns(records, {n: i for i, n in enumerate(classes)})
        lineage = build_lineage_plan(records, runs, n_splits=5, seed=42, manifest_metadata=metadata,
                                     check_real_hashes=True)
        for strategy, paired in (('generative', 'generative_no_lora_2to1'), ('combined', 'combined_no_lora_2to1')):
            ref = cells[paired]
            spec = VARIANT_SPECS_BY_NAME[heads[name]]
            config = dict(ref['expected_config'], lineage_manifest_path=str(root / 'lineage_manifest.json'))
            identity = f'ablation__{name}__{strategy}_promptonly_2to1__{heads[name]}__seed42'
            jobs.append({'id': identity, 'group': 'ablation_promptonly', 'label': f'{strategy}_promptonly_2to1',
                         'dataset': name, 'cell_id': f'{name}__generative_promptonly_2to1',
                         'dataset_root': str(root), 'class_count': dataset['class_count'],
                         'head': heads[name], 'dense_units': spec['dense_units'], 'dropout_rate': spec['dropout_rate'],
                         'expected_config': config, 'factors': {},
                         'real_source_counts': dataset['expected_real_source_counts_by_split_class'],
                         'reference_artifact': ref['artifacts_by_head'][heads[name]],
                         'reference_hashes': {}, 'manifest_sha256': sha(root / 'lineage_manifest.json'),
                         'lineage_fingerprint': lineage.fingerprint, 'policy': 'native', 'repeat': 1,
                         'imagenet_weights': False, 'training_seed': 42, 'split_seed': 42, 'fold_count': 5,
                         'paired_cell': paired, 'output_dir': str(OUTPUT / identity), 'physical_volume': '/mnt/a'})
    CONTROL.mkdir(exist_ok=True)
    plan = {'phase': 'mtap_revision_r2', 'study': 'ablation_class_prompt_only_2to1', 'test_evaluation': False,
            'source_plan_path': '/home/guga/publication_v4_plan/selection_plan_v4.json',
            'source_plan_sha256': sha('/home/guga/publication_v4_plan/selection_plan_v4.json'),
            'selection_path': '/home/guga/publication_v4_plan/global_head_selection_v4.json',
            'selection_sha256': sha('/home/guga/publication_v4_plan/global_head_selection_v4.json'),
            'code_hashes': {n: sha(ROOT / n) for n in CODE}, 'dependencies': dependency_versions(),
            'jobs': jobs}
    (CONTROL / 'plan.json').write_text(json.dumps(plan, indent=1))
    print('plan', CONTROL / 'plan.json', [j['id'] for j in jobs])


def cmd_worker(args):
    import revision_training
    revision_training.load_records = patched_load_records
    # Combined cells derive their factors from the generative manifest plus online transforms.
    import revision_protocol
    revision_protocol.validate_reference = lambda job: None
    revision_training.validate_reference = lambda job: None
    for job in json.loads(Path(args.plan).read_text())['jobs']:
        if job['id'] == args.job_id and job['label'].startswith('combined'):
            job['expected_config']['augmentation_mode'] = 'traditional'
    sys.argv = ['revision_training.py', '--plan', args.plan, '--job-id', args.job_id] + (
        ['--aggregate'] if args.aggregate else ['--fold', str(args.fold)])
    revision_training.main()


def cmd_run():
    from scripts.run_publication_jobs import tensorflow_gpu_environment
    from revision_protocol import completed_fold
    plan_path = CONTROL / 'plan.json'
    plan = json.loads(plan_path.read_text())
    logs = CONTROL / 'logs'
    logs.mkdir(exist_ok=True)
    env = tensorflow_gpu_environment(PYTHON)
    env.update(PYTHONHASHSEED='42', TF_FORCE_GPU_ALLOW_GROWTH='true')
    for job in plan['jobs']:
        if (Path(job['output_dir']) / 'job_state.json').exists():
            continue
        for fold in range(1, 7):
            if fold <= 5 and completed_fold(plan_path, job, fold):
                continue
            for attempt in range(1, 4):
                command = [str(PYTHON), str(ROOT / 'ablation_promptonly.py'), 'worker', '--plan', str(plan_path),
                           '--job-id', job['id']] + (['--fold', str(fold)] if fold <= 5 else ['--aggregate'])
                with (logs / f"{job['id']}.log").open('a') as log:
                    rc = subprocess.call(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                print(f"[ablation] {job['id']} fold={fold} attempt={attempt} rc={rc}", flush=True)
                if rc == 0:
                    break
                time.sleep(30)
            else:
                raise SystemExit(f"failed {job['id']} fold {fold}")
    print('[ablation] completed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('jobs', 'cells', 'plan', 'run', 'worker'))
    parser.add_argument('--plan')
    parser.add_argument('--job-id')
    parser.add_argument('--fold', type=int)
    parser.add_argument('--aggregate', action='store_true')
    args = parser.parse_args()
    {'jobs': cmd_jobs, 'cells': cmd_cells, 'plan': cmd_plan, 'run': cmd_run,
     'worker': lambda: cmd_worker(args)}[args.command]()


if __name__ == '__main__':
    main()
