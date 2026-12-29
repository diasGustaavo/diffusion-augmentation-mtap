"""MTAP R2 component ablations at 2:1 (Reviewer #3, comment 11): caption only and reference only.

Both variants replay the ComfyUI API graph embedded in every paired no-LoRA 2:1 image (same FP8
FLUX.2 [klein] 9B checkpoint, Qwen-3 encoder, VAE, Euler/Flux2Scheduler with 15 steps, 1024x1024,
guidance and noise seed) with exactly one conditioning component removed:

  captiononly  class name + Florence-2 caption as prompt (same caption seed), NO reference latent
               (pure text-to-image);
  refonly      class name alone as prompt (no Florence-2 caption), reference latent kept.

Together with the existing cells this gives the 2x2 {caption} x {reference latent} without LoRA:
full conditioning (generative_no_lora_2to1), caption only, reference only, and class prompt only
(ablation_promptonly.py). Training reuses the frozen revision protocol through the prompt-only
worker (same heads A/G, seed 42, splits and folds). One plan per (variant, dataset).

Usage: python ablation_components.py {jobs|cells|plan|run} <variant> <dataset>
"""
from __future__ import annotations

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
import ablation_promptonly as base

CELLS = base.CELLS
VARIANTS = {'captiononly': 'caption_without_reference_latent', 'refonly': 'reference_latent_without_caption'}
WIN_DIR = Path('/mnt/c/Users/ghmd1/Documents/ComfyUI/ablation_components')
COMFY_OUTPUT = base.COMFY_OUTPUT
CONTROL = Path('/home/guga/revision_ablation_components')
OUTPUT = Path('/mnt/a/revision_ablation_components')
PYTHON = base.PYTHON
CODE = ('ablation_components.py',) + tuple(base.CODE)
sha = base.sha


def graph_for(variant, graph):
    g = json.loads(json.dumps(graph))
    for node in ('67', '84', '85'):  # preview nodes
        g.pop(node, None)
    assert g['22']['inputs']['conditioning'] == ['39', 0] and g['39']['class_type'] == 'ReferenceLatent'
    assert g['6']['inputs']['text'] == ['82', 0] and g['82']['class_type'] == 'StringConcatenate'
    assert 'LoraLoader' not in {n['class_type'] for n in g.values()}
    if variant == 'captiononly':
        g['22']['inputs']['conditioning'] = ['26', 0]  # guidance output straight to the guider
        for node in ('39', '40', '41'):
            del g[node]
    else:
        g['6']['inputs']['text'] = g['82']['inputs']['string_a'].strip().rstrip(',').strip()
        for node in ('80', '81', '82'):
            del g[node]
    return g


def cmd_jobs(variant, dataset):
    from PIL import Image
    WIN_DIR.mkdir(parents=True, exist_ok=True)
    cell = CELLS / dataset / 'generative_no_lora_2to1'
    manifest = json.loads((cell / 'lineage_manifest.json').read_text())
    jobs, checked = [], {}
    for rec in manifest['records']:
        if rec['role'] != 'synthetic':
            continue
        graph = json.loads(Image.open(cell / rec['path']).info['prompt'])
        # The loop loader addresses the reference by position: verify name and bytes against the cell.
        directory = graph['78']['inputs']['directory']
        local = Path('/mnt/' + directory[0].lower() + directory[2:].replace('\\', '/'))
        files = sorted(f for f in os.listdir(local) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')))
        reference = local / files[graph['87']['inputs']['a'] // graph['87']['inputs']['b']]
        if reference.name != Path(rec['source_path']).name:
            raise ValueError(f'Reference order changed: {reference} vs {rec["source_path"]}')
        if reference not in checked:
            checked[reference] = sha(reference) == sha(cell / rec['source_path'])
        if not checked[reference]:
            raise ValueError(f'Reference bytes changed: {reference}')
        key = hashlib.sha256(rec['generation_id'].encode()).hexdigest()[:16]
        g = graph_for(variant, graph)
        g['88']['inputs']['filename_prefix'] = f'{variant}_{dataset}_{key}'
        jobs.append({'job_id': key, 'paired_generation_id': rec['generation_id'], 'source_id': rec['source_id'],
                     'class_name': rec['class_name'], 'variant': variant, 'graph': g})
    (WIN_DIR / f'jobs_{variant}_{dataset}.json').write_text(json.dumps(jobs))
    print(variant, dataset, len(jobs), 'jobs;', len(checked), 'references verified')


def cmd_cells(variant, dataset):
    src = CELLS / dataset / 'generative_no_lora_2to1'
    dst = CELLS / dataset / f'generative_{variant}_2to1'
    jobs = {j['paired_generation_id']: j for j in json.loads((WIN_DIR / f'jobs_{variant}_{dataset}.json').read_text())}
    state = json.loads((WIN_DIR / f'state_{variant}_{dataset}.json').read_text())
    manifest = json.loads((src / 'lineage_manifest.json').read_text())
    if (dst / 'lineage_manifest.json').exists():
        print(variant, dataset, 'cell already built')
        return
    records, runs, sidecar, moved = [], [], [], []
    paired_runs = {r['generation_id']: r for r in manifest['generation_runs']}
    for rec in manifest['records']:
        out = dict(rec)
        (dst / rec['path']).parent.mkdir(parents=True, exist_ok=True)
        if rec['role'] == 'real':
            if not (dst / rec['path']).exists():
                os.link(src / rec['path'], dst / rec['path'])
        else:
            job = jobs[rec['generation_id']]
            name = f"{variant}_{job['job_id']}.png"
            path = f"{Path(rec['path']).parent}/{name}"
            image = COMFY_OUTPUT / state[job['job_id']]
            if not (dst / path).exists():
                shutil.copy2(image, dst / path)
            gid = 'generation:sha256:' + sha(dst / path)
            if image.exists():
                if sha(image) != gid.split(':')[-1]:
                    raise ValueError(f'Copy mismatch: {image}')
                moved.append(image)
            out.update(path=path, generation_id=gid)
            intent = {'ablation': VARIANTS[variant], 'paired_generation_id': rec['generation_id'],
                      'graph_sha256': hashlib.sha256(json.dumps(job['graph'], sort_keys=True).encode()).hexdigest()}
            run = dict(paired_runs[rec['generation_id']])
            run.update(generation_id=gid, pool_ratio='2:1',
                       pool_id='generation-pool:sha256:' + hashlib.sha256(f'{variant}:{dataset}'.encode()).hexdigest(),
                       generation_slot_id=run['generation_slot_id'] + ':' + variant,
                       generation_intent_sha256=hashlib.sha256(json.dumps(intent, sort_keys=True).encode()).hexdigest(),
                       workflow_sha256=sha(WIN_DIR / 'gen_components.py'),
                       entrypoint_sha256=sha(WIN_DIR / 'gen_components.py'), imported_core_sha256=None)
            runs.append(run)
            sidecar.append({'generation_id': gid, **intent, 'comfy_output': state[job['job_id']]})
        records.append(out)
    manifest.update(records=records, generation_runs=runs,
                    parent_manifest_sha256=sha(src / 'lineage_manifest.json'),
                    dataset_build_fingerprint=hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest())
    manifest['dataset_condition'] = dict(manifest['dataset_condition'], cell_id=f'generative_{variant}_2to1')
    (dst / 'ablation_generation.json').write_text(json.dumps(sidecar, indent=1))
    (dst / 'lineage_manifest.json').write_text(json.dumps(manifest, indent=1))
    for image in moved:  # verified copies exist in the cell: free the ComfyUI output volume
        image.unlink()
    print(variant, dataset, 'cell', dst, sum(r['role'] == 'synthetic' for r in records), 'synthetic')


def control(variant, dataset):
    return CONTROL / f'{variant}_{dataset}'


def cmd_plan(variant, dataset):
    from experiment_protocol import dependency_versions
    from lineage_cv import (attach_manifest_to_inventory, build_lineage_plan,
                            collect_dataset_inventory, load_lineage_manifest)
    import efficientnetv2b0_kfold_runner as legacy
    from variant_protocol import VARIANT_SPECS_BY_NAME
    path = control(variant, dataset) / 'plan.json'
    if path.exists():
        print('plan exists', path)
        return
    source_path = '/home/guga/publication_v4_plan/selection_plan_v4.json'
    source = json.loads(Path(source_path).read_text())
    head = {'architecture': 'Variant_A', 'generalist': 'Variant_G'}[dataset]
    entry = next(d for d in source['datasets'] if d['dataset_id'] == dataset)
    cells = {Path(c['dataset_root']).name: c for c in entry['cells']}
    root = CELLS / dataset / f'generative_{variant}_2to1'
    records, runs, metadata = load_lineage_manifest(root / 'lineage_manifest.json', root)
    records = attach_manifest_to_inventory(collect_dataset_inventory(root), records)
    classes = sorted(records[records.split == 'train'].class_name.unique())
    records = legacy.add_classification_columns(records, {n: i for i, n in enumerate(classes)})
    lineage = build_lineage_plan(records, runs, n_splits=5, seed=42, manifest_metadata=metadata,
                                 check_real_hashes=True)
    jobs = []
    for strategy, paired in (('generative', 'generative_no_lora_2to1'), ('combined', 'combined_no_lora_2to1')):
        ref = cells[paired]
        spec = VARIANT_SPECS_BY_NAME[head]
        identity = f'ablation__{dataset}__{strategy}_{variant}_2to1__{head}__seed42'
        jobs.append({'id': identity, 'group': f'ablation_{variant}', 'label': f'{strategy}_{variant}_2to1',
                     'dataset': dataset, 'cell_id': f'{dataset}__generative_{variant}_2to1',
                     'dataset_root': str(root), 'class_count': entry['class_count'],
                     'head': head, 'dense_units': spec['dense_units'], 'dropout_rate': spec['dropout_rate'],
                     'expected_config': dict(ref['expected_config'], lineage_manifest_path=str(root / 'lineage_manifest.json')),
                     'factors': {}, 'real_source_counts': entry['expected_real_source_counts_by_split_class'],
                     'reference_artifact': ref['artifacts_by_head'][head], 'reference_hashes': {},
                     'manifest_sha256': sha(root / 'lineage_manifest.json'),
                     'lineage_fingerprint': lineage.fingerprint, 'policy': 'native', 'repeat': 1,
                     'imagenet_weights': False, 'training_seed': 42, 'split_seed': 42, 'fold_count': 5,
                     'paired_cell': paired, 'output_dir': str(OUTPUT / identity), 'physical_volume': '/mnt/a'})
    selection = '/home/guga/publication_v4_plan/global_head_selection_v4.json'
    plan = {'phase': 'mtap_revision_r2', 'study': f'ablation_{VARIANTS[variant]}_2to1', 'test_evaluation': False,
            'source_plan_path': source_path, 'source_plan_sha256': sha(source_path),
            'selection_path': selection, 'selection_sha256': sha(selection),
            'code_hashes': {n: sha(ROOT / n) for n in CODE}, 'dependencies': dependency_versions(), 'jobs': jobs}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=1))
    print('plan', path, [j['id'] for j in jobs])


def cmd_run(variant, dataset):
    from scripts.run_publication_jobs import tensorflow_gpu_environment
    from revision_protocol import completed_fold
    plan_path = control(variant, dataset) / 'plan.json'
    plan = json.loads(plan_path.read_text())
    logs = plan_path.parent / 'logs'
    logs.mkdir(exist_ok=True)
    OUTPUT.mkdir(exist_ok=True)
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
    print('[ablation] completed', variant, dataset, flush=True)


if __name__ == '__main__':
    command, variant, dataset = sys.argv[1:4]
    assert variant in VARIANTS and dataset in ('architecture', 'generalist')
    {'jobs': cmd_jobs, 'cells': cmd_cells, 'plan': cmd_plan, 'run': cmd_run}[command](variant, dataset)
