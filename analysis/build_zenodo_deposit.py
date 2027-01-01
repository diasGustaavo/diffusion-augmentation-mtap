"""Build the Zenodo deposit of the MTAP R2 revision.

Usage: python build.py <output_dir>
Contents: synthetic images only (no real photographs), lineage manifests of every condition, per-file
SHA-256 list, ImageNet-subset split list, per-condition counts, per-image test predictions, analysis
outputs, ComfyUI API graphs, adapter configurations and weights. Resumable (existing pool archives are
kept). Reads with POSIX_FADV_DONTNEED so the page cache stays small while other jobs run.
"""
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
CELLS = Path('/home/guga/publication_v4_cells')
REPO = Path('/home/guga/diffusion-augmentation-mtap')
ANALYSIS = Path('/home/guga/dissertacao-mestrado/mtap_revision/analysis')
POOLS = ['generative_lora_10to1', 'generative_no_lora_10to1', 'generative_promptonly_2to1',
         'generative_captiononly_2to1', 'generative_refonly_2to1']
DATASETS = ('architecture', 'generalist')


def read(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        data = b''.join(iter(lambda: os.read(fd, 1 << 20), b''))
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return data


def sanitize(text):
    text = re.sub(r'/mnt/[a-z]/Users/[^/"\\]+', '<USER_HOME>', text)
    text = re.sub(r'[A-Z]:\\\\Users\\\\[^\\"]+', '<USER_HOME>', text)
    text = text.replace('/home/guga', '<HOME>')
    return re.sub(r'/mnt/([a-z])/', r'<DRIVE_\1>/', text)


meta = OUT / 'metadata'
meta.mkdir(exist_ok=True)
man = OUT / 'manifests'
man.mkdir(exist_ok=True)
HEADER = ['dataset', 'pool', 'path', 'role', 'class', 'split', 'sha256']

# 1. Synthetic pools (one stored archive per pool) and per-file hashes of every pool record.
hash_rows = []
for ds in DATASETS:
    for pool in POOLS:
        root = CELLS / ds / pool
        if not (root / 'lineage_manifest.json').exists():
            continue
        target = OUT / f'synthetic_{ds}__{pool}.zip'
        listing = meta / f'sha256_{ds}__{pool}.csv'
        if target.exists() and listing.exists():
            hash_rows += list(csv.reader(listing.open()))[1:]
            continue
        manifest = json.loads((root / 'lineage_manifest.json').read_text())
        rows = []
        with zipfile.ZipFile(str(target) + '.part', 'w', zipfile.ZIP_STORED) as archive:
            for record in manifest['records']:
                data = read(root / record['path'])
                rows.append([ds, pool, record['path'], record['role'], record['class_name'], record['split'],
                             hashlib.sha256(data).hexdigest()])
                if record['role'] == 'synthetic':
                    archive.writestr(zipfile.ZipInfo(record['path'], date_time=(2026, 12, 29, 0, 0, 0)), data)
        os.replace(str(target) + '.part', target)
        with listing.open('w', newline='') as handle:
            csv.writer(handle).writerows([HEADER] + rows)
        hash_rows += rows
        print(ds, pool, sum(r[3] == 'synthetic' for r in rows), 'synthetic images', flush=True)
with (meta / 'files_sha256.csv').open('w', newline='') as handle:
    csv.writer(handle).writerows([HEADER] + hash_rows)
# Per-pool listings (metadata/sha256_<dataset>__<pool>.csv) are kept: they make the build resumable.

# 2. Manifests of every condition (paths made relative), original hashes, and per-condition counts.
originals, summary = [], []
for ds in DATASETS:
    for cell in sorted(p.name for p in (CELLS / ds).iterdir() if (p / 'lineage_manifest.json').exists()):
        text = (CELLS / ds / cell / 'lineage_manifest.json').read_text()
        originals.append([ds, cell, hashlib.sha256(text.encode()).hexdigest()])
        (man / f'{ds}__{cell}__lineage_manifest.json').write_text(sanitize(text))
        counts = {}
        for record in json.loads(text)['records']:
            entry = counts.setdefault((record['class_name'], record['split']), {'real': 0, 'synthetic': 0, 'traditional': 0})
            entry[record['role']] += 1
        for (name, split), c in sorted(counts.items()):
            ratio = f"{(c['synthetic'] + c['traditional']) / c['real']:g}:1" if split == 'train' and c['real'] else ''
            summary.append([ds, cell, name, split, c['real'], c['synthetic'], c['traditional'], ratio])
with (man / 'original_manifest_sha256.csv').open('w', newline='') as handle:
    csv.writer(handle).writerows([['dataset', 'condition', 'sha256_before_path_rewriting']] + originals)
with (meta / 'condition_summary.csv').open('w', newline='') as handle:
    csv.writer(handle).writerows([['dataset', 'condition', 'class', 'split', 'n_real', 'n_synthetic', 'n_traditional',
                                   'added_to_real_ratio']] + summary)
with (meta / 'imagenet_subset_split.csv').open('w', newline='') as handle:
    records = json.loads((CELLS / 'generalist' / 'real_only' / 'lineage_manifest.json').read_text())['records']
    csv.writer(handle).writerows([['class', 'ilsvrc2012_validation_file', 'split']] + [
        [r['class_name'], Path(r['path']).name, r['split']] for r in sorted(records, key=lambda r: r['path'])])

# 3. Per-image test predictions of every campaign.
pred = OUT / 'predictions'
pred.mkdir(exist_ok=True)
V4 = Path('/home/guga/publication_v4_checkpoints/dissertation-corrected-v4')
index = [['campaign', 'file']]
with zipfile.ZipFile(pred / 'test_predictions.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    for f in sorted(V4.glob('*/*/*/predictions_test.npz')):
        name = 'primary_seed42/' + str(f.relative_to(V4))
        archive.write(f, name)
        index.append(['primary_seed42', name])
    roots = [('seeds_43_44', '/home/guga/seed_robustness_20261009/test_inference'),
             ('controls_and_baselines', '/home/guga/revision_mtap_20261207/test_inference'),
             ('controls_and_baselines_seeds_43_44', '/home/guga/revision_mtap_ext_20261218/test_inference'),
             ('ablation_promptonly', '/home/guga/revision_ablation_promptonly/test_inference')]
    roots += [(f'ablation_{p.name}', str(p / 'test_inference'))
              for p in sorted(Path('/home/guga/revision_ablation_components').glob('*')) if (p / 'test_inference').exists()]
    for campaign, root in roots:
        for f in sorted(Path(root).rglob('*')):
            if f.suffix in ('.npz', '.json'):
                name = f'{campaign}/' + str(f.relative_to(root))
                archive.write(f, name)
                index.append([campaign, name])
with (pred / 'index.csv').open('w', newline='') as handle:
    csv.writer(handle).writerows(index)

# 4. Analysis outputs (tables only: no images, no feature caches, no real-image similarity sheets).
analyses = OUT / 'analyses'
analyses.mkdir(exist_ok=True)
for f in ANALYSIS.iterdir():
    if f.suffix in ('.csv', '.json') and not f.name.startswith('building_candidates'):
        (analyses / f.name).write_text(sanitize(f.read_text()))

# 5. Generation materials: API graphs, adapter configurations and the adapter weights actually used.
shutil.copytree(REPO / 'generation' / 'workflows', OUT / 'workflows', dirs_exist_ok=True)
adapters = OUT / 'adapters'
adapters.mkdir(exist_ok=True)
shutil.copytree(REPO / 'generation' / 'lora_configs', adapters / 'configs', dirs_exist_ok=True)
rows = [['dataset', 'class', 'file', 'sha256']]
for ds in DATASETS:
    manifest = json.loads((CELLS / ds / 'generative_lora_10to1' / 'lineage_manifest.json').read_text())
    for adapter in manifest['adapters']:
        source = Path(adapter['checkpoint_path'])
        if not source.exists():
            source = Path(str(source).replace('/mnt/a/AI_Moved/ai-toolkit', '/mnt/c/Users/ghmd1/Documents/ai-toolkit'))
        name = re.sub(r'[^A-Za-z0-9]+', '_', adapter['class_name']).strip('_')
        target = adapters / f'{ds}__{name}.safetensors'
        if not target.exists():
            target.write_bytes(read(source))
        digest = hashlib.sha256(read(target)).hexdigest()
        assert digest == adapter['checkpoint_sha256'], target
        rows.append([ds, adapter['class_name'], target.name, digest])
with (adapters / 'adapters_sha256.csv').open('w', newline='') as handle:
    csv.writer(handle).writerows(rows)
print('done', flush=True)
