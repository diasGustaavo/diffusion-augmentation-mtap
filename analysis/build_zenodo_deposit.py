"""Build the Zenodo R2 deposit: synthetic images only (no real photographs), manifests, predictions, analyses."""
import json, shutil, zipfile
from pathlib import Path
import sys
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else '/home/guga/zenodo_r2/deposit')  # stage on a drive with space; OUT.mkdir(exist_ok=True)
CELLS = Path('/home/guga/publication_v4_cells')
pools = [('architecture', 'generative_lora_10to1'), ('architecture', 'generative_no_lora_10to1'),
         ('generalist', 'generative_lora_10to1'), ('generalist', 'generative_no_lora_10to1'),
         ('architecture', 'generative_promptonly_2to1'), ('generalist', 'generative_promptonly_2to1')]
man = OUT / 'manifests'; man.mkdir(exist_ok=True)
for ds, pool in pools:
    root = CELLS / ds / pool
    m = json.loads((root / 'lineage_manifest.json').read_text())
    shutil.copy(root / 'lineage_manifest.json', man / f'{ds}__{pool}__lineage_manifest.json')
    synth = [r['path'] for r in m['records'] if r['role'] != 'real']
    target = OUT / f'synthetic_{ds}__{pool}.zip'
    if target.exists():
        continue
    with zipfile.ZipFile(str(target) + '.part', 'w', zipfile.ZIP_STORED) as z:
        for p in synth:
            z.write(root / p, p)
    Path(str(target) + '.part').rename(target)
    print(ds, pool, len(synth), flush=True)
# Frozen test predictions of every campaign (no images).
pred = OUT / 'predictions'; pred.mkdir(exist_ok=True)
V4 = Path('/home/guga/publication_v4_checkpoints/dissertation-corrected-v4')
with zipfile.ZipFile(pred / 'test_predictions.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in V4.rglob('predictions_test.npz'):
        z.write(f, 'v4_primary/' + str(f.relative_to(V4)))
    for name, root in (('seeds_43_44', '/home/guga/seed_robustness_20261009/test_inference'),
                       ('revision', '/home/guga/revision_mtap_20261207/test_inference'),
                       ('revision_extension', '/home/guga/revision_mtap_ext_20261218/test_inference'),
                       ('ablation_promptonly', '/home/guga/revision_ablation_promptonly/test_inference')):
        for f in Path(root).rglob('*'):
            if f.suffix in ('.npz', '.json'):
                z.write(f, f'{name}/' + str(f.relative_to(root)))
# Analysis outputs (tables only; no images or real-image features).
an = OUT / 'analyses'; an.mkdir(exist_ok=True)
A = Path('/home/guga/dissertacao-mestrado/mtap_revision/analysis')
for f in A.iterdir():
    if f.suffix in ('.csv', '.json') and not f.name.startswith('building_candidates'):
        shutil.copy(f, an / f.name)

# Class adapter weights actually used (paths and hashes from the manifests).
import hashlib
ad = OUT / 'adapters'; ad.mkdir(exist_ok=True)
for ds in ('architecture', 'generalist'):
    m = json.loads((CELLS / ds / 'generative_lora_10to1' / 'lineage_manifest.json').read_text())
    for a in m['adapters']:
        src = Path(a['checkpoint_path'])
        if not src.exists():
            src = Path(str(src).replace('/mnt/a/AI_Moved/ai-toolkit', '/mnt/c/Users/ghmd1/Documents/ai-toolkit'))
        dst = ad / (f"{ds}__{a['class_name']}".replace(' - ', '_').replace(' ', '_') + '.safetensors')
        if not dst.exists():
            shutil.copy(src, dst)
        assert hashlib.sha256(dst.read_bytes()).hexdigest() == a['checkpoint_sha256'], dst
print('done')

# --- Added for the R2 deposit: per-file hashes, ImageNet split list, condition summary, relative paths,
# workflows and adapter configurations. CPU only.
import csv, glob, re
meta = OUT / 'metadata'; meta.mkdir(exist_ok=True)
with open(meta / 'files_sha256.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['dataset', 'condition', 'path', 'role', 'class', 'split', 'sha256'])
    for ds, pool in pools:
        root = CELLS / ds / pool
        m = json.loads((root / 'lineage_manifest.json').read_text())
        for r in m['records']:
            w.writerow([ds, pool, r['path'], r['role'], r['class_name'], r['split'],
                        hashlib.sha256((root / r['path']).read_bytes()).hexdigest()])
with open(meta / 'imagenet_subset_split.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['class', 'ilsvrc2012_val_file', 'split'])
    m = json.loads((CELLS / 'generalist' / 'real_only' / 'lineage_manifest.json').read_text())
    for r in sorted(m['records'], key=lambda r: r['path']):
        w.writerow([r['class_name'], Path(r['path']).name, r['split']])
with open(meta / 'condition_summary.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['dataset', 'condition', 'class', 'split', 'n_real', 'n_synthetic', 'n_traditional'])
    for ds in ('architecture', 'generalist'):
        for cell in sorted(p.name for p in (CELLS / ds).iterdir() if (p / 'lineage_manifest.json').exists()):
            m = json.loads((CELLS / ds / cell / 'lineage_manifest.json').read_text())
            counts = {}
            for r in m['records']:
                k = (r['class_name'], r['split']); c = counts.setdefault(k, {'real': 0, 'synthetic': 0, 'traditional': 0})
                c[r['role'] if r['role'] in c else 'traditional'] += 1
            for (cl, sp), c in sorted(counts.items()):
                w.writerow([ds, cell, cl, sp, c['real'], c['synthetic'], c['traditional']])
            shutil.copy(CELLS / ds / cell / 'lineage_manifest.json', man / f'{ds}__{cell}__lineage_manifest.json')
for f in man.glob('*.json'):  # absolute local paths -> relative placeholders
    t = f.read_text()
    t = re.sub(r'/home/guga/publication_v4_cells/', '<CELLS>/', t)
    t = re.sub(r'/(?:mnt/[a-z]|home/guga)/[^"]*?/(?=[^/"]+\.safetensors)', '<ADAPTERS>/', t)
    f.write_text(t)
REPO = Path('/home/guga/diffusion-augmentation-mtap/generation')
shutil.copytree(REPO / 'workflows', OUT / 'workflows', dirs_exist_ok=True)
shutil.copytree(REPO / 'lora_configs', OUT / 'adapters' / 'configs', dirs_exist_ok=True)
print('metadata done')
