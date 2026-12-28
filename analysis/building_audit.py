"""Same-building / same-scene audit between splits (R3 #8), step 1: candidates + review sheets.

For every real external-validation and test image, find its three most similar real
training images (cosine of ImageNet EfficientNetV2-B0 pooled features). Candidates with
top cosine >= THRESHOLD are written to building_candidates_<dataset>.json and rendered in
numbered review sheets (query | top-1 match), 20 pairs per sheet, for manual labelling.
Internal review material only; the photographs are not for publication.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

sys.path.insert(0, '/home/guga/diffusion-augmentation-mtap')
from lineage_cv import load_lineage_manifest

tf.config.threading.set_intra_op_parallelism_threads(2)
HERE = Path(__file__).parent
SHEETS = HERE / 'building_review'
SHEETS.mkdir(exist_ok=True)
PLAN = Path('/home/guga/publication_v4_plan/selection_plan_v4.json')
THRESHOLD = float(sys.argv[1]) if len(sys.argv) > 1 else 0.70
model = tf.keras.applications.EfficientNetV2B0(include_top=False, weights='imagenet', pooling='avg')


def embed(paths):
    out = []
    for start in range(0, len(paths), 32):
        arr = np.stack([np.asarray(Image.open(p).convert('RGB').resize((224, 224)), dtype=np.float32)
                        for p in paths[start:start + 32]])
        out.append(model(arr, training=False).numpy())
    out = np.concatenate(out)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


for dataset in json.loads(PLAN.read_text())['datasets']:
    name = dataset['dataset_id']
    cell = next(c for c in dataset['cells'] if Path(c['dataset_root']).name == 'real_only')
    root = Path(cell['dataset_root'])
    records, _, _ = load_lineage_manifest(root / 'lineage_manifest.json', root)
    real = records[records.role == 'real'].reset_index(drop=True)
    feats = embed(real.path.astype(str).tolist())
    np.savez_compressed(HERE / f'building_features_{name}.npz', feats=feats,
                        paths=real.path.astype(str).to_numpy(), split=real.split.to_numpy(),
                        source_id=real.source_id.astype(str).to_numpy())
    train = np.where(real.split == 'train')[0]
    candidates = []
    for split in ('test', 'val'):
        queries = np.where(real.split == split)[0]
        sim = feats[queries] @ feats[train].T
        top = np.argsort(-sim, axis=1)[:, :3]
        for qi, q in enumerate(queries):
            best = float(sim[qi, top[qi, 0]])
            if best >= THRESHOLD:
                candidates.append({'query': real.path[q], 'query_source_id': real.source_id[q], 'split': split,
                                   'class': real.class_name[q],
                                   'matches': [{'path': real.path[train[t]], 'cosine': float(sim[qi, t]),
                                                'class': real.class_name[train[t]]} for t in top[qi]]})
    candidates.sort(key=lambda c: (c['split'] != 'test', -c['matches'][0]['cosine']))
    for k, cand in enumerate(candidates):
        cand['id'] = f'{name[:4]}-{k:03d}'
    (HERE / f'building_candidates_{name}.json').write_text(json.dumps(candidates, indent=1))
    for sheet in range(0, len(candidates), 20):
        canvas = Image.new('RGB', (2 * 340, 10 * 185), 'white')
        draw = ImageDraw.Draw(canvas)
        for k, cand in enumerate(candidates[sheet:sheet + 20]):
            x, y = (k % 2) * 340, (k // 2) * 185
            canvas.paste(Image.open(cand['query']).convert('RGB').resize((160, 160)), (x, y + 20))
            canvas.paste(Image.open(cand['matches'][0]['path']).convert('RGB').resize((160, 160)), (x + 165, y + 20))
            draw.text((x + 2, y + 3), f"{cand['id']} {cand['split']} cos={cand['matches'][0]['cosine']:.2f}", fill='black')
        canvas.save(SHEETS / f'{name}_{sheet // 20:02d}.jpg', quality=80)
    n_test = int((real.split == 'test').sum())
    print(name, 'candidates', len(candidates), 'test', sum(c['split'] == 'test' for c in candidates), 'of', n_test,
          'sheets', (len(candidates) + 19) // 20, flush=True)
