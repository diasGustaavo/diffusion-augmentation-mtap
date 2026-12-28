"""P0 (g): cross-split near-duplicate / same-scene audit of the REAL images (R3 #8, R1).

Two signals per pair of real images in different splits:
  dhash  - 64-bit difference hash Hamming distance (exact/near-exact duplicates, <= 6)
  embed  - cosine similarity of ImageNet EfficientNetV2-B0 pooled features (same building /
           scene from another viewpoint is a candidate when very high; needs human review).
Writes near_duplicates.json and a review sheet of the top cross-split pairs per dataset.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import tensorflow as tf
from PIL import Image

sys.path.insert(0, '/home/guga/diffusion-augmentation-mtap')
from lineage_cv import load_lineage_manifest

tf.config.threading.set_intra_op_parallelism_threads(2)
HERE = Path(__file__).parent
PLAN = Path('/home/guga/publication_v4_plan/selection_plan_v4.json')
TOP = 40


def dhash(path):
    g = np.asarray(Image.open(path).convert('L').resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return np.packbits(bits)


model = tf.keras.applications.EfficientNetV2B0(include_top=False, weights='imagenet', pooling='avg')
report = {}
for dataset in json.loads(PLAN.read_text())['datasets']:
    name = dataset['dataset_id']
    cell = next(c for c in dataset['cells'] if Path(c['dataset_root']).name == 'real_only')
    root = Path(cell['dataset_root'])
    records, _, _ = load_lineage_manifest(root / 'lineage_manifest.json', root)
    real = records[records.role == 'real'].reset_index(drop=True)
    paths = real.path.astype(str).tolist()
    hashes = np.stack([dhash(p) for p in paths])
    bits = np.unpackbits(hashes, axis=1).astype(np.int8)
    hamming = (bits[:, None, :] != bits[None, :, :]).sum(-1)
    feats = []
    for start in range(0, len(paths), 32):
        arr = np.stack([np.asarray(Image.open(p).convert('RGB').resize((224, 224)), dtype=np.float32)
                        for p in paths[start:start + 32]])
        feats.append(model(arr, training=False).numpy())
    feats = np.concatenate(feats)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    cosine = feats @ feats.T
    split = real.split.to_numpy()
    cross = split[:, None] != split[None, :]
    upper = np.triu(np.ones_like(cross), 1).astype(bool)
    mask = cross & upper
    near = np.argwhere(mask & (hamming <= 6))
    order = np.argsort(-cosine[mask])[:TOP]
    pairs = np.argwhere(mask)[order]
    same_class = real.class_name.to_numpy()
    report[name] = {
        'real_images': len(paths),
        'cross_split_pairs': int(mask.sum()),
        'dhash_near_duplicates_le6': [{'a': paths[i], 'b': paths[j], 'hamming': int(hamming[i, j]),
                                       'splits': [split[i], split[j]]} for i, j in near],
        'cosine_quantiles_cross_split': {q: float(np.quantile(cosine[mask], q)) for q in (0.5, 0.99, 0.999)},
        'top_cosine_cross_split': [{'a': paths[i], 'b': paths[j], 'cosine': float(cosine[i, j]),
                                    'splits': [split[i], split[j]],
                                    'same_class': bool(same_class[i] == same_class[j])} for i, j in pairs]}
    print(name, len(near), 'dhash<=6;', 'top cosine', round(float(cosine[mask].max()), 3), flush=True)
    # Review sheet: top pairs side by side (internal review only; not for publication).
    tiles = []
    for i, j in pairs[:24]:
        a = Image.open(paths[i]).convert('RGB').resize((160, 160))
        b = Image.open(paths[j]).convert('RGB').resize((160, 160))
        tile = Image.new('RGB', (330, 160), 'white')
        tile.paste(a, (0, 0))
        tile.paste(b, (170, 0))
        tiles.append(tile)
    sheet = Image.new('RGB', (330 * 4, 170 * 6), 'white')
    for k, tile in enumerate(tiles):
        sheet.paste(tile, ((k % 4) * 330, (k // 4) * 170))
    sheet.save(HERE / f'near_duplicates_review_{name}.jpg', quality=80)

(HERE / 'near_duplicates.json').write_text(json.dumps(report, indent=1))
