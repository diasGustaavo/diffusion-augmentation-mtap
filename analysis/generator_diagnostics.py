"""P0 (e): generation diagnostics requested by R3 #12 and R1 (distribution at 10:1).

Inception-V3 pool features (2,048-d, same preprocessing as the article's FID) for:
real outer-training images, real val+test images (real-vs-real reference), the complete
10:1 synthetic pools with/without LoRA, and the materialised traditional 10:1 pool.
Reported against the real training set:
  FID with a bootstrap CI over equal-size subsamples (n = number of real training images),
  KID (unbiased MMD^2, cubic polynomial kernel, 100 subsets),
  precision/recall (Kynkaanniemi et al., k=3),
  nearest-neighbour memorisation: cosine similarity of each generated image to its own
  reference image vs. to the nearest other real training image.
CPU only; features cached in features_<dataset>.npz.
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
from scipy import linalg

sys.path.insert(0, '/home/guga/diffusion-augmentation-mtap')
from lineage_cv import load_lineage_manifest

tf.config.threading.set_intra_op_parallelism_threads(2)
HERE = Path(__file__).parent
PLAN = Path('/home/guga/publication_v4_plan/selection_plan_v4.json')
RNG = np.random.default_rng(42)
model = None


def features(paths):
    global model
    if model is None:
        model = tf.keras.applications.InceptionV3(include_top=False, weights='imagenet', pooling='avg')
    out = []
    for start in range(0, len(paths), 32):
        # Images differ in size: resize each one (bilinear, antialiased) before batching.
        arr = tf.stack([tf.image.resize(np.asarray(Image.open(p).convert('RGB'), dtype=np.float32), (299, 299),
                                        method='bilinear', antialias=True) for p in paths[start:start + 32]])
        out.append(model(tf.keras.applications.inception_v3.preprocess_input(arr), training=False).numpy())
    return np.concatenate(out).astype(np.float64)


def fid(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean.real))


def kid(a, b, subsets=100, size=None):
    size = size or min(len(a), len(b), 1000)
    d = a.shape[1]
    values = []
    for _ in range(subsets):
        x = a[RNG.choice(len(a), size, replace=False)]
        y = b[RNG.choice(len(b), size, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3
        kyy = (y @ y.T / d + 1) ** 3
        kxy = (x @ y.T / d + 1) ** 3
        m = size
        values.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                      - 2 * kxy.mean())
    return float(np.mean(values)), float(np.std(values))


def dist(a, b):
    # Memory-safe Euclidean distances (no n x m x d broadcast).
    sq = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.maximum(sq, 0))


def knn_radius(x, k=3):
    return np.sort(dist(x, x), axis=1)[:, k]


def precision_recall(real, fake, k=3, cap=2500):
    fake = fake[RNG.choice(len(fake), min(cap, len(fake)), replace=False)]
    rr, fr = knn_radius(real, k), knn_radius(fake, k)
    d = dist(fake, real)
    precision = float((d <= rr[None, :]).any(1).mean())
    recall = float((d.T <= fr[None, :]).any(1).mean())
    return precision, recall


report = {}
for dataset in json.loads(PLAN.read_text())['datasets']:
    name = dataset['dataset_id']
    cells = {Path(c['dataset_root']).name: c for c in dataset['cells']}
    cache = HERE / f'features_{name}.npz'
    groups = {}
    for cell, role in (('generative_lora_10to1', 'synthetic'), ('generative_no_lora_10to1', 'synthetic'),
                       ('traditional_10to1', 'traditional')):
        root = Path(cells[cell]['dataset_root'])
        records, _, _ = load_lineage_manifest(root / 'lineage_manifest.json', root)
        groups[cell] = records[records.role == role]
        if 'real_train' not in groups:
            groups['real_train'] = records[(records.role == 'real') & (records.split == 'train')]
            groups['real_heldout'] = records[(records.role == 'real') & (records.split != 'train')]
    if cache.exists():
        feats = dict(np.load(cache))
    else:
        feats = {k: features(v.path.astype(str).tolist()) for k, v in groups.items()}
        np.savez_compressed(cache, **feats)
    real = feats['real_train']
    n = len(real)
    rows = {}
    for key in ('real_heldout', 'traditional_10to1', 'generative_lora_10to1', 'generative_no_lora_10to1'):
        other = feats[key]
        boot = [fid(real, other[RNG.choice(len(other), min(n, len(other)), replace=False)]) for _ in range(20)]
        k_mean, k_sd = kid(real, other)
        precision, recall = precision_recall(real, other)
        rows[key] = {'count': len(other), 'fid_full': fid(real, other),
                     'fid_equal_n_mean': float(np.mean(boot)),
                     'fid_equal_n_ci95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                     'kid_x1000_mean': 1000 * k_mean, 'kid_x1000_sd': 1000 * k_sd,
                     'precision_k3': precision, 'recall_k3': recall}
        if key.startswith('generative'):
            unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
            fr, rr = unit(other), unit(real)
            sim = fr @ rr.T
            # Match by source identifier: file paths differ between condition folders.
            real_paths = groups['real_train'].source_id.astype(str).to_numpy()
            ref = groups[key].source_id.astype(str).to_numpy()
            own = np.array([sim[i, np.where(real_paths == ref[i])[0][0]] if (real_paths == ref[i]).any() else np.nan
                            for i in range(len(ref))])
            masked = sim.copy()
            for i in range(len(ref)):
                masked[i, real_paths == ref[i]] = -1
            rr_sim = rr @ rr.T
            np.fill_diagonal(rr_sim, -1)
            rows[key]['memorisation'] = {
                'cos_to_own_reference_median': float(np.nanmedian(own)),
                'cos_to_nearest_other_real_median': float(np.median(masked.max(1))),
                'real_to_nearest_real_p99': float(np.quantile(rr_sim.max(1), 0.99)),
                'share_above_real_p99_to_own_reference': float(np.nanmean(own > np.quantile(rr_sim.max(1), 0.99)))}
        print(name, key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[key].items()
                          if not isinstance(v, dict)}, flush=True)
    report[name] = {'real_train_count': n, 'comparisons': rows}

(HERE / 'generator_diagnostics.json').write_text(json.dumps(report, indent=1))
