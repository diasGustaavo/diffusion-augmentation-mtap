"""P0 (f): corruption robustness and out-of-distribution detection (R1 robustness comment).

Models: frozen v4 five-fold ensembles (heads A/G, seed 42) for real-only and the 10:1
traditional, generative and combined conditions. CPU only.
  Corruptions of the real test images (one moderate severity each): Gaussian blur,
  Gaussian noise, JPEG compression, darkening, contrast reduction.
  OOD: maximum-softmax-probability AUROC, in-distribution test vs the other dataset's
  test images (architecture <-> ImageNet subset).
Output: robustness_ood.csv.
"""
import io
import json
import os
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import tensorflow as tf
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import roc_auc_score

tf.config.threading.set_intra_op_parallelism_threads(2)
HERE = Path(__file__).parent
PLAN = Path('/home/guga/publication_v4_plan/selection_plan_v4.json')
HEADS = {'architecture': 'Variant_A', 'generalist': 'Variant_G'}
CONDITIONS = ('real_only', 'traditional_10to1', 'generative_lora_10to1', 'generative_no_lora_10to1',
              'combined_lora_10to1', 'combined_no_lora_10to1')
RNG = np.random.default_rng(42)


def corrupt(img, kind):
    if kind == 'clean':
        return img
    if kind == 'blur':
        return img.filter(ImageFilter.GaussianBlur(2))
    if kind == 'noise':
        arr = np.asarray(img, dtype=np.float32) + RNG.normal(0, 20, (224, 224, 3))
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if kind == 'jpeg':
        buf = io.BytesIO()
        img.save(buf, 'JPEG', quality=15)
        return Image.open(io.BytesIO(buf.getvalue())).convert('RGB')
    if kind == 'dark':
        return ImageEnhance.Brightness(img).enhance(0.5)
    if kind == 'contrast':
        return ImageEnhance.Contrast(img).enhance(0.4)
    raise ValueError(kind)


def load(paths, kind):
    return np.stack([np.asarray(corrupt(Image.open(p).convert('RGB').resize((224, 224), Image.Resampling.BILINEAR),
                                        kind), dtype=np.float32) for p in paths])


plan = json.loads(PLAN.read_text())
tests = {}
for dataset in plan['datasets']:
    cell = next(c for c in dataset['cells'] if Path(c['dataset_root']).name == 'real_only')
    with np.load(Path(cell['artifacts_by_head'][HEADS[dataset['dataset_id']]]).parent / 'predictions_test.npz') as z:
        tests[dataset['dataset_id']] = (z['paths'].tolist(), z['y_true'])

rows = []
kinds = ('clean', 'blur', 'noise', 'jpeg', 'dark', 'contrast')
for dataset in plan['datasets']:
    name = dataset['dataset_id']
    other = 'generalist' if name == 'architecture' else 'architecture'
    paths, labels = tests[name]
    inputs = {k: load(paths, k) for k in kinds}
    ood = load(tests[other][0], 'clean')
    for cell in dataset['cells']:
        condition = Path(cell['dataset_root']).name
        if condition not in CONDITIONS:
            continue
        folder = Path(cell['artifacts_by_head'][HEADS[name]]).parent
        models = [tf.keras.models.load_model(folder / f'fold_{k}' / 'best_model.keras', compile=False)
                  for k in range(1, 6)]
        predict = lambda x: np.mean([np.concatenate([m(x[i:i + 32], training=False).numpy()
                                                     for i in range(0, len(x), 32)]) for m in models], axis=0)
        row = {'dataset': name, 'condition': condition}
        clean = None
        for kind in kinds:
            prob = predict(inputs[kind])
            row[f'acc_{kind}'] = float((prob.argmax(1) == labels).mean())
            if kind == 'clean':
                clean = prob
        row['acc_corrupt_mean'] = float(np.mean([row[f'acc_{k}'] for k in kinds[1:]]))
        ood_prob = predict(ood)
        score = np.concatenate([clean.max(1), ood_prob.max(1)])
        target = np.concatenate([np.ones(len(clean)), np.zeros(len(ood_prob))])
        row['ood_auroc_msp'] = float(roc_auc_score(target, score))
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

with (HERE / 'robustness_ood.csv').open('w') as handle:
    handle.write(','.join(rows[0]) + '\n')
    for row in rows:
        handle.write(','.join(str(round(v, 4)) if isinstance(v, float) else v for v in row.values()) + '\n')
