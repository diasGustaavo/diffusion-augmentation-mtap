"""P0 (d): label fidelity of the generated pools, judged by classifiers that never saw them.

Judges
  scratch_real_only : the five fold models of the real-only cell (heads A/G, seed 42),
                      averaged; trained on real outer-training images only.
  imagenet_inception: ImageNet-trained Inception-V3 (generalist only; the ten classes are
                      ImageNet classes, so the intended class index is known).
Pools: complete 10:1 synthetic pools with and without LoRA; the real test split is the
reference. CPU only, low priority, streamed in batches. Output: label_fidelity.csv/.json.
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
tf.config.threading.set_inter_op_parallelism_threads(1)
PLAN = Path('/home/guga/publication_v4_plan/selection_plan_v4.json')
HEADS = {'architecture': 'Variant_A', 'generalist': 'Variant_G'}
HERE = Path(__file__).parent
BATCH = 32


def batches(paths, size):
    for start in range(0, len(paths), BATCH):
        chunk = paths[start:start + BATCH]
        arr = np.stack([np.asarray(Image.open(p).convert('RGB').resize((size, size), Image.Resampling.BILINEAR),
                                   dtype=np.float32) for p in chunk])
        yield arr


def predict(models, paths, size, preprocess):
    out = []
    for arr in batches(paths, size):
        x = preprocess(arr)
        out.append(np.mean([m(x, training=False).numpy() for m in models], axis=0))
    return np.concatenate(out)


def summarise(prob, labels, class_names, extra=None):
    pred = prob.argmax(1)
    row = {'n': int(len(labels)), 'agreement': float((pred == labels).mean()),
           'mean_true_class_prob': float(prob[np.arange(len(labels)), labels].mean())}
    row['per_class_agreement'] = {class_names[c]: float((pred[labels == c] == c).mean())
                                  for c in range(len(class_names))}
    if extra:
        row.update(extra)
    return row


plan = json.loads(PLAN.read_text())
results = []
for dataset in plan['datasets']:
    name = dataset['dataset_id']
    cells = {Path(c['dataset_root']).name: c for c in dataset['cells']}
    real_dir = Path(cells['real_only']['artifacts_by_head'][HEADS[name]]).parent
    models = [tf.keras.models.load_model(real_dir / f'fold_{k}' / 'best_model.keras', compile=False)
              for k in range(1, 6)]
    pools = {}
    for cell in ('generative_lora_10to1', 'generative_no_lora_10to1'):
        root = Path(cells[cell]['dataset_root'])
        records, _, _ = load_lineage_manifest(root / 'lineage_manifest.json', root)
        pools[cell] = records[records.role == 'synthetic']
        if 'test_real' not in pools:
            pools['test_real'] = records[(records.role == 'real') & (records.split == 'test')]
    class_names = sorted(pools['test_real'].class_name.unique())
    index = {c: i for i, c in enumerate(class_names)}
    inception = None
    if name == 'generalist':
        inception = tf.keras.applications.InceptionV3(weights='imagenet')
        imagenet_idx = np.array([int(c.split(' - ')[0]) for c in class_names])
    for pool, frame in pools.items():
        paths = frame.path.astype(str).tolist()
        labels = frame.class_name.map(index).to_numpy()
        prob = predict(models, paths, 224, lambda a: tf.keras.applications.efficientnet_v2.preprocess_input(a))
        results.append({'dataset': name, 'pool': pool, 'judge': 'scratch_real_only_5fold',
                        **summarise(prob, labels, class_names)})
        if inception is not None:
            logits = predict([inception], paths, 299, tf.keras.applications.inception_v3.preprocess_input)
            target = imagenet_idx[labels]
            top5 = np.argsort(-logits, axis=1)[:, :5]
            restricted = logits[:, imagenet_idx]
            results.append({'dataset': name, 'pool': pool, 'judge': 'imagenet_inceptionv3',
                            **summarise(restricted / restricted.sum(1, keepdims=True), labels, class_names,
                                        {'top1_1000way': float((logits.argmax(1) == target).mean()),
                                         'top5_1000way': float((top5 == target[:, None]).any(1).mean())})})
        print(results[-1]['dataset'], pool, {k: round(v, 3) for k, v in results[-1].items()
                                             if isinstance(v, float)}, flush=True)

(HERE / 'label_fidelity.json').write_text(json.dumps(results, indent=1))
with (HERE / 'label_fidelity.csv').open('w') as handle:
    handle.write('dataset,pool,judge,n,agreement,mean_true_class_prob,top1_1000way,top5_1000way\n')
    for r in results:
        handle.write(f"{r['dataset']},{r['pool']},{r['judge']},{r['n']},{r['agreement']:.4f},"
                     f"{r['mean_true_class_prob']:.4f},{r.get('top1_1000way', '')},{r.get('top5_1000way', '')}\n")
