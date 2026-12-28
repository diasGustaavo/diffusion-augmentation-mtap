"""Stronger architecture label-fidelity judge (Reviewers #1, #2, #3).

Judge: the five-fold ensemble of the ImageNet-initialised EfficientNetV2-B0 trained on real
architecture images only (revision job pretrained__architecture__real_only_imagenet, seed 42;
86-88% test accuracy). It never saw generated images. It classifies every image of the two complete
10:1 generated pools and the real test images. Writes label_fidelity_strong.json.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
sys.path.insert(0, '/home/guga/diffusion-augmentation-mtap')
import numpy as np
import pandas as pd
import tensorflow as tf

import efficientnetv2b0_kfold_runner as legacy
import revision_protocol as protocol
from backbone_pilot import load_weights
from revision_training import load_records

tf.config.threading.set_intra_op_parallelism_threads(4)
HERE = Path(__file__).parent
plan = json.loads((protocol.CONTROL / 'plan.json').read_text())
job = next(j for j in plan['jobs'] if j['id'] == 'pretrained__architecture__real_only_imagenet__Variant_A__seed42')
records, _, classes = load_records(job)
index = {c: i for i, c in enumerate(classes)}
config = protocol.make_config(job, Path(job['output_dir']))
models = []
for fold in range(1, 6):
    folder = Path(job['output_dir']) / f'fold_{fold}'
    state = json.loads((folder / 'state.json').read_text())
    model = legacy.build_model(config, len(classes))
    load_weights(model, folder / 'best_weights.h5', state['fingerprint'])
    models.append(model)


def judge(frame):
    probs = np.zeros((len(frame), len(classes)))
    for start in range(0, len(frame), 256):
        chunk = frame.iloc[start:start + 256]
        x, _ = legacy.load_images_to_numpy(chunk, 224)
        probs[start:start + len(chunk)] = np.mean([m.predict(x.astype(np.float32), batch_size=32, verbose=0)
                                                   for m in models], axis=0)
    labels = frame.class_name.map(index).to_numpy()
    pred = probs.argmax(1)
    return {'n': int(len(frame)), 'agreement': float((pred == labels).mean()),
            'mean_true_class_prob': float(probs[np.arange(len(frame)), labels].mean()),
            'per_class_agreement': {c: float((pred[labels == i] == i).mean()) for c, i in index.items()}}


out = {'judge': job['id'], 'test_real': judge(records[records.split == 'test'].reset_index(drop=True))}
for cell in ('generative_lora_10to1', 'generative_no_lora_10to1'):
    root = Path(f'/home/guga/publication_v4_cells/architecture/{cell}')
    m = json.loads((root / 'lineage_manifest.json').read_text())
    frame = pd.DataFrame([{'path': str(root / r['path']), 'class_name': r['class_name'], 'split': 'train'}
                          for r in m['records'] if r['role'] == 'synthetic'])
    frame = legacy.add_classification_columns(frame, index)
    out[cell] = judge(frame)
    print(cell, round(out[cell]['agreement'], 4), flush=True)
(HERE / 'label_fidelity_strong.json').write_text(json.dumps(out, indent=1))
print('test_real', round(out['test_real']['agreement'], 4))
