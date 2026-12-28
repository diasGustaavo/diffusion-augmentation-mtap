"""P0 (b,c): calibration of the primary test ensembles and single-fold vs ensemble accuracy.

Reads the frozen v4 test predictions (selected heads A/G, seed 42); no inference or training.
Outputs calibration_ensemble.csv next to this script.
"""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

PLAN = Path('/home/guga/publication_v4_plan/selection_plan_v4.json')
HEADS = {'architecture': 'Variant_A', 'generalist': 'Variant_G'}
OUT = Path(__file__).with_name('calibration_ensemble.csv')


def ece(prob, y, bins=15):
    conf, pred = prob.max(1), prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            total += mask.mean() * abs((pred[mask] == y[mask]).mean() - conf[mask].mean())
    return total


def metrics(prob, y):
    onehot = np.eye(prob.shape[1])[y]
    return {'accuracy': float((prob.argmax(1) == y).mean()),
            'macro_f1': float(f1_score(y, prob.argmax(1), average='macro', zero_division=0)),
            'ece': float(ece(prob, y)),
            'brier': float(((prob - onehot) ** 2).sum(1).mean()),
            'nll': float(-np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1)).mean()),
            'mean_confidence': float(prob.max(1).mean())}


rows = []
for dataset in json.loads(PLAN.read_text())['datasets']:
    name = dataset['dataset_id']
    for cell in dataset['cells']:
        artifact = Path(cell['artifacts_by_head'][HEADS[name]]).parent / 'predictions_test.npz'
        with np.load(artifact, allow_pickle=False) as z:
            y, mean, folds = z['y_true'], z['mean_probabilities'], z['fold_probabilities']
        if not np.allclose(folds.mean(0), mean, atol=1e-6):
            raise ValueError(f'Ensemble mismatch: {artifact}')
        ens = metrics(mean, y)
        single = [metrics(p, y) for p in folds]
        acc = np.array([s['accuracy'] for s in single])
        rows.append({'dataset': name, 'condition': Path(cell['dataset_root']).name, 'n': len(y),
                     **{f'ensemble_{k}': round(v, 4) for k, v in ens.items()},
                     'single_acc_mean': round(acc.mean(), 4), 'single_acc_sd': round(acc.std(ddof=1), 4),
                     'single_acc_min': round(acc.min(), 4), 'single_acc_max': round(acc.max(), 4),
                     'single_macro_f1_mean': round(np.mean([s['macro_f1'] for s in single]), 4),
                     'single_ece_mean': round(np.mean([s['ece'] for s in single]), 4),
                     'ensemble_minus_single_pp': round(100 * (ens['accuracy'] - acc.mean()), 2)})

with OUT.open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f'{len(rows)} rows -> {OUT}')
