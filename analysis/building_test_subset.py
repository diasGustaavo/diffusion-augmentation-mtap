"""Same-building audit, step 2: decisions from the manual review and the clean-test analysis.

Manual review (2026-12-07) of all architecture TEST candidates with top cosine >= 0.70
(115 of 190 test images; sheets building_review/architecture_00..05). Pairs below 0.70
were not reviewed. ImageNet-subset test candidates (7) showed no same-scene match.
Decisions: 'same' = clearly the same building; 'probable'; 'uncertain'.
The strict clean subset excludes all three groups; the lenient one excludes 'same' only.
Recomputes test accuracy for all 18 primary conditions (head A) and exact McNemar tests for
the RQ1/RQ2/RQ3 contrasts on each subset, from the frozen v4 predictions (no inference).
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).parent
PLAN = Path('/home/guga/publication_v4_plan/selection_plan_v4.json')
SAME = [0, 1, 2, 3, 4, 6, 8, 10, 11, 12, 14, 16, 18, 20, 21, 22, 23, 25, 30, 33, 47, 51, 52, 55, 57,
        58, 62, 65, 73, 78, 85, 86, 87, 88, 96, 108, 114]
PROBABLE = [5, 9, 19, 27, 29, 44, 45, 54, 84]
UNCERTAIN = [42, 50]


def bh(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    q = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def mcnemar(ref, comp):
    b, c = int((ref & ~comp).sum()), int((~ref & comp).sum())
    return b, c, (binomtest(c, b + c, 0.5).pvalue if b + c else 1.0)


candidates = {c['id']: c for c in json.loads((HERE / 'building_candidates_architecture.json').read_text())}
flag = lambda ids: {candidates[f'arch-{i:03d}']['query_source_id'] for i in ids}
for i in SAME + PROBABLE + UNCERTAIN:
    assert candidates[f'arch-{i:03d}']['split'] == 'test'
dataset = next(d for d in json.loads(PLAN.read_text())['datasets'] if d['dataset_id'] == 'architecture')
preds = {}
for cell in dataset['cells']:
    with np.load(Path(cell['artifacts_by_head']['Variant_A']).parent / 'predictions_test.npz') as z:
        preds[Path(cell['dataset_root']).name] = (z['source_ids'].astype(str), z['y_true'] == z['y_pred'])
paths = next(iter(preds.values()))[0]
subsets = {'full': np.ones(len(paths), bool),
           'lenient_clean': ~np.isin(paths, list(flag(SAME))),
           'strict_clean': ~np.isin(paths, list(flag(SAME + PROBABLE + UNCERTAIN)))}
families = {
    'rq1': [('real_only', f'generative_lora_{r}') for r in ('2to1', '5to1', '10to1')],
    'rq2': [(f'{a}_{r}', f'combined_lora_{r}') for r in ('2to1', '5to1', '10to1')
            for a in ('generative_lora', 'traditional')],
    'rq3': [(f'{s}_no_lora_{r}', f'{s}_lora_{r}') for s in ('combined', 'generative') for r in ('2to1', '5to1', '10to1')]}
report = {'excluded_counts': {'same': len(SAME), 'probable': len(PROBABLE), 'uncertain': len(UNCERTAIN)}}
for name, mask in subsets.items():
    entry = {'n': int(mask.sum()), 'accuracy': {}, 'contrasts': {}}
    for cond, (p, correct) in preds.items():
        assert np.array_equal(p, paths)
        entry['accuracy'][cond] = round(float(correct[mask].mean()), 4)
    for fam, pairs in families.items():
        rows = []
        for ref, comp in pairs:
            b, c, pval = mcnemar(preds[ref][1][mask], preds[comp][1][mask])
            rows.append({'reference': ref, 'comparison': comp, 'delta_pp': round(100 * (preds[comp][1][mask].mean()
                         - preds[ref][1][mask].mean()), 2), 'b': b, 'c': c, 'p': pval})
        for row, q in zip(rows, bh([r['p'] for r in rows])):
            row['q'] = float(q)
        entry['contrasts'][fam] = rows
    report[name] = entry
(HERE / 'building_test_subset.json').write_text(json.dumps(report, indent=1))
keys = ['real_only', 'traditional_10to1', 'generative_lora_10to1', 'combined_lora_10to1', 'combined_no_lora_10to1']
for name in subsets:
    e = report[name]
    print(name, e['n'], {k: e['accuracy'][k] for k in keys})
    print('  rq2', [(r['reference'][:12], r['comparison'][-5:], r['delta_pp'], round(r['q'], 4)) for r in e['contrasts']['rq2']])
    print('  rq3 q', [round(r['q'], 3) for r in e['contrasts']['rq3']])
