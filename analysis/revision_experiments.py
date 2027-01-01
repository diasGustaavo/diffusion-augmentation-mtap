"""Test-set results of the R2 revision experiments (factorial, seeds, pretrained, baselines, ablation).

Reads only frozen test predictions written by test_inference*.py (no training or tuning) and the
seed-42 v4 ensembles. Writes revision_experiments.json and
../manuscript/r2/generated_revision/experiments.tex. Missing jobs (e.g. extension seeds still
training) are skipped and the number of seeds is printed in every table, so the script can be
rerun as results arrive.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).parent
OUT = HERE.parent / 'manuscript' / 'r2' / 'generated_revision'
V4 = Path('/home/guga/publication_v4_checkpoints/dissertation-corrected-v4')
SEEDS_TI = Path('/home/guga/seed_robustness_20261009/test_inference')
REV_TI = [Path('/home/guga/revision_mtap_20261207/test_inference'),
          Path('/home/guga/revision_mtap_ext_20261218/test_inference')]
ABL_TI = Path('/home/guga/revision_ablation_promptonly/test_inference')
HEAD = {'architecture': 'Variant_A', 'generalist': 'Variant_G'}
DS = {'architecture': 'Architecture', 'generalist': 'ImageNet subset'}
NAMES = {'real_only': 'Real only', 'traditional_10to1': 'Traditional', 'generative_lora_10to1': 'Generative + LoRA',
         'generative_no_lora_10to1': 'Generative, no LoRA', 'combined_lora_10to1': 'Combined + LoRA',
         'combined_no_lora_10to1': 'Combined, no LoRA'}
MAIN = list(NAMES)
B = 10000
WORDS = {0: 'none', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'all five'}
rng = np.random.default_rng(20261221)
REFERENCE_IDS = {}


def check_ids(ds, ids):
    ids = ids.astype(str)
    if ds not in REFERENCE_IDS:
        REFERENCE_IDS[ds] = ids
    assert np.array_equal(REFERENCE_IDS[ds], ids), ds


def from_npz(ds, path):
    if not path.exists():
        return None
    with np.load(path) as z:
        check_ids(ds, z['source_ids'])
        if 'y_pred' in z.files:
            return z['y_pred'] == z['y_true']
        return z['probabilities'].argmax(1) == z['labels']


def v4(ds, cell):
    return from_npz(ds, V4 / ds / cell / HEAD[ds] / 'predictions_test.npz')


def main_cell(ds, cell, seed):
    if seed == 42:
        return v4(ds, cell)
    if seed in (43, 44):
        return from_npz(ds, SEEDS_TI / f'{ds}__{cell}__{HEAD[ds]}__seed{seed}' / 'predictions_test.npz')
    return revision(ds, 'seeds', cell, seed)


def revision(ds, group, label, seed):
    for root in REV_TI:
        hit = from_npz(ds, root / f'{group}__{ds}__{label}__{HEAD[ds]}__seed{seed}' / 'predictions_test.npz')
        if hit is not None:
            return hit
    return None


def run_length(ds, pattern):
    """Mean epochs and total minibatch updates per fold, from the frozen fold states."""
    import glob
    ep, up = [], []
    for f in glob.glob(f'/mnt/a/revision_mtap_20261207/{pattern.format(ds=ds, h=HEAD[ds])}/fold_*/state.json'):
        st = json.loads(Path(f).read_text())
        ep.append(st['epochs_completed']); up.append(st['total_updates'])
    return {'folds': len(up), 'epochs': float(np.mean(ep)), 'updates': float(np.mean(up))}


def mcnemar(ref, comp):
    b, c = int((ref & ~comp).sum()), int((~ref & comp).sum())
    return b, c, (binomtest(c, b + c, 0.5).pvalue if b + c else 1.0)


def bh(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    q = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def stats(vectors):
    acc = [100 * v.mean() for v in vectors]
    return {'n_seeds': len(acc), 'per_seed': acc, 'mean': float(np.mean(acc)) if acc else None,
            'sd': float(np.std(acc, ddof=1)) if len(acc) > 1 else None,
            'min': min(acc) if acc else None, 'max': max(acc) if acc else None}


def fmt(s, sd=True):
    if not s or s['mean'] is None:
        return '--'
    if s['n_seeds'] == 1 or not sd:
        return f"{s['mean']:.2f}"
    return f"{s['mean']:.2f} $\\pm$ {s['sd']:.2f}"


def table(caption, label, header, rows, note, spec, star=False):
    fixneg = lambda c: '$-$' + c[1:] if c[:1] == '-' and c[1:2].isdigit() else c
    rows = [r if len(r) == 1 else [fixneg(c) for c in r] for r in rows]
    body = '\n'.join(r[0] if len(r) == 1 else ' & '.join(r) + r' \\' for r in rows)
    return (f'\\begin{{table}}[!htbp]\n\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{4pt}}\n'
            f'\\caption{{{caption}}}\\label{{{label}}}\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n'
            f'\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\par\\smallskip{{\\footnotesize\\raggedright {note}\\par}}\n'
            f'\\end{{table}}\n')


results, parts = {}, []

# --- 1. Factorial 2x2: synthetic images x online transforms (seeds 42-44) -------------------
fact = {}
for ds in DS:
    cells = {
        'real_epoch': lambda s: main_cell(ds, 'real_only', s),
        'real_step': lambda s: revision(ds, 'factorial', 'real_stepmatched', s),
        'realdyn_epoch': lambda s: revision(ds, 'factorial', 'realdyn_epochmatched', s),
        'realdyn_step': lambda s: revision(ds, 'factorial', 'realdyn_stepmatched', s),
        'gen_lora': lambda s: main_cell(ds, 'generative_lora_10to1', s),
        'comb_lora': lambda s: main_cell(ds, 'combined_lora_10to1', s),
        'gen_nolora': lambda s: main_cell(ds, 'generative_no_lora_10to1', s),
        'comb_nolora': lambda s: main_cell(ds, 'combined_no_lora_10to1', s)}
    vec = {k: {s: f(s) for s in (42, 43, 44)} for k, f in cells.items()}
    assert all(v is not None for d in vec.values() for v in d.values()), ds
    entry = {k: stats([vec[k][s] for s in (42, 43, 44)]) for k in vec}
    for tag, gen, comb in (('lora', 'gen_lora', 'comb_lora'), ('nolora', 'gen_nolora', 'comb_nolora')):
        # Interaction = (synthetic+transforms - synthetic) - (real+transforms - real), step-matched real cells.
        stack = {k: np.array([vec[k][s] for s in (42, 43, 44)], dtype=float) for k in (gen, comb, 'real_step', 'realdyn_step')}
        per_seed = 100 * ((stack[comb] - stack[gen]) - (stack['realdyn_step'] - stack['real_step'])).mean(1)
        point = float(per_seed.mean())
        n = stack[gen].shape[1]
        idx = rng.integers(0, n, size=(B, n))
        diff = (stack[comb] - stack[gen]) - (stack['realdyn_step'] - stack['real_step'])  # seeds x images
        boot = 100 * diff.mean(0)[idx].mean(1)
        entry[f'interaction_{tag}'] = {'per_seed': per_seed.tolist(), 'mean': point,
                                       'ci95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                       'synthetic_effect_of_transforms': float(100 * (stack[comb] - stack[gen]).mean()),
                                       'real_effect_of_transforms': float(100 * (stack['realdyn_step'] - stack['real_step']).mean())}
    fact[ds] = entry
results['factorial'] = fact
RUNS = {ds: {k: run_length(ds, pat) for k, pat in (
    ('real_step', 'factorial__{ds}__real_stepmatched__{h}__seed*'), ('realdyn_step', 'factorial__{ds}__realdyn_stepmatched__{h}__seed*'),
    ('realdyn_epoch', 'factorial__{ds}__realdyn_epochmatched__{h}__seed*'), ('real_epoch', 'seeds__{ds}__real_only__{h}__seed*'),
    ('gen_lora', 'seeds__{ds}__generative_lora_10to1__{h}__seed*'), ('comb_lora', 'seeds__{ds}__combined_lora_10to1__{h}__seed*'))} for ds in DS}
results['run_lengths'] = RUNS
fa, fg = fact['architecture'], fact['generalist']
ia, ig = fa['interaction_lora'], fg['interaction_lora']
ian, ign = fa['interaction_nolora'], fg['interaction_nolora']
mm = lambda x, d=2: f'{x:+.{d}f}'.replace('-', '$-$')
ci = lambda i: f"{mm(i['mean'])} pp (95\\% interval {mm(i['ci95'][0], 1)} to {mm(i['ci95'][1], 1)})"
parts.append(
    '\\subsection{Control and Baseline Experiments}\\label{sec:revision-results}\n\n'
    'This subsection reports the test results of the studies specified in Section~\\ref{sec:revision-protocol}. '
    'All test predictions were produced once from frozen checkpoints; each checkpoint first had to reproduce its saved '
    'external-validation probabilities. No condition, seed or checkpoint was selected on these results.\n\n'
    '\\paragraph{Synthetic images and online transforms overlap} '
    f'Table~\\ref{{tab:factorial}} crosses the two factors. In architecture, online geometric transforms raised the '
    f"step-matched real-only accuracy by {ia['real_effect_of_transforms']:.2f} pp, but raised generative-with-LoRA accuracy "
    f"by only {ia['synthetic_effect_of_transforms']:.2f} pp, so the interaction is negative: {ci(ia)}; "
    f'without LoRA it is {ci(ian)}. In the ImageNet subset the interaction is {ci(ig)} with LoRA and {ci(ign)} without. '
    'The combined condition remains the most accurate cell of the factorial in both datasets, but the two sources of '
    'variation overlap: each retains part of its own gain when the other is present, rather than amplifying it. '
    'We therefore describe their relation in architecture as complementary but sub-additive, not synergistic; in the ImageNet subset the interaction is not distinguishable from zero. '
    f"Step matching alone changed real-only accuracy little ({fa['real_step']['mean']:.2f}\\% versus "
    f"{fa['real_epoch']['mean']:.2f}\\% in architecture; {fg['real_step']['mean']:.2f}\\% versus "
    f"{fg['real_epoch']['mean']:.2f}\\% in the ImageNet subset, within the seed spread), whereas real images with transforms gained from the "
    f"additional updates ({fa['realdyn_step']['mean']:.2f}\\% versus {fa['realdyn_epoch']['mean']:.2f}\\% in architecture). "
    f"Even step-matched real images with transforms remain {fa['comb_lora']['mean'] - fa['realdyn_step']['mean']:.2f} pp "
    f"(architecture) and {fg['comb_lora']['mean'] - fg['realdyn_step']['mean']:.2f} pp (ImageNet subset) below the "
    'combined condition, so the combined gain is not explained by the number of updates alone. '
    f"Under early stopping, the step-matched real cells received on average {RUNS['architecture']['real_step']['updates']:,.0f} and "
    f"{RUNS['architecture']['realdyn_step']['updates']:,.0f} minibatch updates per fold in architecture, similar to the generative cell "
    f"({RUNS['architecture']['gen_lora']['updates']:,.0f}) and fewer than the combined cell ({RUNS['architecture']['comb_lora']['updates']:,.0f}), "
    f"against {RUNS['architecture']['real_epoch']['updates']:,.0f} for epoch-matched real-only training (ImageNet subset: "
    f"{RUNS['generalist']['real_step']['updates']:,.0f}, {RUNS['generalist']['realdyn_step']['updates']:,.0f}, {RUNS['generalist']['gen_lora']['updates']:,.0f}, "
    f"{RUNS['generalist']['comb_lora']['updates']:,.0f}, and {RUNS['generalist']['real_epoch']['updates']:,.0f}; means over folds of the seeds with recorded states). "
    'Exposure to fresh transform draws is matched between the step-matched real + transforms cell and the combined cell, '
    'since both sample a new transform for every image in every update. '
    'One interpretation, which the design cannot test, is that online transforms mainly enforce approximate geometric '
    'invariances, a vicinal view of augmentation, whereas reference-guided synthesis changes lighting, background, and secondary '
    'content; because the synthetic images are close variations of their references, part of the variation they add is '
    'presumably already provided by geometric transforms, which would explain why the gains overlap.\n')

labels = [('real_epoch', 'Real, epoch-matched (primary real only)'), ('real_step', 'Real, step-matched'),
          ('realdyn_epoch', 'Real + transforms, epoch-matched'), ('realdyn_step', 'Real + transforms, step-matched'),
          ('gen_lora', 'Synthetic + LoRA (generative 10:1)'), ('comb_lora', 'Synthetic + LoRA + transforms (combined)'),
          ('gen_nolora', 'Synthetic, no LoRA (generative 10:1)'), ('comb_nolora', 'Synthetic, no LoRA + transforms (combined)')]
rows = []
for ds in DS:
    rows.append([f'\\multicolumn{{5}}{{@{{}}l}}{{\\textbf{{{DS[ds]}}}}} \\\\'])
    for key, name in labels:
        s = fact[ds][key]
        rows.append([name] + [f'{a:.2f}' for a in s['per_seed']] + [fmt(s)])
    for tag, name in (('lora', 'Interaction, LoRA (pp)'), ('nolora', 'Interaction, no LoRA (pp)')):
        it = fact[ds][f'interaction_{tag}']
        sg_ = lambda x, d=2: f'{x:+.{d}f}'.replace('-', '$-$')
        rows.append([f'\\textit{{{name}}}'] + [sg_(x) for x in it['per_seed']]
                    + [f"{sg_(it['mean'])} [{sg_(it['ci95'][0], 1)}, {sg_(it['ci95'][1], 1)}]"])
parts.append(table(
    'Factorial test of synthetic images $\\times$ online traditional transforms (test accuracy, \\%, three training seeds). '
    'Step-matched real-only cells repeat the real training set eleven times per epoch, so that each epoch has the same '
    'number of updates as the 10:1 cells.', 'tab:factorial',
    'Cell & Seed 42 & Seed 43 & Seed 44 & Mean $\\pm$ SD', rows,
    'Interaction = (combined $-$ generative) $-$ (real + transforms $-$ real), both real cells step-matched; '
    'positive values mean the transforms help more when synthetic images are present. Brackets: 95\\% bootstrap '
    f'interval over test images ({B:,} resamples) of the seed-averaged interaction. SD over seeds.',
    '@{}lrrrr@{}'))

# --- 2. Five training seeds of the six main conditions ---------------------------------------
five = {}
rows = []
for ds in DS:
    rows.append([f'\\multicolumn{{6}}{{@{{}}l}}{{\\textbf{{{DS[ds]}}}, five training seeds}} \\\\'])
    vec = {c: {s: main_cell(ds, c, s) for s in (42, 43, 44, 45, 46)} for c in MAIN}
    vec = {c: {s: v for s, v in d.items() if v is not None} for c, d in vec.items()}
    five[ds] = {c: stats(list(vec[c].values())) for c in MAIN}
    wins = sum(vec['combined_lora_10to1'][s].mean() > vec['traditional_10to1'][s].mean() for s in vec['traditional_10to1'])
    wins_nl = sum(vec['combined_no_lora_10to1'][s].mean() > vec['traditional_10to1'][s].mean() for s in vec['traditional_10to1'])
    five[ds]['combined_lora_beats_traditional_seeds'] = int(wins)
    five[ds]['combined_no_lora_beats_traditional_seeds'] = int(wins_nl)
    for c in MAIN:
        s = five[ds][c]
        half = 2.776 * s['sd'] / np.sqrt(s['n_seeds'])  # t quantile, 4 df
        s['ci95_t'] = [s['mean'] - half, s['mean'] + half]
        rows.append([NAMES[c], f"{s['per_seed'][0]:.2f}", fmt(s), f"[{s['mean'] - half:.2f}, {s['mean'] + half:.2f}]", f"{s['min']:.2f}", f"{s['max']:.2f}"])
results['five_seeds'] = five
sa, sg = five['architecture'], five['generalist']
ns = sa['real_only']['n_seeds']
parts.append(
    '\\paragraph{Five training seeds} '
    f"Across {WORDS[ns]} training seeds (Table~\\ref{{tab:seeds5}}), combined augmentation with LoRA averaged "
    f"{sa['combined_lora_10to1']['mean']:.2f}\\% (SD {sa['combined_lora_10to1']['sd']:.2f}) in architecture and "
    f"{sg['combined_lora_10to1']['mean']:.2f}\\% (SD {sg['combined_lora_10to1']['sd']:.2f}) in the ImageNet subset, against "
    f"{sa['traditional_10to1']['mean']:.2f}\\% and {sg['traditional_10to1']['mean']:.2f}\\% for traditional augmentation "
    f"and {sa['real_only']['mean']:.2f}\\% and {sg['real_only']['mean']:.2f}\\% for real-only training. Combined augmentation "
    + (
    f"exceeded traditional augmentation in every seed of both datasets, with and without LoRA. " if min(sa['combined_lora_beats_traditional_seeds'], sg['combined_lora_beats_traditional_seeds'], sa['combined_no_lora_beats_traditional_seeds'], sg['combined_no_lora_beats_traditional_seeds']) == ns else f"exceeded traditional augmentation in {sa['combined_lora_beats_traditional_seeds']} of {ns} seeds in architecture and {sg['combined_lora_beats_traditional_seeds']} of {ns} in the ImageNet subset. ")
    + f"The seed-42 ImageNet-subset estimate of the primary analysis ({sg['combined_lora_10to1']['per_seed'][0]:.2f}\\%) is "
    + ('the highest of the seeds' if sg['combined_lora_10to1']['per_seed'][0] == sg['combined_lora_10to1']['max']
       else 'within the range of the seeds')
    + "; the multi-seed mean is the more representative value. The two adapter conditions "
    f"differ by {abs(sa['combined_lora_10to1']['mean'] - sa['combined_no_lora_10to1']['mean']):.2f} pp (architecture) and "
    f"{abs(sg['combined_lora_10to1']['mean'] - sg['combined_no_lora_10to1']['mean']):.2f} pp (ImageNet subset) on average, "
    'well within the seed-to-seed spread.\n')
parts.append(table(
    'Test accuracy (\\%) of the six main conditions at 10:1 over five training seeds (42--46). Splits, folds, heads and '
    'generated images are fixed; only the training seed changes.', 'tab:seeds5',
    'Condition & Seed 42 & Mean $\\pm$ SD & 95\\% CI & Min & Max', rows,
    'Seed 42 is the primary result reported in Tables~\\ref{tab:primary-architecture} and~\\ref{tab:primary-generalist}. SD over seeds. '
    'CI: $t$ interval over the five training seeds (4 degrees of freedom); it describes training variability under fixed splits '
    'and generators, not test-set uncertainty. One test image corresponds to 0.53 pp in architecture and 1.25 pp in the ImageNet subset.', '@{}lrrrrr@{}'))

# --- 3. ImageNet-pretrained backbone (architecture) ------------------------------------------
pre = {}
rows = []
for c in MAIN:
    seeds = [s for s in (42, 43, 44) if revision('architecture', 'pretrained', f'{c}_imagenet', s) is not None]
    scratch = stats([main_cell('architecture', c, s) for s in seeds])
    pretrained = stats([revision('architecture', 'pretrained', f'{c}_imagenet', s) for s in seeds])
    pre[c] = {'seeds': seeds, 'scratch': scratch, 'imagenet': pretrained,
              'delta': pretrained['mean'] - scratch['mean']}
    rows.append([NAMES[c], fmt(scratch), fmt(pretrained), f"{pre[c]['delta']:+.2f}", str(len(seeds))])
r42 = {c: revision('architecture', 'pretrained', f'{c}_imagenet', 42) for c in MAIN}
tests = [(c, *mcnemar(r42['traditional_10to1'], r42[c])) for c in MAIN if c != 'traditional_10to1']
q = bh([t[3] for t in tests])
pre['mcnemar_vs_traditional_seed42'] = [{'comparison': t[0], 'b': t[1], 'c': t[2], 'p': t[3], 'q': float(qq)}
                                        for t, qq in zip(tests, q)]
results['pretrained'] = pre
im = {c: pre[c]['imagenet']['mean'] for c in MAIN}
qmin = min(t['q'] for t in pre['mcnemar_vs_traditional_seed42'])
parts.append(
    '\\paragraph{ImageNet initialization} '
    f"With an ImageNet-initialized backbone (Table~\\ref{{tab:pretrained}}), every architecture condition reached "
    f"{min(im.values()):.2f}--{max(im.values()):.2f}\\%: real-only training rose from "
    f"{pre['real_only']['scratch']['mean']:.2f}\\% to {im['real_only']:.2f}\\%, traditional augmentation reached "
    f"{im['traditional_10to1']:.2f}\\% and combined augmentation with LoRA {im['combined_lora_10to1']:.2f}\\%. "
    f"No condition differed from traditional augmentation after adjustment in the seed-42 ensembles (smallest $q={qmin:.2f}$). "
    f'Pretraining alone thus closes most of the gap that augmentation closes from scratch: the large gains of the primary '
    f'analysis belong to the data-scarce, randomly initialized regime. With transfer learning, synthetic images added at most '
    f"{max(im.values()) - im['traditional_10to1']:.1f} pp over traditional augmentation, and no difference was detected statistically. "
    f"The from-scratch ordering does not carry over either: generative augmentation with LoRA had the highest mean "
    f"({im['generative_lora_10to1']:.2f}\\%) and combined augmentation with LoRA {im['combined_lora_10to1']:.2f}\\%, within the seed spread.\n")
parts.append(table(
    'Architecture test accuracy (\\%) with a randomly initialized and an ImageNet-initialized EfficientNetV2-B0 '
    '(same heads, splits, data and optimizer; mean over the seeds available for both).', 'tab:pretrained',
    'Condition & From scratch & ImageNet init. & $\\Delta$ (pp) & Seeds', rows,
    'The ImageNet subset is not evaluated with ImageNet initialization, because its classes belong to ImageNet itself. '
    'SD over seeds.', '@{}lrrrr@{}'))

# --- 4. Standard augmentation baselines ------------------------------------------------------
base = {}
rows = []
order = [('factorial', 'real_stepmatched', 'Real only, step-matched'),
         ('factorial', 'realdyn_stepmatched', 'Geometric transforms, step-matched'),
         ('baselines', 'real_randaugment_stepmatched', 'RandAugment, step-matched'),
         ('baselines', 'real_augmix_stepmatched', 'AugMix, step-matched'),
         ('baselines', 'real_mixup_stepmatched', 'MixUp, step-matched'),
         ('baselines', 'real_cutmix_stepmatched', 'CutMix, step-matched'),
         ('main', 'traditional_10to1', 'Traditional 10:1 (offline)'),
         ('main', 'generative_lora_10to1', 'Generative + LoRA 10:1'),
         ('baselines', 'generative_lora_10to1_randaugment', 'Generative + LoRA 10:1 + RandAugment'),
         ('main', 'combined_lora_10to1', 'Combined + LoRA 10:1'),
         ('main', 'combined_no_lora_10to1', 'Combined, no LoRA 10:1')]
for ds in DS:
    rows.append([f'\\multicolumn{{5}}{{@{{}}l}}{{\\textbf{{{DS[ds]}}}}} \\\\'])
    get = lambda g, l, s: main_cell(ds, l, s) if g == 'main' else revision(ds, g, l, s)
    base[ds] = {}
    ref42 = get('main', 'combined_lora_10to1', 42)
    tests = []
    for g, l, name in order:
        vs = [v for v in (get(g, l, s) for s in (42, 43, 44)) if v is not None]
        st = stats(vs)
        base[ds][l] = st
        if l != 'combined_lora_10to1':
            tests.append((l, *mcnemar(get(g, l, 42), ref42)))
    q = dict(zip([t[0] for t in tests], bh([t[3] for t in tests])))
    base[ds]['mcnemar_combined_lora_vs'] = {t[0]: {'b': t[1], 'c': t[2], 'p': t[3], 'q': float(q[t[0]])} for t in tests}
    for g, l, name in order:
        st = base[ds][l]
        qv = '--' if l == 'combined_lora_10to1' else (f"{q[l]:.3f}" if q[l] >= 0.001 else '$<$0.001')
        rows.append([name, f"{st['per_seed'][0]:.2f}", fmt(st), str(st['n_seeds']), qv])
results['baselines'] = base
ba, bg = base['architecture'], base['generalist']
qa, qg = ba['mcnemar_combined_lora_vs'], bg['mcnemar_combined_lora_vs']
m = lambda s: f"{s['mean']:.2f}\\%"
ra_gen = {}
for ds in DS:
    get = lambda g, l, s: main_cell(ds, l, s) if g == 'main' else revision(ds, g, l, s)
    b_, c_, p_ = mcnemar(revision(ds, 'baselines', 'real_randaugment_stepmatched', 42),
                         revision(ds, 'baselines', 'generative_lora_10to1_randaugment', 42))
    ra_gen[ds] = {'b': b_, 'c': c_, 'p': p_}
for ds, qq in zip(DS, bh([ra_gen[d]['p'] for d in DS])):
    ra_gen[ds]['q'] = float(qq)
results['randaugment_plus_synthetic_vs_randaugment_seed42'] = ra_gen
sgn = lambda x: f'{x:+.1f}'.replace('-', '$-$')
d_a = ba['generative_lora_10to1_randaugment']['mean'] - ba['real_randaugment_stepmatched']['mean']
d_g = bg['generative_lora_10to1_randaugment']['mean'] - bg['real_randaugment_stepmatched']['mean']
parts.append(
    '\\paragraph{Standard augmentation baselines} '
    f"Table~\\ref{{tab:baselines}} adds four standard online policies on real images. RandAugment was the strongest: "
    f"{m(ba['real_randaugment_stepmatched'])} in architecture and {m(bg['real_randaugment_stepmatched'])} in the ImageNet "
    f"subset, above the offline traditional condition and not significantly different from combined augmentation with LoRA at seed 42 "
    f"($q={qa['real_randaugment_stepmatched']['q']:.2f}$ and {qg['real_randaugment_stepmatched']['q']:.2f}). "
    f"AugMix reached {m(ba['real_augmix_stepmatched'])} and {m(bg['real_augmix_stepmatched'])}; MixUp "
    f"({m(ba['real_mixup_stepmatched'])}, {m(bg['real_mixup_stepmatched'])}) and CutMix "
    f"({m(ba['real_cutmix_stepmatched'])}, {m(bg['real_cutmix_stepmatched'])}) changed accuracy little relative to "
    f"step-matched real-only training ({m(ba['real_stepmatched'])} and {m(bg['real_stepmatched'])}). "
    f"Applying RandAugment to the generative-with-LoRA set gave {m(ba['generative_lora_10to1_randaugment'])} and "
    f"{m(bg['generative_lora_10to1_randaugment'])}, close to the combined condition with geometric transforms. "
    'A strong automatic augmentation of the real images therefore recovers much of the combined gain at a small fraction '
    f'of the generation cost. Adding the synthetic images to RandAugment changed the three-seed mean by {sgn(d_a)} pp in '
    f'architecture and {sgn(d_g)} pp in the ImageNet subset; neither seed-42 difference was significant '
    f"($q={ra_gen['architecture']['q']:.2f}$ and {ra_gen['generalist']['q']:.2f}, exact McNemar, BH over the two datasets). "
    'The evidence therefore does not show that synthetic images add to a strong automatic policy; the proposed pipeline '
    'is one augmentation source among standard alternatives, not a replacement for them.\n')
parts.append(table(
    'Test accuracy (\\%) of standard augmentation baselines on real images and of the generative conditions. '
    'Real-only policies are step-matched to the 10:1 cells.', 'tab:baselines',
    'Condition & Seed 42 & Mean $\\pm$ SD & Seeds & $q$ vs combined', rows,
    'RandAugment (two operations, magnitude 0.5), AugMix (default), MixUp ($\\alpha=0.2$) and CutMix are applied online '
    '\\cite{cubuk2020randaugment,hendrycks2020augmix,zhang2018mixup,yun2019cutmix}; MixUp and CutMix use soft-label '
    'cross-entropy. $q$: exact McNemar test of seed-42 ensembles against Combined + LoRA 10:1, Benjamini--Hochberg '
    'within dataset. SD over seeds.', '@{}lrrrr@{}'))

# --- 5. Prompt-only ablation (2:1, seed 42) --------------------------------------------------
abl = {}
rows = []
tests = []
for ds in DS:
    for strategy in ('generative', 'combined'):
        full = v4(ds, f'{strategy}_no_lora_2to1')
        prompt = from_npz(ds, ABL_TI / f'ablation__{ds}__{strategy}_promptonly_2to1__{HEAD[ds]}__seed42' / 'predictions_test.npz')
        if prompt is None:
            continue
        b, c, p = mcnemar(full, prompt)
        abl[f'{ds}/{strategy}'] = {'caption_reference': 100 * full.mean(), 'prompt_only': 100 * prompt.mean(), 'b': b, 'c': c, 'p': p}
        tests.append(f'{ds}/{strategy}')
if tests:
    for key, qq in zip(tests, bh([abl[k]['p'] for k in tests])):
        abl[key]['q'] = float(qq)
    d = {k: abl[k]['prompt_only'] - abl[k]['caption_reference'] for k in tests}
    sig = [k for k in tests if abl[k]['q'] < 0.05]
    parts.append(
        '\\paragraph{Caption and reference conditioning} '
        'Replacing the caption and reference latent by the class name alone (Table~\\ref{tab:ablation-prompt}) changed '
        'test accuracy by ' + ', '.join(f"{d[k]:+.2f}".replace('-', '$-$') + f" pp ({DS[k.split('/')[0]].replace('Architecture', 'architecture')}, {k.split('/')[1]})" for k in tests[:-1]) + ', and ' + (f"{d[tests[-1]]:+.2f}".replace('-', '$-$') + f" pp ({DS[tests[-1].split('/')[0]].replace('Architecture', 'architecture')}, {tests[-1].split('/')[1]})") + '. '
        + (f"{['No', 'One', 'Two', 'Three', 'All four'][len(sig)]} of the four contrasts survived adjustment. " if sig else
           'None of the four contrasts survived adjustment, so the ablation does not isolate a measurable contribution of the '
           'conditioning components at this ratio; non-rejection is not equivalence. ')
        + ('In architecture both strategies lost accuracy without the caption and reference, whereas in the ImageNet subset '
           'the changes were mixed in sign and not significant. A plausible reading is that the class name suffices for '
           'common object classes that the generator already represents well, while Brazilian architectural styles need '
           'the training references to be rendered faithfully; one seed and one ratio do not establish this mechanism. '
           if d.get('architecture/generative', 0) < 0 and d.get('architecture/combined', 0) < 0 else '')
        + 'The prompt-only pool is pure text-to-image generation, so it also tests whether the training references matter '
          'beyond the class concept.\n')
    for key in tests:
        ds, strategy = key.split('/')
        a = abl[key]
        rows.append([DS[ds], strategy.capitalize(), f"{a['caption_reference']:.2f}", f"{a['prompt_only']:.2f}",
                     f"{a['prompt_only'] - a['caption_reference']:+.2f}", f"{a['b']}/{a['c']}", f"{a['q']:.3f}"])
    parts.append(table(
        'Component ablation at 2:1 without LoRA (test accuracy, \\%, seed 42): the full conditioning '
        '(Florence-2 caption + reference latent) against the class name alone as prompt (pure text-to-image), '
        'with the same checkpoint, sampler, guidance and noise seeds.', 'tab:ablation-prompt',
        'Dataset & Strategy & Caption + ref. & Prompt only & $\\Delta$ (pp) & $b/c$ & $q$', rows,
        '$b/c$: test images correct only with the full conditioning / only with the class-name prompt. $q$: exact McNemar, '
        'Benjamini--Hochberg over the four contrasts.', '@{}llrrrrr@{}'))
results['ablation_promptonly'] = abl

# --- 5b. Caption-only and reference-only ablations (2:1, seed 42; separate family) ------------
COMP = Path('/home/guga/revision_ablation_components')
comp, ctests = {}, []
for ds in DS:
    for strategy in ('generative', 'combined'):
        full = v4(ds, f'{strategy}_no_lora_2to1')
        entry = {'caption_reference': 100 * full.mean()}
        if f'{ds}/{strategy}' in abl:
            entry['prompt_only'] = abl[f'{ds}/{strategy}']['prompt_only']
        for variant in ('captiononly', 'refonly'):
            pred = from_npz(ds, COMP / f'{variant}_{ds}' / 'test_inference'
                            / f'ablation__{ds}__{strategy}_{variant}_2to1__{HEAD[ds]}__seed42' / 'predictions_test.npz')
            if pred is None:
                continue
            b_, c_, p_ = mcnemar(full, pred)
            entry[variant] = {'accuracy': 100 * pred.mean(), 'b': b_, 'c': c_, 'p': p_}
            ctests.append((f'{ds}/{strategy}', variant))
        comp[f'{ds}/{strategy}'] = entry
for (key, variant), qq in zip(ctests, bh([comp[k][v]['p'] for k, v in ctests])):
    comp[key][variant]['q'] = float(qq)
if ctests and tests:  # sensitivity: one joint family with the prompt-only contrasts
    joint = [(k, 'prompt_only', abl[k]['p']) for k in tests] + [(k, v, comp[k][v]['p']) for k, v in ctests]
    for (k, v, _), qq in zip(joint, bh([j[2] for j in joint])):
        comp[k].setdefault('q_joint_family', {})[v] = float(qq)
results['ablation_components'] = comp

(HERE / 'revision_experiments.json').write_text(json.dumps(results, indent=1, default=float))
(OUT / 'experiments.generated.tex').write_text('% Generated by mtap_revision/analysis/revision_experiments.py\n\n' + '\n'.join(parts))
print(json.dumps({'factorial': {ds: {k: v for k, v in fact[ds].items() if k.startswith('interaction')} for ds in DS},
                  'pretrained_delta': {c: round(pre[c]['delta'], 2) for c in MAIN}}, indent=1))
print('wrote', OUT / 'experiments.generated.tex', '(the hand-edited experiments.tex is the manuscript source; port table changes manually)')
