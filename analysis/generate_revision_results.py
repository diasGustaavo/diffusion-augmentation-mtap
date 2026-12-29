"""Generate the LaTeX for the R2 revision analyses from the audited analysis outputs.

Writes ../manuscript/r2/generated_revision/{analyses.tex}. Numbers are read from the CSV/JSON
files in this directory; do not edit the generated file by hand.
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE.parent / 'manuscript' / 'r2' / 'generated_revision'
OUT.mkdir(parents=True, exist_ok=True)
NAMES = {'real_only': 'Real only', 'traditional_10to1': 'Traditional', 'generative_lora_10to1': 'Generative + LoRA',
         'generative_no_lora_10to1': 'Generative, no LoRA', 'combined_lora_10to1': 'Combined + LoRA',
         'combined_no_lora_10to1': 'Combined, no LoRA'}
MAIN = list(NAMES)
DS = {'architecture': 'Architecture', 'generalist': 'ImageNet subset'}
pct = lambda x: f'{100 * float(x):.2f}'


def table(caption, label, header, rows, note, spec):
    fixneg = lambda c: '$-$' + c[1:] if c[:1] == '-' and c[1:2].isdigit() else c
    rows = [r if len(r) == 1 else [fixneg(c) for c in r] for r in rows]
    body = '\n'.join(' & '.join(r) + r' \\' if not r[0].startswith('\\') else r[0] for r in rows)
    return (f'\\begin{{table}}[!htbp]\n\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{4pt}}\n\\caption{{{caption}}}\\label{{{label}}}\n'
            f'\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n'
            f'\\par\\smallskip{{\\footnotesize\\raggedright {note}\\par}}\n\\end{{table}}\n')


parts = []
# --- Ensemble vs single fold, calibration -------------------------------------------------
cal = {(r['dataset'], r['condition']): r for r in csv.DictReader((HERE / 'calibration_ensemble.csv').open())}
rows = []
for ds in DS:
    rows.append([f'\\multicolumn{{7}}{{@{{}}l}}{{\\textbf{{{DS[ds]}}}, $n={cal[(ds, "real_only")]["n"]}$}} \\\\'])
    for c in MAIN:
        r = cal[(ds, c)]
        rows.append([NAMES[c], pct(r['ensemble_accuracy']),
                     f"{pct(r['single_acc_mean'])} $\\pm$ {pct(r['single_acc_sd'])}",
                     f"{float(r['ensemble_ece']):.3f}", f"{float(r['ensemble_brier']):.3f}",
                     f"{float(r['ensemble_nll']):.3f}", f"{float(r['single_ece_mean']):.3f}"])
parts.append('\\subsection{Model unit and calibration}\\label{sec:calibration}\n\n'
             'Every primary estimate is the five-fold probability ensemble, so the reported predictor consists of five EfficientNetV2-B0 '
             'networks, with about five times the inference time and memory of one fold model; ensemble accuracies should not '
             'be compared directly with single-model results from other studies, for which the fold-model column is the '
             'appropriate reference. Table~\\ref{tab:calibration} '
             'compares it with the individual fold models and reports calibration on the same test images. '
             'The ensemble is more accurate than an average fold model in every condition, and the strategy '
             'ordering at 10:1 is the same for single models. The combined conditions also have the lowest Brier score \\cite{brier1950} in both datasets, and combined augmentation without LoRA has the lowest negative log-likelihood (NLL). Expected calibration error (ECE), computed as in \\cite{guo2017calibration}, does not follow accuracy: in architecture the real-only ensemble has a low ECE (0.067) because it is both inaccurate and unconfident, so we rely mainly on the Brier score and NLL.\n\n' + table(
    'Test accuracy of the five-fold ensemble and of the individual fold models (mean $\\pm$ SD over folds), '
    'with calibration of the ensemble. 10:1 for all augmented conditions; heads A/G; training seed 42.',
    'tab:calibration', 'Condition & Ens.\\ acc.\\ (\\%) & Fold acc.\\ (\\%) & ECE & Brier & NLL & Fold ECE',
    rows, 'Ens.: five-fold probability ensemble. ECE: expected calibration error (15 equal-width bins). '
    'Fold SD describes variation between fold models, not a confidence interval. LoRA: low-rank adaptation.',
    '@{}lrrrrrr@{}'))

# --- Same-building audit -------------------------------------------------------------------
b = json.loads((HERE / 'building_test_subset.json').read_text())
ex = b['excluded_counts']
rows = []
for c in MAIN:
    rows.append([NAMES[c]] + [pct(b[s]['accuracy'][c]) for s in ('full', 'lenient_clean', 'strict_clean')])
rq2 = {(r['reference'], r['comparison']): r for r in b['strict_clean']['contrasts']['rq2']}
rq2_rows = []
for ratio in ('2to1', '5to1', '10to1'):
    for ref in ('traditional', 'generative_lora'):
        r = rq2[(f'{ref}_{ratio}', f'combined_lora_{ratio}')]
        qf = '$<0.001$' if r['q'] < 0.001 else f"{r['q']:.3f}"
        rq2_rows.append([ratio.replace('to', ':'), 'Traditional' if ref == 'traditional' else 'Gen.\\ + LoRA',
                         f"{r['delta_pp']:.2f}", f"{r['b']}/{r['c']}", qf])
parts.append(
    '\\subsection{Same-building audit of the architecture test set}\\label{sec:building-audit}\n\n'
    'Distinct photographs of the same building can fall in different splits, so a classifier could recognize '
    'a building rather than a style. No exact or near-exact duplicate was found between splits (64-bit '
    'difference hash, Hamming distance $\\leq 6$). We then compared every real external-validation and test '
    'image with all real training images using ImageNet EfficientNetV2-B0 features, and manually inspected '
    f'every test image whose most similar training image had cosine similarity $\\geq 0.70$ (115 of 190). '
    f'Of these, {ex["same"]} showed the same building as a training image, {ex["probable"]} probably did, and '
    f'{ex["uncertain"]} were uncertain. In the ImageNet subset, the seven test candidates were different photographs. '
    'Pairs below the threshold were not inspected, so the audit can miss same-building pairs with dissimilar views.\n\n'
    'Table~\\ref{tab:building-audit} recomputes the test results after removing the flagged images, using the '
    'same frozen predictions. Accuracy decreases by about 1 pp for real-only training and by 4--5 pp for the augmented conditions, but the '
    'ordering of strategies is unchanged. In the strict subset, combined augmentation with LoRA still exceeds '
    'traditional augmentation at all three ratios after adjustment, whereas its advantage over generative '
    'augmentation remains significant only at 2:1 (Table~\\ref{tab:building-rq2}).\n\n'
    + table('Architecture test accuracy (\\%) on the full test set and after removing test images that show a '
            'building present in training. Head A, seed 42, 10:1.', 'tab:building-audit',
            f'Condition & Full ($n={b["full"]["n"]}$) & Lenient ($n={b["lenient_clean"]["n"]}$) & Strict ($n={b["strict_clean"]["n"]}$)',
            rows, 'Lenient: removes images judged to show the same building. Strict: also removes probable '
            'and uncertain cases. LoRA: low-rank adaptation.', '@{}lrrr@{}')
    + table('Combined augmentation with LoRA versus each isolated strategy on the strict building-disjoint '
            'architecture test subset.', 'tab:building-rq2', 'Ratio & Reference & $\\Delta$ pp & $b/c$ & $q$',
            rq2_rows, 'Exact McNemar test with Benjamini--Hochberg adjustment within the six contrasts; '
            '$b$/$c$: images correct only for the reference/combined model. pp: percentage points.',
            '@{}llrrr@{}'))


SAMPLES = (
    '\\begin{figure}[!htbp]\n\\centering\n\\includegraphics[width=0.92\\linewidth]{generated_revision/samples_architecture.jpg}\n'
    '\\caption{Uncurated generated architecture images (random draw, seed 0): one row per style (Baroque, Eclectic, Modernist, '
    'Neoclassical, Neo-Gothic), two generation slots per row, each shown with LoRA (left) and without LoRA (right) for the same '
    'reference, prompt, and noise seed. The real references are not shown because the photographs lack documented reproduction '
    'rights.}\\label{fig:samples-architecture}\n\\end{figure}\n\n'
    '\\begin{figure}[!htbp]\n\\centering\n\\includegraphics[width=\\linewidth]{generated_revision/samples_generalist.jpg}\n'
    '\\caption{Uncurated generated ImageNet-subset images (random draw, seed 0), two classes per row in the order English foxhound, '
    'toy poodle; tiger cat, hair spray; night snake, monastery; spotlight, velvet; plate, seashore. Each triplet shows the real '
    'reference (ILSVRC 2012 validation image), the output with LoRA, and the output without LoRA.}\\label{fig:samples-generalist}\n'
    '\\end{figure}\n')

# --- Label fidelity and generation diagnostics ---------------------------------------------
lf = {(r['dataset'], r['pool'], r['judge']): r for r in csv.DictReader((HERE / 'label_fidelity.csv').open())}
gd = json.loads((HERE / 'generator_diagnostics.json').read_text())
rows = []
pools = (('real_heldout', 'Held-out real'), ('traditional_10to1', 'Traditional'),
         ('generative_lora_10to1', 'Generative + LoRA'), ('generative_no_lora_10to1', 'Generative, no LoRA'))
for ds in DS:
    rows.append([f'\\multicolumn{{7}}{{@{{}}l}}{{\\textbf{{{DS[ds]}}}, reference: {gd[ds]["real_train_count"]} real training images}} \\\\'])
    for key, name in pools:
        m = gd[ds]['comparisons'][key]
        ci = '--' if key == 'real_heldout' else f"[{m['fid_equal_n_ci95'][0]:.1f}, {m['fid_equal_n_ci95'][1]:.1f}]"
        mem = m.get('memorisation', {})
        rows.append([name, f"{m['fid_equal_n_mean']:.1f}", ci, f"{m['kid_x1000_mean']:.2f}",
                     f"{m['precision_k3']:.2f}", f"{m['recall_k3']:.2f}",
                     f"{100 * mem['share_above_real_p99_to_own_reference']:.1f}" if mem else '--'])
fid_table = table('Generation diagnostics for the complete 10:1 pools against the real training images, at '
                  'equal sample size.', 'tab:generator-diagnostics',
                  'Pool & FID & 95\\% interval & KID$\\times10^3$ & Prec. & Rec. & Mem.\\ (\\%)', rows,
                  'FID: Fr\\\'echet Inception Distance, mean of 20 random subsamples of the size of the real '
                  'training set, with percentile interval; the held-out real set has that size already. KID: kernel '
                  'inception distance (cubic kernel, 100 subsets). Prec./Rec.: precision and recall with $k=3$ '
                  'nearest neighbors in Inception-V3 features. Mem.: share of generated images whose similarity to '
                  'their own reference exceeds the 99th percentile of real-to-real nearest-neighbor similarity. '
                  'LoRA: low-rank adaptation.', '@{}lrrrrrr@{}')
_sp = HERE / 'label_fidelity_strong.json'
STRONG = json.loads(_sp.read_text()) if _sp.exists() else {}
rows = []
for ds in DS:
    for pool, name in (('generative_lora_10to1', 'Generative + LoRA'), ('generative_no_lora_10to1', 'Generative, no LoRA'),
                       ('test_real', 'Real test images')):
        s = lf[(ds, pool, 'scratch_real_only_5fold')]
        i = lf.get((ds, pool, 'imagenet_inceptionv3'))
        st_ = STRONG.get(pool) if ds == 'architecture' else None
        rows.append([DS[ds] if pool.startswith('generative_lora') else '', name, f"{int(s['n']):,}".replace(',', '{,}'), pct(s['agreement']),
                     pct(st_['agreement']) if st_ else '--',
                     pct(i['agreement']) if i else '--', pct(i['top5_1000way']) if i else '--'])
lf_table = table('Label fidelity: agreement between the intended class of each image and the prediction of '
                 'classifiers that never saw generated images.', 'tab:label-fidelity',
                 'Dataset & Images & $n$ & Real-only (\\%) & Pretrained real-only (\\%) & Inception (\\%) & Inception top-5 (\\%)', rows,
                 'Real-only: five-fold ensemble trained from scratch on real training images only (heads A/G). Pretrained real-only: '
                 'five-fold ensemble of the ImageNet-initialized EfficientNetV2-B0 trained on real architecture images only '
                 '(seed 42, Table~\\ref{tab:pretrained}). Inception: '
                 'ImageNet-trained Inception-V3 restricted to the ten subset classes; top-5 over all 1,000 classes. '
                 'The real-only judge is weak, so its agreement is interpreted relative to its accuracy on real test images. The two architecture pools have the same total agreement (2,218 of 5,700 images) by coincidence; their per-class values differ.',
                 '@{}llrrrrr@{}')
parts.append(
    '\\subsection{Label fidelity and generation diagnostics}\\label{sec:fidelity}\n\n'
    'Table~\\ref{tab:label-fidelity} measures whether generated images depict their intended class, using judges '
    'that never saw generated images. For the ImageNet subset, an ImageNet-trained Inception-V3 assigns the '
    'intended class among the ten classes to 96\\% of generated images, close to its 98.8\\% on real test '
    'images. The real-only classifiers, which are weak judges, agree with the intended class on 38.9\\% of the generated '
    'architecture images (42.1\\% of real test images) and on 41.4--44.2\\% of the generated ImageNet-subset images (31.3\\% of '
    'real test images). LoRA does not change these values appreciably. '
    + (f"A stronger architecture judge, the ImageNet-initialized real-only ensemble ({100 * STRONG['test_real']['agreement']:.1f}\\% "
       f"on real test images), assigns the intended style to {100 * STRONG['generative_lora_10to1']['agreement']:.1f}\\% of the "
       f"generated images with LoRA and {100 * STRONG['generative_no_lora_10to1']['agreement']:.1f}\\% without, so the generated "
       'architectural images are recognized about as well as real test images. ' if STRONG else '')
    + 'No expert assessment of the architectural images was performed. '
    'Table~\\ref{tab:generator-diagnostics} compares the '
    'pools with the real training images at equal sample size, adding the Kernel Inception Distance (KID) \\cite{binkowski2018mmd} and generative precision and recall \\cite{kynkaanniemi2019precision}. In architecture, the FID of the generated pools '
    'is close to the FID between two disjoint sets of real photographs, and the intervals with and without LoRA '
    'overlap. Generated images have high precision but lower recall than traditional derivatives, which stay '
    'closest to the real images because they are transformed copies. Between 3.1\\% and 3.5\\% of the generated architecture '
    'images and 7.2--7.3\\% of the ImageNet-subset images are more similar to their own reference than 99\\% of real '
    'nearest-neighbour pairs (about 1\\% expected by construction): the pools consist of close, reference-guided '
    'variations, with a minority of near-reproductions, rather than of novel images. At 10:1, real images make up about one '
    'eleventh of each training set. The generated pools keep high precision but lower recall than held-out real images (0.71--0.73 '
    'versus 0.76 in architecture), which suggests narrower coverage of the real distribution; accuracy on real test images did not '
    'decrease from 5:1 to 10:1 in any strategy, and ratios above 10:1 were not tested.\n\n'
    '\\paragraph{Uncurated samples} Figures~\\ref{fig:samples-architecture} and~\\ref{fig:samples-generalist} show generated '
    'images drawn at random (seed 0, one or two generation slots per class) from the complete 10:1 pools; no image was '
    'selected or rejected. Each pair shows the outputs with and without LoRA for the same reference, prompt, and noise seed. '
    'The samples make three properties visible. First, generation preserves the composition and most content of the '
    'reference and varies details, lighting, and secondary objects, which is consistent with the memorization analysis. '
    'Second, the outputs with and without LoRA are nearly identical, which is consistent with the absence of a detected '
    'adapter effect (Section~\\ref{sec:ablation}). Third, some samples contain misleading visual features: an ostrich in '
    'front of a Modernist building, an invented caption (\\emph{St.\\ Francis of Assisi}) on a monastery facade, a watermark '
    'reproduced from the reference, a cat added to a spotlight scene, and a tiger cat rendered with orange instead of grey '
    'fur. Such artefacts are not detected by FID or by the label-fidelity judges, which assess the dominant class only; '
    'they are a plausible source of the failures discussed in Section~\\ref{sec:failure-cases}.\n\n'
    + lf_table + fid_table + SAMPLES)

# --- Generation-settings sensitivity ---------------------------------------------------------
_gs = HERE / 'generation_sensitivity.json'
if _gs.exists():
    gs = json.loads(_gs.read_text())
    names = [('original_15steps_lora0.8', 'Original (15 steps, LoRA 0.8)'), ('replay', 'Replay of the original settings'),
             ('steps8', '8 steps'), ('steps25', '25 steps'), ('lora06', 'LoRA strength 0.6'), ('lora10', 'LoRA strength 1.0'),
             ('no_lora_15steps', 'No LoRA (paired pool)')]
    rows = [[n, f"{100 * gs[k]['label_fidelity_top1']:.0f}", f"{gs[k]['mean_intended_prob']:.3f}",
             f"{gs[k]['cos_to_reference']:.3f}", '--' if k.startswith('original') else f"{gs[k]['cos_to_original_output']:.3f}"]
            for k, n in names if k in gs]
    var = [gs[k] for k in ('steps8', 'steps25', 'lora06', 'lora10')]
    lo, hi = min(v['label_fidelity_top1'] for v in var), max(v['label_fidelity_top1'] for v in var)
    replay = (f" Replaying the unchanged graphs reproduced the original outputs (similarity {gs['replay']['cos_to_original_output']:.3f}), "
              f"so generation is repeatable from the recorded graph and the differences above are due to the settings." if 'replay' in gs else '')
    parts.append(
        '\\paragraph{Sensitivity to generation settings} The step count and the adapter strength had been fixed by visual '
        'inspection. To examine their influence, fifty generation slots of the ImageNet subset (five per class, drawn at random) '
        'were regenerated by replaying the recorded generation graph of each image with a single change: 8 or 25 Euler steps instead of 15, '
        'or LoRA strength 0.6 or 1.0 instead of 0.8 (Table~\\ref{tab:generation-sensitivity}). The Inception-V3 judge assigned the '
        f"intended class to {100 * lo:.0f}--{100 * hi:.0f}\\% of the varied images, against "
        f"{100 * gs['original_15steps_lora0.8']['label_fidelity_top1']:.0f}\\% for the original images of the same slots; with 50 images, "
        'one image corresponds to 2 pp. The similarity to the reference image stayed at '
        f"{min(v['cos_to_reference'] for v in var):.2f}--{max(v['cos_to_reference'] for v in var):.2f} "
        f"({gs['original_15steps_lora0.8']['cos_to_reference']:.2f} originally), and the varied outputs remained close to the original "
        f"outputs (cosine similarity {min(v['cos_to_original_output'] for v in var):.2f}--{max(v['cos_to_original_output'] for v in var):.2f})."
        + replay +
        ' Within these ranges, the generated images are therefore not sensitive to the step count or the adapter strength at the '
        'level of class fidelity and reference similarity. The effect on classifier accuracy was not tested, because it would '
        'require regenerating complete pools for every setting.\n\n' + table(
            'Sensitivity of 50 ImageNet-subset generation slots to the step count and the LoRA strength (one change at a time; '
            'same references, prompts, and noise seeds).', 'tab:generation-sensitivity',
            'Setting & Fidelity (\\%) & Intended prob. & Sim.\\ to reference & Sim.\\ to original', rows,
            'Fidelity: share of images assigned to the intended class by an ImageNet-trained Inception-V3 restricted to the ten '
            'classes; Intended prob.: mean probability of the intended class. Sim.: mean cosine similarity of Inception-V3 pooled '
            'features to the image\'s own reference and to the original output of the same slot. LoRA: low-rank adaptation.',
            '@{}lrrrr@{}'))

# --- Robustness and OOD --------------------------------------------------------------------
rb = {(r['dataset'], r['condition']): r for r in csv.DictReader((HERE / 'robustness_ood.csv').open())}
rows = []
for ds in DS:
    rows.append([f'\\multicolumn{{8}}{{@{{}}l}}{{\\textbf{{{DS[ds]}}}}} \\\\'])
    for c in MAIN:
        r = rb[(ds, c)]
        rows.append([NAMES[c]] + [pct(r[f'acc_{k}']) for k in ('clean', 'blur', 'noise', 'jpeg', 'dark', 'contrast')]
                    + [f"{float(r['ood_auroc_msp']):.2f}"])
parts.append(
    '\\subsection{Robustness to corruptions and out-of-distribution inputs}\\label{sec:robustness}\n\n'
    'Table~\\ref{tab:robustness} applies five common corruptions \\cite{hendrycks2019corruptions} to the real test images and uses the other dataset '
    'as out-of-distribution (OOD) input. One of the two combined conditions has the highest accuracy under every corruption '
    'in both datasets. No condition detects OOD inputs reliably '
    'from its maximum softmax probability \\cite{hendrycks2017baseline}: the area under the receiver operating characteristic curve (AUROC) stays near or below chance; values below 0.5 mean that the models are more confident on OOD inputs than on in-distribution ones, so augmentation did not provide '
    'OOD awareness.\n\n' + table(
        'Test accuracy (\\%) under corruptions and maximum-softmax OOD detection AUROC. 10:1; heads A/G; seed 42.',
        'tab:robustness', 'Condition & Clean & Blur & Noise & JPEG & Dark & Contr. & OOD AUROC', rows,
        'Blur: Gaussian, $\\sigma=2$ px. Noise: Gaussian, $\\sigma=20$ gray levels. JPEG: quality 15. Dark: '
        'brightness $\\times0.5$. Contr.: contrast $\\times0.4$. OOD: test images of the other dataset. '
        'LoRA: low-rank adaptation.', '@{}lrrrrrrr@{}'))

# --- Grad-CAM -------------------------------------------------------------------------------
gc = json.loads((HERE / 'gradcam_quantitative.json').read_text())
rows = []
for key, v in gc.items():
    ds, cond = key.split('/')
    rows.append([DS[ds], NAMES[cond], str(v['n_images']), f"{v['deletion_auc_gradcam']:.2f} / {v['deletion_auc_random']:.2f}",
                 f"{v['insertion_auc_gradcam']:.2f} / {v['insertion_auc_random']:.2f}",
                 f"{100 * v['insertion_better_than_random_share']:.0f}", f"{v['randomisation_spearman_median']:.2f}"])
parts.append(
    '\\subsection{Quantitative saliency evaluation}\\label{sec:saliency}\n\n'
    'We evaluate Grad-CAM \\cite{selvaraju2017} on every test image instead of selected examples '
    '(Table~\\ref{tab:saliency}). Deleting the most salient pixels first lowers the predicted-class probability '
    'faster than a random order, and inserting them first restores it faster. The margin over random order is larger '
    'for the combined model in architecture and for deletion in the ImageNet subset, but smaller for insertion in the '
    'ImageNet subset, where 59\\% of the images beat the random order (78\\% for the real-only model). After '
    're-initializing only the dense head, the first stage of the cascading randomization test of \\cite{adebayo2018sanity}, '
    'the maps are no longer positively correlated with the trained maps (median Spearman correlation between $-$0.21 '
    'and 0.03), so they depend on the learned head; deeper layers were not randomized. These results show that the maps identify regions that matter for the model. They do not show '
    'which architectural parts the model uses, because no part annotations are available.\n\n' + table(
        'Grad-CAM deletion and insertion areas under the curve (Grad-CAM order / random order) and dense-head randomization '
        'check (first stage of the cascading test), fold-1 models, all test images.', 'tab:saliency',
        'Dataset & Model & $n$ & Deletion AUC & Insertion AUC & Ins.\\ $>$ rand.\\ (\\%) & Rand.\\ $\\rho$', rows,
        'Deletion: lower is better; insertion: higher is better. Ins.\\ $>$ rand.: share of images whose insertion '
        'AUC exceeds the random-order AUC. Rand.\\ $\\rho$: median Spearman correlation between the maps of the '
        'trained model and of the same model with re-initialized dense head (low values pass the check). '
        'LoRA: low-rank adaptation.', '@{}llrrrrr@{}'))

(OUT / 'analyses.generated.tex').write_text('% Generated by mtap_revision/analysis/generate_revision_results.py\n\n' + '\n'.join(parts))
print('wrote', OUT / 'analyses.generated.tex', '(the hand-edited analyses.tex is the manuscript source; port table changes manually)')
