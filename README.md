# Combining Diffusion-Based and Traditional Augmentation for Data-Scarce Visual Classification

Code for the experiments of the manuscript
*Combining Diffusion-Based and Traditional Augmentation for Data-Scarce Visual
Classification: A Controlled Study of Scale and Class-Specific Adaptation*,
under revision at Multimedia Tools and Applications (manuscript MTAP-D-26-03239).

The framework augments small image-classification datasets by combining
**diffusion-based synthesis** (FLUX.2 [klein] with a per-class LoRA adapter,
reference-guided generation) with **traditional geometric augmentation**
(rotation, translation, shear, zoom and horizontal flip; no brightness or
contrast), and trains an **EfficientNetV2B0 classifier from scratch** to
isolate the effect of augmentation. The corrected campaign tests whether the two
augmentation families provide complementary predictive value; causal conclusions
are not assumed before the leakage-safe reruns are complete.

## Repository contents
- `efficientnetv2b0_kfold_runner.py` — main k-fold training/evaluation runner.
- `lineage_cv.py` — strict lineage-manifest validation, leakage audit and
  `StratifiedGroupKFold` planning without importing TensorFlow.
- `lineage_manifest.schema.json` — machine-readable manifest schema.
- `select_global_head.py` — selects one head per domain from external validation
  averaged over every predeclared factorial cell; test metrics are not used.
- `paired_prediction_statistics.py` — exact McNemar tests with Benjamini--Hochberg
  correction after explicit `source_id` alignment of audited test predictions.
- `run_all_experiments.py`, `run_all_efficientnetv2b0_variants.py`,
  `run_all_experiments_supervisor.py`, `run_rerun_queue.py` — experiment drivers.
- `build_controlled_mix_dataset.py` — builds the augmented (mixed) datasets at the
  controlled added-to-real ratios (2:1, 5:1, 10:1), using only hardlinks and
  requiring exact traditional recipe/implementation hashes.
- `materialize_traditional_pool.py` — deterministically materializes ten stored
  traditional descendants per real source with seed, recipe, code and software
  provenance; brightness and contrast are disabled.
- `scripts/materialize_publication_plan.py` — validates both 18-cell dataset
  universes and freezes all 18×7 validation/test job paths, four paired-test
  plans, an empty-by-default rights allow-list and the generation-pool contract.
- `scripts/generation_diagnostics.py` — FID/IS for exactly two paired full 10:1
  LoRA/no-LoRA pools using an explicitly hash-frozen Inception weights file.
- `scripts/aggregate_authorized_results.py` — requires all 18×7 post-selection
  test artifacts and exports selected-head primary results plus all-head
  sensitivity summaries and confusion matrices.
- `scripts/` — ancillary analysis. Legacy test-max report generation is blocked
  by default; Grad-CAM refuses checkpoints lacking the corrected v4 audit/hash
  and human-verified publication-rights evidence.
- `*.ipynb` — notebooks per augmentation strategy (original / traditional /
  generative / generative+traditional).
- `experiment_suites/` — experiment configurations.
- `requirements_tf.txt`, `requirements_tf_wsl_gpu.txt` — Python dependencies
  (TensorFlow; the WSL/GPU variant for CUDA).

## Reproducing
1. Install dependencies: `pip install -r requirements_tf.txt` (or
   `requirements_tf_wsl_gpu.txt` for GPU on WSL).
2. Materialize the audited 10:1 traditional pool, then construct the 18 cells
   per domain with `build_controlled_mix_dataset.py`. Store publication pools on
   D: (WSL `/mnt/d`) and checkpoints under `/home/guga`; the publication plan
   rejects C:/A: pool dependencies.
3. Freeze the complete campaign with `scripts/materialize_publication_plan.py`.
   All 18 datasets must already exist; the command refuses placeholder cells.
4. Run the emitted 18×7 validation jobs, freeze one global head per domain with
   `select_global_head.py`, and only then run the emitted test/sensitivity jobs.

### Required lineage manifest

Corrected runs require a schema-v2 `lineage_manifest.json` in each dataset root (or an
explicit `--lineage-manifest` when invoking the main runner). Every image must be
mapped to a real `source_id`; synthetic records must also identify a generation
run and that run's complete `generator_fit_source_ids`. LoRA runs must also match
the adapter registry's class, checkpoint SHA-256 and fit-source set. Fold-specific LoRAs/generations use
the run field `validation_fold`, so their images enter only the intended fold.
The runner does not infer ancestry
from filenames. It splits real source groups with `StratifiedGroupKFold`, includes
descendants only for training groups, and uses only held-out real roots for fold
validation/early stopping. Fixed external validation and test splits must remain
real-only.

If a fixed generator/LoRA was fitted on the complete outer training split, the
audit records its overlap with each internal fold validation set and labels the
protocol `conditional_on_fixed_generator`; it does not claim end-to-end fold
independence. This conditional protocol is allowed by default because the
classifier partitions remain lineage-disjoint. Use
`--strict-generator-fold-isolation` to require fold-specific generator artifacts
and reject any such internal overlap. In both modes, any generator-fit overlap
with fixed external validation or test sources is fatal.

Audit a manifest without importing TensorFlow or starting training:

```bash
python lineage_cv.py --dataset-root DATASET --manifest DATASET/lineage_manifest.json \
  --output-dir AUDIT_OUTPUT --n-splits 5 --seed 42
```

For a dataset that has been independently verified to contain only real images,
an operator can explicitly initialize the manifest with
`--create-all-real-manifest`. Do not use that option for augmented datasets.
`--allow-legacy-ungrouped-cv` exists only to reproduce historical file-level
folds and those outputs are marked scientifically non-equivalent.

See `GLOBAL_HEAD_SELECTION_PROTOCOL.md` for the dataset-level head-selection
step that must be frozen before consulting test labels.

### Statistical and explainability policy

The four predeclared paired families use exact McNemar tests with BH correction
at α=0.05. The selected head supplies 18 primary test results per domain. The
other heads are evaluated only afterward as a complete 18×7 sensitivity grid;
descriptive test maxima never become the selection rule.

Grad-CAM is illustrative and restricted to the selected head. An allow-list
entry must bind source/image hashes, a rights-evidence file/hash and a named
human review with UTC timestamp. Productive manifests remain `entries=[]` until
that evidence exists, so Grad-CAM is safely omitted by default. Sensitivity
heads always have `gradcam_audit=null`.

### Canonical v4 environment

Protocol `2026-08-25-lineage-safe-v4` fixes TensorFlow 2.21.0, Keras 3.13.2,
NumPy 2.4.3 and SciPy 1.17.1 through the requirements files. Images are loaded
as Pillow uint8 arrays and resized with `PIL.Image.Resampling.BILINEAR`; alternate
input backends are rejected. Early stopping uses patience 50, LR reduction uses
patience 15/minimum 1e-6, and the restored minimum-LR stagnation stop uses
patience 15. Internal grouped CV is explicitly labelled
`conditional_on_fixed_generator` whenever the fixed generator was fitted on the
complete outer-training split.

## Data
- **Synthetic images and derived artifacts** (accuracy tables, FID/IS, reports):
  archived on Zenodo — https://doi.org/10.5281/zenodo.20754307 (all versions; version 2.0: https://doi.org/10.5281/zenodo.25877780).
- **Real architectural images**: sourced from third-party websites and therefore
  **not redistributed here**; their sources are described in the Zenodo record.
- **Generalist (ImageNet) subset**: the ten ImageNet validation classes used are
  listed in the paper; images are governed by the ImageNet terms of use and are not
  redistributed.

Diffusion generation was performed with FLUX.2 [klein] via ComfyUI; the API graphs are in `generation/workflows/`,
the ai-toolkit adapter configurations in `generation/lora_configs/`, and the generation drivers in `generation/scripts/`.

## Citation
> G. H. M. Dias, Y. de A. M. Barbosa, T. G. do Rêgo. Combining Diffusion-Based and
> Traditional Augmentation for Data-Scarce Visual Classification: A Controlled
> Study of Scale and Class-Specific Adaptation. Under revision at Multimedia
> Tools and Applications, 2026.

## License
MIT — see [LICENSE](LICENSE).

## MTAP revision (R2) materials

* `generation/workflows/` - ComfyUI API graphs extracted from generated PNGs (FLUX.2 [klein] 9B FP8, Euler, Flux2Scheduler 15 steps, 1024x1024, guidance 2.0 architecture / 4.0 ImageNet subset, Florence-2 `detailed_caption`, ReferenceLatent, LoRA strength 0.8 model / 1.0 CLIP). Per-image values (reference file, seeds, caption) are recorded in the lineage manifests on Zenodo.
* `generation/lora_configs/` - ai-toolkit configurations of all 15 class adapters (FLUX.2-klein-base-9B, rank/alpha 16 linear and conv, AdamW8bit, lr 1e-5, 3,000 steps).
* `generation/scripts/` - generation drivers, including the class-name-only ablation client (`gen_promptonly.py`).
* `revision_protocol.py`, `revision_training.py`, `revision_extension.py`, `scripts/run_revision_campaign.py` - frozen plan and supervisor of the revision experiments (factorial, five seeds, ImageNet initialisation, RandAugment/AugMix/MixUp/CutMix baselines).
* `ablation_promptonly.py` - class-name-prompt-only ablation (cells, plan, training).
* `analysis/` - frozen test inference and every revision analysis (calibration, same-building audit, label fidelity, generator diagnostics, robustness/OOD, Grad-CAM metrics, factorial/seeds/baselines tables).
