# Publication protocol v4: frozen global-head selection

The publication campaign uses protocol revision
`2026-08-25-lineage-safe-v4`. One classification head is selected for each
dataset/domain using external validation only. Test labels never participate in
head or cell selection.

## Frozen factorial universe

Before training, `scripts/materialize_publication_plan.py` verifies the
materialized datasets and writes one content-addressed selection plan. Each
domain contains exactly 18 cells and every cell contains exactly the seven heads
`A/B/C/D/E/G/H` (126 validation runs per domain):

- one real-only cell;
- traditional-only at 2:1, 5:1 and 10:1, using stored transformations;
- generative and combined at 2:1, 5:1 and 10:1, with LoRA;
- generative and combined at the same ratios, without LoRA;
- materialized 50/50 controls at total ratios 5:1 and 10:1.

The five frozen factors are `strategy`, `ratio`, `adapter_condition`,
`control_condition`, and `generation_pool_ratio`. A valid 50/50 control is
identified as `materialized_50_50` only when aggregate synthetic and traditional
counts are exactly equal and the total number of descendants is uniform by real
source. A 60/40 or other mixture cannot enter either control cell.

Traditional-only cells use stored transformations and
`augmentation_mode=none`. Main combined cells use stored synthetic images plus
dynamic traditional transforms (`augmentation_mode=traditional`). Consequently,
their contrast is a comparison of complete augmentation strategies, not an
isolated causal estimate of storage versus dynamic execution. Brightness and
contrast are disabled. The exact traditional recipe and implementation hashes
are required when materialized descendants are selected.

## Generation-pool contract

The plan freezes a derived contract hash before any classifier run. Across all
14 synthetic-bearing cells it verifies:

- one full 10:1 parent pool per adapter condition, with every controller/runtime
  execution cohort (`pool_id`) frozen, internally consistent and nested with
  the 2:1, 5:1 and 10:1 subsets;
- identical base-model, text-encoder and VAE hashes;
- an identical imported execution core or, when a retry-only controller
  revision was used, an identical recorded runtime stack for every paired
  LoRA/no-LoRA generation slot;
- exact LoRA/no-LoRA pairing by source, slot, noise seed, caption seed, prompt
  intent, guidance, steps, sampler and scheduler;
- exact reuse of synthetic records between generative and combined cells;
- strict nesting, 2:1 ⊂ 5:1 ⊂ 10:1;
- stable generation/workflow/checkpoint provenance within each execution
  cohort, retaining distinct controller hashes when a controller revision
  resumed a pool;
- stable class-to-LoRA checkpoint, training-config, training-inventory and
  outer-train fit-source mappings;
- hardlink builder identity, parent-manifest hash and output-content audit.

Any manifest or build-artifact change invalidates the plan hash and prevents a
launch. `scripts/generation_diagnostics.py` separately computes FID/IS only for
the two complete, equally sized paired 10:1 pools. The Inception weights file
and its expected SHA-256 are mandatory inputs; the output records the pairing
inventory hash and diagnostics-code hash.

## Validation-only selection

All 18×7 runs use `--defer-test-evaluation`. Internal folds use source-grouped
splits with held-out real roots only. When a fixed generator was trained on the
complete outer-training set, internal CV is explicitly reported as
`conditional_on_fixed_generator`; it is not described as end-to-end independent.
External validation and test remain real-only and disjoint from adapter fitting.

For each head, `select_global_head.py` computes unweighted means over all 18
external-validation cells and applies the exact lexicographic rule:

1. maximum mean validation accuracy;
2. maximum mean validation macro-F1 on an exact accuracy tie;
3. minimum head parameter count on an exact metric tie;
4. alphabetically smallest alias on a remaining tie.

No rounding or epsilon is used. The certificate binds all 126 validation
artifacts, checkpoint/state hashes, prediction CSV/NPZ hashes, the complete
factor matrix, four paired-analysis plan hashes, the generation-pool contract
and the Grad-CAM rights manifest.

## Test and sensitivity stage

After the certificate is frozen, every cell is evaluated with the globally
selected head, producing 18 primary cell results per domain. The remaining six
heads per cell are then evaluated only as post-selection sensitivity analyses,
giving all 18×7=126 test artifacts. They are never used to choose a test maximum.
The test stage reuses the validation-selected checkpoints and hash-verifies the
frozen validation predictions before and after test post-processing; it never
rewrites `predictions_val.csv` or `predictions_val.npz`.

The four predeclared exact-McNemar/BH families (α=0.05) contain 3, 6, 6 and 4
directed comparisons respectively: strategy, complementarity, LoRA and 50/50
controls. `scripts/aggregate_authorized_results.py` requires all 126 sensitivity
artifacts and exports head means/SDs, descriptive best-head ties, a flat 126-row
table and long confusion matrices. Primary claims remain selected-head only.

## Grad-CAM publication rights

Grad-CAM is restricted to the selected global head and at most four illustrative
test examples: up to two highest-confidence errors, up to two
highest-confidence correct cases, then lowest-confidence cases only to fill
remaining slots. Filtering happens before selection.

No image is authorized automatically. A non-empty allow-list entry must bind
the test `source_id`, image SHA-256, rights basis, an existing evidence file and
its SHA-256, plus a named human reviewer and UTC timestamp. Productive manifests
remain `entries=[]` until that manual evidence exists. With zero eligible cases,
the figure is safely omitted and the artifact records the omission and all
excluded identifiers. Sensitivity heads always have `gradcam_audit=null`.

## Canonical training settings

All cells use image size 224, batch size 32, at most 300 epochs, AdamW with
learning rate 3e-4 and weight decay 1e-4, random initialization, five folds and
seed 42. Early stopping monitors `val_loss` with patience 50 and `min_delta=1e-4`.
ReduceLROnPlateau uses factor 0.5, patience 15 and minimum LR 1e-6. The historical
minimum-LR stagnation stop counts only epochs at the minimum LR and uses patience
15. Inputs are fixed to Pillow uint8 preloading and
`PIL.Image.Resampling.BILINEAR`; alternate loaders are rejected.
