# GLO-NCA Cascade

**GLO-NCA** (Global Context-Aware Neural Cellular Automata) for brain-tumour segmentation
on BraTS with multi-modal MRI fusion. This repository is the training package (configs, resumable
training, evaluation, figures, CI) and its GCP tooling. It holds two model versions:

| Version | Architecture | Parameters | BraTS 2023 validation (lesion-wise Dice) | Weights |
|---|---|---|---|---|
| **GLO-NCA v1** (reported model) | two-level cascade 48³ → 96³ with channel (SE) and spatial gating blocks | 30,138 | **0.828** (submission 9783550) | release v1.1.0 |
| GLO-NCA v2 (extension) | three-level cascade 24³ → 48³ → 96³ with SE, spatial gate and an attention-pooled global-context block (`brats2021_res96_glonca.yaml`) | 52,248 | 0.824 (submission 9785636) | release v2.0.0 |

The context and fusion comparisons below (local-only, T1ce-only) were run on one- and two-level models
of the v1 family (releases v1.1.0 and v1.2.0), not on v2. See `docs/results/README.md` for the evidence.

## Contributions of this work

The package started from an existing neural cellular automata framework (see `LICENSE`). The following
are contributions of this work:

| Area | This work |
|---|---|
| Model | The GLO-NCA cell: squeeze-and-excitation channel recalibration and a spatial gate in every NCA cell, with a two-level 48³ → 96³ cascade (v1); v2 adds an attention-pooled global-context block and a third, 24³ level |
| Multi-modal input | Fusion of T1, contrast-enhanced T1, T2 and FLAIR as input channels of the cell state |
| Training recipe | BraTS 2021 pipeline: foreground crop and resampling, brain-mask normalisation, focal Tversky + BCE loss over every region, ET-centred training crops, EMA weights with matching selection, augmentation |
| Evaluation | Full-resolution scoring with a shared nested decoder, surface HD95 in named conventions, validation-tuned post-processing, lesion-wise Dice and HD95 in the BraTS 2023 form, and submission to the official BraTS 2023 Synapse evaluation (mean lesion-wise Dice 0.828) |
| Analysis | Comparisons without context and without multimodal fusion on BraTS 2023, paired patient-level statistics, knock-out, global-context attention and false-positive analyses, receptive-field and perturbation analyses, cost benchmark |
| Engineering | Installable package, resumable cloud training, reproducibility safeguards (hashes, provenance, preflight), unit and synthetic pipeline checks, an equivalence test against the original script, and the published weights |

## Research questions

1. **Accuracy at a small size.** How accurately does a two-level NCA cascade with about 30,000
   parameters (v1; v2: three levels, about 52,000) segment adult glioma (WT, TC, ET) on multi-parametric MRI, measured with the official
   lesion-wise Dice on the BraTS 2023 validation set on Synapse (219 cases)?
2. **Information transport.** How far does information travel in the model, and how do accuracy and run
   time depend on the number of NCA steps? `glo-analyze erf`, `perturb` and `steps`.
3. **Cost and inference choices.** What does the model cost to run, and how much accuracy comes from the
   stochastic ensemble, flips and post-processing rather than the architecture? `benchmark.py` and
   `glo-analyze decompose`.

The historical experiments use a single training seed. The current three-level configs specify
seed 42 and a fixed split; the full-model internal result is documented below; the study has no three-level ablations. Larger
models are compared through their published results on the BraTS 2023 adult glioma validation set, not
retrained. Data: BraTS 2021 adult glioma for training; BraTS 2023 adult glioma validation for the evaluation.

## GLO-NCA v2: three-level extension

The v2 configs are explicitly three-level: 24^3 -> 48^3 -> 96^3,
kernels 7/7/3, and steps [20, 20, 20]. A completed local full-model run has been checked for artifact consistency: internal test
mean Dice 0.8604 over 189 cases. See [v2 evidence](docs/results/v2/README.md).
BraTS 2023 submission 9785636 (author-confirmed v2) has mean lesion-wise Dice
0.8241 and HD95 21.65 mm over 219 cases.

`brats2021_res96_glonca.yaml` is the v2 config (52,248 parameters; internal test Dice 0.8604, BraTS 2023
lesion-wise Dice 0.8241, submission 9785636). `brats2021_res96_fixed.yaml` is its shared three-level recipe.
The base YAMLs and `res96`, `res96_aug`, `res96_long` are explicitly historical two-level
compatibility recipes, not the current study entry points. One-/two-level support remains
necessary to load released runs and verify backward compatibility.

## GLO-NCA v1 and v2 on BraTS 2023 validation

Both models were scored by the organisers on the same 219 validation cases. They are different
architectures (v1: two levels, 30,138 parameters, release v1.1.0, submission 9783550; v2: three levels,
52,248 parameters, submission 9785636), so the comparison is between model versions, not a matched ablation.

| Lesion-wise Dice (ranking metric) | WT | TC | ET | Mean |
|---|---|---|---|---|
| GLO-NCA v1 (two levels) | 0.879 | **0.831** | 0.775 | **0.828** |
| GLO-NCA v2 (three levels) | 0.879 | 0.803 | **0.790** | 0.824 |

| Lesion-wise HD95 (mm, lower is better) | WT | TC | ET | Mean |
|---|---|---|---|---|
| GLO-NCA v1 | 17.51 | **20.31** | 30.54 | 22.79 |
| GLO-NCA v2 | **15.79** | 22.84 | **26.32** | **21.65** |

The third level improves the enhancing tumour (+0.015 Dice, -4.2 mm HD95) and the whole-tumour HD95,
but the tumour core is lower (-0.028 Dice), so the mean lesion-wise Dice is 0.004 below v1. On the
internal BraTS 2021 test set (189 cases) v2 reaches mean Dice 0.860, against 0.878 for v1. In 11 of the 219 cases the lesion-wise whole-tumour Dice is more than 0.3 below the legacy
whole-tumour Dice, each with one missed whole-tumour lesion; this is consistent with the validation-tuned
whole-tumour component filter (ratio 0.2) removing a small second lesion, but it was not isolated in an ablation.

## Historical BraTS 2023 validation (not v2 results)

Submission 9783550 is linked in release v1.1.0 to the two-level, 30,138-parameter
model, without the added attention-pooled global block. The historical pipeline uses
ensemble x4 plus flips, thresholds 0.65/0.65/0.60, component clean-up 400/25/400 voxels,
and original-resolution scoring of 219 BraTS 2023 validation cases.

| Metric | WT | TC | ET | Mean |
|---|---|---|---|---|
| Lesion-wise Dice | 0.879 | 0.831 | 0.775 | 0.828 |
| HD95 (mm) | 6.37 | 9.41 | 22.98 | 12.92 |
| Lesion-wise HD95 (mm) | 17.51 | 20.31 | 30.54 | 22.79 |
| Sensitivity | 0.921 | 0.869 | 0.840 | |
| Specificity | 0.999 | 0.999 | 0.999 | |

**Historical context comparison.** Submission 9785335 is the released single-level,
10,272-parameter no-block model, compared with the two-level full model (9783550).
Both use their own validation-tuned thresholds, ensemble x4 plus flips, full resolution,
and no ET relabelling. This is not a matched ablation or proof of strict locality.

| Lesion-wise Dice (BraTS 2023 ranking metric) | With context | No explicit context blocks | Improvement |
|---|---|---|---|
| WT | **0.879** | 0.647 | +0.232 |
| TC | **0.831** | 0.750 | +0.081 |
| ET | **0.775** | 0.723 | +0.052 |
| **Mean** | **0.828** | 0.707 | **+0.121** |

| Lesion-wise HD95 (mm, lower is better) | With context | No explicit context blocks | Reduction |
|---|---|---|---|
| WT | **17.51** | 110.79 | 6.3× |
| TC | **20.31** | 49.64 | 2.4× |
| ET | **30.54** | 53.85 | 1.8× |
| **Mean** | **22.79** | 71.43 | **3.1×** |

| Boundary errors and false lesions | With context | No explicit context blocks |
|---|---|---|
| WT HD95, mean | **6.37 mm** | 20.62 mm |
| Cases with WT HD95 > 20 mm | **15** | 65 |
| False whole-tumour lesions, total | **7** | 209 |
| False ET lesions, total | **13** | 72 |

The historical comparison changes SE, spatial gating, coarse processing and model capacity;
neither arm contains the added attention-pooled global block. It does not isolate that block. Paired over the 199 patients,
the full model raises
the mean lesion-wise Dice by 0.126 (95% CI 0.102–0.150, p = 8.8 × 10⁻²¹) and lowers the mean
lesion-wise HD95 by 49.8 mm (95% CI 40.0–59.9 mm, p = 4.0 × 10⁻²¹), improving 162 of 199 patients.
It nearly eliminates spurious detections: 7 false whole-tumour lesions across all 219 cases,
against 209 without context.

In the historical evaluation: the lesion-wise Dice for the whole tumour is at least 0.5 in
204 of 219 cases, and fewer than one false-positive whole-tumour lesion occurs per 30 cases. Per-case
scores of GLO-NCA with predicted volumes: `docs/results/brats2023_validation_per_case.csv`.

**Historical multimodal comparison (two levels).** The same validation set, scored by the organisers: GLO-NCA
with all four sequences (submission 9783550) against a variant that receives contrast-enhanced T1
only (submission 9785340; the T1, T2 and FLAIR input slots kept empty). The released configs describe
two levels with SE and spatial gating, without the attention-pooled global block.

| Lesion-wise Dice | Four sequences | T1ce only | Improvement |
|---|---|---|---|
| WT | **0.879** | 0.741 | +0.138 |
| TC | **0.831** | 0.775 | +0.056 |
| ET | 0.775 | 0.775 | on par |
| **Mean** | **0.828** | 0.764 | **+0.064** |

| Lesion-wise HD95 (mm, lower is better) | Four sequences | T1ce only | Reduction |
|---|---|---|---|
| WT | **17.51** | 35.02 | 2.0× |
| TC | **20.31** | 32.49 | 1.6× |
| ET | **30.54** | 32.84 | 1.1× |
| **Mean** | **22.79** | 33.45 | **1.5×** |

The historical four-sequence model improves the reported whole-tumour metrics. Paired over the 199 patients, it
raises the mean lesion-wise Dice by 0.065 (95% CI 0.047–0.084, p = 1.4 × 10⁻¹⁹), improving 173 of 199
patients, and lowers the mean lesion-wise HD95 by 10.6 mm (p = 4.1 × 10⁻¹⁴). The gain is concentrated
where it is expected: the whole tumour (+0.136 lesion-wise Dice), whose peritumoral oedema is visible
mainly on T2 and FLAIR, while the enhancing tumour, defined by contrast enhancement on T1ce, is
segmented equally well by both models. Cases with a whole-tumour HD95 above 20 mm fall from 33 with
T1ce alone to 15 with all four sequences.

**Training-recipe difference.** GLO-NCA v1 was trained with the original recipe (patch positions drawn with probability 0.7 from patches that contain ET; loss on regions present in the patch; BCE on probabilities; best epoch chosen by validation of the live weights while the EMA weights were saved; internal scores from independently decoded region masks). The local-only and T1ce-only models were trained with the later corrected recipe (ET-centred crops with probability 0.5, brain-mask normalisation, loss on every region, BCE on logits, EMA-based selection, nested decoding). The BraTS 2023 comparisons with v1 therefore differ in the training and inference recipe as well as in the architecture or input.

## Model

| | |
|---|---|
| Cascade | GLO-NCA v2: 3 NCA levels, 24³ → 48³ → 96³ (`model.levels: 3`); GLO-NCA v1: 2 levels, 48³ → 96³ |
| NCA cell | 24 channels, hidden 128, v2: 20 + 20 + 20 steps (v1: 20 + 20), update probability 0.4 (config `fire_rate`/`skip_prob` 0.6 is the skip probability), dropout 0.1, v2 kernels 7 / 7 / 3 (v1: 7 / 3) |
| Context blocks | squeeze-and-excitation (global over channels) + local 7×7×7 spatial gate in every cell + attention-pooled global-context block (`model.use_global`, on in GLO-NCA), added to the hidden layer after normalisation |
| Fusion | T1, T1ce, T2 and FLAIR stacked as input channels; coarse features fused into the fine level |
| Data | foreground crop, cubic resize, nonzero z-norm, random 48³ training crops (ET-centred in the corrected recipe), augmentation |
| Loss | focal Tversky + BCE (β 0.75, γ 1.33, CE weight 0.5), optional per-region weights |
| Optimiser | AdamW, LR 1.6e-3 → 1e-5 per-step cosine, element-wise gradient clip ±1 |
| Weights | EMA 0.999; the best validation epoch is kept as `best.pth` |

The base configs reproduce the original Kaggle v7 script exactly (`legacy/kaggle/kaggle_v7.py`);
`tests/test_equivalence.py` runs both and compares losses, validation and test metrics.
GLO-NCA v1 uses `configs/experiments/brats2021_res96_long.yaml`.

## Layout

```
glo_nca/                  the package (pip install -e .)
  model.py                GLO-NCA cell: perception, SE, spatial gate, optional global block
  agent.py                cascade agent: coarse-to-fine inference, loss, optimiser step
  losses.py               focal Tversky + BCE loss
  metrics.py              IoU and HD95 (voxel and surface)
  config.py               YAML to settings
  data.py                 BraTS dataset (crop, resize, normalise, cache, patches, augmentation), split
  experiment.py           experiment state: config, split and train/val/test mode
  trainer.py              training loop, EMA, best-model selection, early stopping, final test
  evaluation.py           Dice / IoU / HD95, final decoder, threshold tuning, full-resolution scoring
  checkpoint.py           full checkpoints for exact resume
  reporting.py, plots.py  results JSON, per-case CSV, publication figures
  cli/                    command-line tools (also installed as glo-* commands)
train.py, evaluate.py     thin wrappers so the tools also run from a checkout without installing:
predict.py, ...           train, evaluate, predict, make_figures, compare_runs, benchmark, analyze
configs/                  base recipes; configs/experiments/ inherit and extend them
reproduce.sh              reproduce the GLO-NCA v1 test scores from the released weights (v1.1.0)
legacy/kaggle/            the original Kaggle scripts (v4-v7); they run against tag kaggle-v7-reference
tests/                    unit checks, pipeline test, v7 equivalence test, synthetic data generator
docker/, cloud/           training image; GCP scripts and systemd units
docs/results/             historical scores and release-backed architecture mapping
.github/workflows/        CI: unit and pipeline tests on every push, v7 equivalence weekly
```

## Install

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # or the CPU index
pip install -e .                    # the package and the glo-train, glo-evaluate, glo-predict,
                                    # glo-figures, glo-compare, glo-benchmark and glo-analyze commands
pip install -r requirements.lock    # optional: the exact versions behind the published weights
```

## Reproduce GLO-NCA v1 (release v1.1.0)

The weights, resolved configuration and patient split of GLO-NCA v1 are published as release
[v1.1.0](https://github.com/Muhammadwaqas1234/GLO-NCA/releases/tag/v1.1.0), with their SHA-256 hashes in `SHA256SUMS`:

| File | SHA-256 |
|---|---|
| `best.pth` | `94aff4cc8d19ac3b7cd04d22c81f4394d704f861a4c26107ab755974e4a1dc25` |
| `config.yaml` | `bd1c3ae1b6850ffcf6211eed8c262cee817c41b9bd1a4f606129fc02871b911e` |
| `split.json` | `330f554a569710951e21b95394a458a8e03607d517001be916cd63a689ee8027` |

```bash
./reproduce.sh /path/to/BraTS2021
```

downloads the three files and `SHA256SUMS` from the release (or uses them if present in
`release/glo-nca-brats2021-res96/`), refuses files whose hashes do not match, scores the 189 test
patients with the reported setting (ensemble x4 + flips, thresholds 0.65/0.65/0.60, clean-up
400/25/400, full resolution, BraTS empty-region rule, independent region masks, surface HD95 in the
medpy convention) and checks Dice within ±0.01 and HD95 within ±0.5 mm of the values recorded with
release v1.1.0, with all 189 cases scored; the historical ensemble passes were not seeded. See the release notes of v1.1.0 for the model's
data, intended use and limitations.

## Train locally

```bash
pip install -e .                    # install torch first from the CUDA index
python train.py --config configs/experiments/brats2021_res96_glonca.yaml --data-root /path/to/BraTS2021
python train.py --resume experiments/<run-id> --data-root /path/to/BraTS2021
python train.py --config configs/experiments/brats2021_res96_glonca.yaml --data-root /path/to/BraTS2021 --stop-after-epoch 10
```

Each run writes to `experiments/<run-id>/`: `config.yaml`, `split.json`, `train.log`,
`history.csv`, `status.json`, `last.pth` (every epoch, for resume) and `best.pth`
(EMA weights of the best epoch). The final test adds `results.json`, `test_per_case.csv`
and `figures/` (training curves, test summary, per-case Dice, example segmentations).

## Configuration options

All are off by default, so the base configs reproduce the v7 recipe; experiment configs
switch them on through `base:` inheritance, and `--override section.key=value` sets any value.

| Setting | Effect |
|---|---|
| `model.input_size` | working resolution, e.g. `[[48,48,48],[96,96,96]]` |
| `data.augment` | training-only flips, in-plane 90-degree rotations and intensity jitter |
| `data.cache` | `memory`, `disk` (low RAM, shared by workers) or `none` |
| `loss.tversky_beta`, `loss.region_weights` | recall/precision balance and loss weight per region |
| `training.val_every` | validate every N epochs (always on the last and the pause epoch) |
| `training.early_stop_patience`, `early_stop_min_delta` | stop when validation stops improving |
| `evaluation.tune_thresholds` | per-region threshold and clean-up size, chosen on validation |
| `evaluation.full_resolution` | score in the original scan space |
| `evaluation.brats_empty` | BraTS scoring of absent regions |
| `experiment.split_seed` | fixed split, so runs with other seeds can be ensembled |
| `model.use_se`, `model.use_spatial` | channel SE block and local spatial gate, each on or off |
| `model.levels` | Current study: explicit 3. Missing keys in historical configs infer the level count from `steps`; 1/2 remain supported for released checkpoints. |
| `model.use_global` | attention-pooled global context (GCNet form), added to every voxel's hidden layer after normalisation |
| `model.update_prob` | probability that a cell updates per step; `fire_rate` (synonym `skip_prob`) is the skip probability (0.6 = 40% update) |
| `loss.all_regions` | score every region, also when its target is empty, so false positives are penalised |
| `training.validate_ema` | select the best epoch on the EMA weights that `best.pth` saves |
| `data.crop_et_prob` | share of training crops centred on enhancing tumour, at the crop that is trained on |
| `evaluation.nested_regions` | score the final nested masks (TC includes ET, WT includes TC), as written by `predict.py` |
| `evaluation.surface_hd95`, `evaluation.hd95_convention` | surface HD95 in mm from each scan's spacing; convention `medpy` (pooled percentile) or `max_directed` (larger directed percentile) |
| `model.norm` | `batch` (BatchNorm over the volume) or `layer` (per-voxel, strictly local update) |
| `loss.bce_logits` | BCE computed on logits instead of clamped probabilities |
| `data.brain_mask` | one brain mask (any modality non-zero) for resizing and normalisation |
| `data.et_labels` | labels counted as enhancing tumour (default 3 and 4); unknown labels stop loading |
| `training.amp` | `bf16`: autocast the training forward pass to bfloat16 (loss in float32) |
| `training.grad_checkpoint` | recompute each NCA step in the backward pass: less memory, identical gradients |
| `evaluation.case_seed` | seed the stochastic inference passes per case, so predictions repeat exactly |
| `data.legacy_patchify` | the old dataset-stage patch (working size, so it never moves); kept on only to reproduce earlier runs |
| `training.log_live_and_ema` | validate both the live and the EMA weights and record both |
| `training.persistent_workers` | keep data-loader workers alive across epochs (a resumed run is then not bit-identical to an uninterrupted one) |
| `data.modalities` | the input modalities in channel order; `none` keeps an input slot empty |
| `data.split_by_patient` | keep all scans of one patient in the same split (identical split for BraTS 2021) |

`configs/experiments/brats2021_res96_fixed.yaml` switches the corrections above on and freezes one
evaluation protocol (ensemble ×4 + flips with case seeds, validation-tuned
thresholds, full resolution, BraTS empty rule, nested masks, surface HD95 in the medpy convention,
150 epochs without early stopping). GLO-NCA v1 was trained with the original recipe; GLO-NCA v2
builds on this configuration with a loss on every region, EMA-based checkpoint selection,
ET-centred training crops, a third cascade level and the attention-pooled global-context block.

## Train GLO-NCA

```bash
python train.py --config configs/experiments/brats2021_res96_glonca.yaml --data-root /path/to/BraTS2021
```

## Evaluate and ensemble

```bash
python evaluate.py --run experiments/<run-id> --data-root /path/to/BraTS2021 \
    --tune-thresholds --full-resolution --brats-empty
python evaluate.py --run experiments/<run-id> --data-root /path/to/BraTS2021 --splits test \
    --full-resolution --brats-empty --hd95-surface --thresholds WT=0.65,TC=0.65,ET=0.6
python evaluate.py --run experiments/<run-a> --run experiments/<run-b> --run experiments/<run-c> \
    --data-root /path/to/BraTS2021 --tune-thresholds --full-resolution
```

**Final-model post-processing.** For the final GLO-NCA results, `--postprocess-search` chooses extra
post-processing on the validation split only, after the thresholds, one step at a time and only when it
raises the mean lesion-wise Dice (the BraTS 2023 ranking metric): keeping the whole-tumour components of
at least a fraction of the largest one, filling holes in the tumour core, and an ET relabelling rule.
The test split is scored once, with and without it (`test_without_postprocess`), and the chosen steps
are written to the evaluation spec. Comparisons between models use the results without this step.
`--tta-flips 8` uses every combination of axis flips.

```bash
python evaluate.py --run experiments/<glo-nca> --data-root /path/to/BraTS2021 --postprocess-search     --tta-flips 8 --lesion-wise --output experiments/<glo-nca>/evaluation_final.json
python predict.py --run experiments/<glo-nca> --input /path/to/BraTS2023-validation --output submission     --tta-flips 8 --thresholds <tuned> --min-component <tuned>     --postprocess experiments/<glo-nca>/evaluation_final.json
```

Scoring options, including threshold tuning and clean-up, default to the run's own `evaluation:`
section; flags override them and `--legacy` gives the original scoring (working grid, v7 empty rule,
independent masks, voxel HD95). The settings after all overrides form one specification that drives
the run and is written to the progress file and the output. Final scores report, per region, the
number of cases, the cases with a defined HD95 (the HD95 mean is conditional on them) and the missed
and false-positive cases; the per-case CSV has each case's HD95 and its status. Without tuning, cases are scored one at a time into a
progress file, so an interrupted evaluation resumes where it stopped; the file is tied to the
checkpoint, config, split, the data files (names, sizes, modification times), the metric version, the
code (including uncommitted changes) and the options, and a resume with any of them changed is refused. Ensemble members must share
`split.json` and every input setting; their predictions are aligned by case ID. `predict.py` keeps an
equivalent identity for its output folder.

`compare_runs.py` compares runs on the same test cases (difference B minus A, patient-level: the scans
of a patient are averaged first). It reports a 95% bootstrap interval over patients, a Wilcoxon test
and Holm correction for WT/TC/ET; several seeds per arm are given as comma-separated lists, and
`--contrast NAME=A::B` (repeatable) adds Holm correction across a family of contrasts. Inputs scored
under different rules, or without a recorded scoring specification, are refused unless
`--allow-mixed-specs` is given. Inference cost is measured with
`python benchmark.py --run experiments/<run-id> [--device cpu]`.

`analyze.py` adds the analyses of a trained run:

| Command | Purpose |
|---|---|
| `decompose` | the same seeded passes scored after each inference stage (single pass, ensemble, flips, thresholds, clean-up, ET rule) at full resolution, plus how well pass and flip spread flag poor cases |
| `steps` | accuracy and latency for other NCA step counts |
| `erf` | effective receptive field from input gradients, at a fixed tumour voxel per case, over several cases |
| `perturb` | effect of noise placed at a set distance from the predicted tumour boundary |
| `knockout` | switches off one context mechanism of the trained model at inference (global block, SE, spatial gate, coarse levels, all) and scores the cases |
| `attention` | share of the global-context attention on the tumour per level, against its volume share, with example maps |
| `fpdist` | false-positive tumour components of saved predictions: count, volume and distance to the tumour |
| `figures` | HD95 box plots of several runs and example cases chosen at fixed quantiles of the HD95 difference |
| `modalities` | leave-one-modality-out at inference |
| `manifest` | every case with its split, labels, region volumes and ET presence |
| `preflight` | data checks before training: files, shapes, co-registration, spacing, finite values, labels, duplicates |
| `overlap` | evaluated cases found in the run's training or validation split, from an official ID mapping table; fails when any case is unmapped |

Every start or resume of a run records its commit, uncommitted changes, Docker image, software
versions and GPU in `run_info.json`; a resume whose config changed is refused unless
`--allow-config-change` is given, and the changes are recorded.

## Train on GCP

Copy `cloud/config/gcp.env.example` to `cloud/config/gcp.env` and fill it in, then:

```bash
./cloud/scripts/start_vm.sh                      # from your machine
./cloud/scripts/setup_gcp.sh                     # on the VM: checkout and image build
./cloud/scripts/run_training.sh --config configs/experiments/brats2021_res96_glonca.yaml \
    --data-root /data/brats2021 --auto-stop --keep-alive
./cloud/scripts/status.sh                        # progress
./cloud/scripts/watchdog.sh                      # from your machine: restart after Spot preemptions
./cloud/scripts/restarter.sh create              # or in the cloud: Cloud Scheduler starts a stopped VM every 10 min
```

Runs are synced to `gs://<bucket>/experiments/<run-id>/` every 5 minutes. With
`--keep-alive` a restarted VM resumes the run from its last epoch; `watchdog.sh` restarts
the VM only after a preemption, and `--auto-stop` powers it off when the run ends. The cloud
restarter needs no local machine; a restarted VM with nothing left to resume pauses it and powers off.

## Verify

```bash
python tests/test_options.py                                   # unit checks, no data needed
python tests/test_pipeline.py                                  # train, predict, evaluate, compare, benchmark
python tests/make_synthetic_data.py /tmp/syn --cases 12         # synthetic BraTS-style cases
python tests/test_equivalence.py /tmp/syn                       # identical to the Kaggle v7 script
```

## Status

| Part | State |
|---|---|
| Historical GLO-NCA v1 (two levels) | release v1.1.0; submission 9783550 per release documentation |
| Engineering review safeguards | exercised by unit and pipeline checks; not independent clinical validation |
| GLO-NCA v2 (three levels, global-context block) | completed full-model run: internal test Dice 0.8604 (189 cases); BraTS 2023 lesion-wise Dice 0.8241 (9785636; author-confirmed v2) |
| Lesion-wise Dice and HD95 (BraTS 2023 form) | done (`evaluate.py --lesion-wise`) |
| Post-processing chosen on validation, 8-flip test-time augmentation | done (`evaluate.py --postprocess-search`, `predict.py --postprocess`) |
| Overlap of the BraTS 2023 validation cases with the training data | checked with the official ID mapping: none of the 219 cases is in the BraTS 2021 training data |
| Historical BraTS 2023 ablations | release v1.2.0: single-level 9785335 and two-level 9785340 |
| Three-level results | Full-model internal and external evidence available; no three-level ablations are part of the study |
| Analyses (knock-out, attention, false positives, decomposition, steps, modalities, receptive field, GPU cost) | implemented (`glo-analyze`) |



## Historical tags and compatibility

Old releases, tags and `legacy/kaggle/` preserve their original one-/two-level
architectures. They are not current three-level results. See
[architecture history](docs/ARCHITECTURE_HISTORY.md) and
[result provenance](docs/results/README.md). Do not use current configs to load
historical weights; use each release's saved config.
