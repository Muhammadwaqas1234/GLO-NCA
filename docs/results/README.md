# Results: current three-level study versus historical releases

## Correction (10 December 2026)

The earlier author-confirmed assignment of submissions 9783550, 9785335 and
9785340 to three levels is withdrawn: it conflicts with the released configs,
checkpoint structure and release documentation. Numerical scores are unchanged.
Historical submission scores are not evidence for the current three-level architecture.
A separate completed v2 run was located and verified locally; see the evidence below.

## Current three-level study

| Config under configs/experiments/ | Levels / steps | Parameters | Measured results |
|---|---|---|---|
| brats2021_res96_glonca.yaml | 3 / [20,20,20] | 52,248 | Internal test mean Dice 0.8604 (189 cases); BraTS 2023 lesion-wise Dice 0.8241 (9785636; author-confirmed v2) |
| brats2021_res96_fixed_noglobal.yaml | 3 / [20,20,20] | 45,984 | Pending matching run artifacts |
| brats2021_res96_fixed_single.yaml | 3 / [20,20,20] | 52,248 | Pending matching run artifacts |

The no-block variant retains coarse processing and spatial batch normalization;
it is not strictly local. Full and T1ce-only models include the global block.
The shared fixed recipe also has three levels, with the global block disabled.

The full-model [v2 artifact report](v2/README.md) includes recorded metrics, resolved config,
checkpoint hashes and verification scope. The checkpoint contains three cells and 52,248
parameters. Its 189-case CSV agrees with the stored tuned test metrics. Original images
were not re-evaluated during this audit. Three-level ablations remain untrained/pending.

## Historical published evidence

| Release / submission | Architecture | Parameters | Mean lesion-wise Dice | Mean lesion-wise HD95 (mm) |
|---|---|---|---|---|
| v1.1.0 / 9783550 | Two levels; SE and spatial gate; no added global block | 30,138 | 0.828 | 22.79 |
| v1.2.0 local-only / 9785335 | One level; no explicit context blocks | 10,272 | 0.707 | 71.43 |
| v1.2.0 T1ce-only / 9785340 | Two levels; SE and spatial gate; no added global block | 30,138 | 0.764 | 33.45 |

The root README preserves the regional scores and published comparisons. These
are historical, non-three-level comparisons. The first ablation also changes
capacity and cascade structure. Paired statistics cover 199 patients; cohort
summary tables cover 219 cases. Original organizer reports are needed to
independently verify submission scores and patient mappings.

## Artifact inspection

Release v1.2.0 ZIP hashes were checked against its SHA256SUMS. Its local-only
config explicitly sets levels: 1. Its T1ce-only config has two step entries and
no levels key; historical compatibility resolves it to two levels. Restricted PyTorch weights-only loading verified the saved model lists and tensor
counts: 1 / 10,272 (no-block), 2 / 30,138 (T1ce-only), and 2 / 30,138 (v1.1.0).
All three checkpoints lack the added attention-pooled global-context block. The full model does not acquire a third
level or global block by changing an external YAML file.

Keep released configs and weights unchanged. Add original resolved configs,
checkpoint hashes, split records, code revisions, evaluation specs and per-case
reports before populating current three-level results. Old tags and Kaggle scripts
are historical references, not active v2 recipes. See ../ARCHITECTURE_HISTORY.md.
