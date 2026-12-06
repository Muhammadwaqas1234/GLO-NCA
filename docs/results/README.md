# Three-level results and submission mapping

On 7 December 2026, the author confirmed that the previously reported submissions
used three levels (24^3 -> 48^3 -> 96^3), 20 updates per level, and the current
full / no-block / T1ce-only configurations. Earlier uploaded configuration and
architecture descriptions were outdated. This is an author-confirmed correction,
not an independent reconstruction from original checkpoints. Scores are unchanged.

| Configuration | Submission | WT / TC / ET lesion-wise Dice | Mean lesion-wise Dice | Mean lesion-wise HD95 (mm) |
|---|---|---|---|---|
| brats2021_res96_glonca.yaml | 9783550 | 0.879 / 0.831 / 0.775 | 0.828 | 22.79 |
| brats2021_res96_fixed_noglobal.yaml | 9785335 | 0.647 / 0.750 / 0.723 | 0.707 | 71.43 |
| brats2021_res96_fixed_single.yaml | 9785340 | 0.741 / 0.775 / 0.775 | 0.764 | 33.45 |

Full and T1ce-only models retain SE, spatial gating and the attention-pooled global
block. The no-block model disables all three, but retains the coarse cascade and
spatial batch normalization: it is not strictly local. This comparison does not
isolate the global block alone. All rows concern 219 BraTS 2023 validation cases;
paired statistics in the root README concern 199 patients, not all 219 cases.

The existing brats2023_validation_per_case.csv is preserved without changing values.
For independent verification, attach original resolved configs, checkpoint hashes,
code revisions, split records, evaluation specifications and organizer reports for
each submission. The mapping does not establish the architecture of release v1.1.0;
inspect that checkpoint separately before using it to reproduce these submissions.
