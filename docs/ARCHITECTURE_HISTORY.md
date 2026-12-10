# Architecture history and compatibility

Current study: three levels, 24^3 -> 48^3 -> 96^3, kernels 7/7/3,
steps [20,20,20]. Start with configs/experiments/brats2021_res96_glonca.yaml;
the fixed_noglobal and fixed_single configs define matched three-level variants.

Historical material is deliberately preserved:
- Release v1.1.0: two-level full model (30,138 parameters).
- Release v1.2.0: single-level local-only (10,272) and two-level T1ce-only (30,138).
- Base cascade YAMLs and res96/aug/long recipes: explicitly two-level historical training.
- legacy/kaggle/: archived implementations, not v2 entry points.
- reproduce.sh: historical v1 reproduction only; no three-level score is hard-coded.
- tests/test_equivalence.py: verifies historical compatibility, not current-model quality.
- Old tags (v1.0, v1.1.0, archive/*, kaggle-v7-reference): immutable snapshots.

Do not rewrite historical tags or replace weights/configs with a different architecture.
A release containing trained v2 weights must be a new release with fresh provenance.
The loader preserves explicit levels and infers omitted legacy levels from step counts.
The dataclass's default for newly constructed configs is three levels. Active experiment
configs set levels explicitly, so interpretation does not depend on defaults.

Default input_size entries describe training patch size and final working grid;
the agent derives intermediate cascade resolutions by factor-two pooling. They
are not a list whose length must equal the number of cascade levels.

GitHub repository description needs an owner/admin update (the connected token
has push but no admin/maintain permission). The desired description is saved in .github/repository-description.txt. Pushing that
file does not change GitHub repository settings. The verified local full-model v2 run
is documented in docs/results/v2/README.md; submission 9785636 has supplied external score files (author-confirmed v2).
