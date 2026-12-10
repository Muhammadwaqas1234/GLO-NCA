# Verified local three-level full-model run

Run: `BRATS2021-RES96-GLONCA-20261206-094425`. Training completed at epoch
150; selected checkpoint epoch 105. The recorded training commit is
`17a641c907b99666013d4197e27cc92d4af2a467` (single seed 42).

On 10 December 2026, restricted PyTorch weights-only loading confirmed three
NCA cells and 52,248 trainable weight/bias values. Checkpoint, configuration
and split hashes match the evaluation's recorded identity. The 189-case test
CSV regional means agree with `results.json` to within 1e-6. This is an
artifact consistency audit; MRI inference and clinical validation were not repeated.

| Validation-tuned internal test | WT | TC | ET | Mean |
|---|---|---|---|---|
| Dice (189 cases) | 0.906541 | 0.864296 | 0.810332 | 0.860390 |

Evaluation uses ensemble 4, four flips, original-resolution nested masks,
thresholds 0.7/0.7/0.7 and minimum components 400/200/200 voxels. These settings
were selected on validation. See `test_per_case_spec.json`. These are regional
internal test Dice values, not organizer-scored external lesion-wise results.

Files here preserve the original resolved config, aggregate training/evaluation
results and completion status. `provenance.json` records hashes, checkpoint
inspection and verification scope. Checkpoints, original split and per-case
files are not included in this Git commit. The full-model weights still need
a separately versioned public release if they are to be downloaded by reviewers.

The local BraTS 2023 prediction ZIP has 219 entries. Its contents have not been
scored by the organizer in the evidence reviewed here; no official v2 external
score is claimed. The accompanying `evaluation_lesionwise.json` concerns the
internal dataset, not Synapse validation.

Three-level no-block and T1ce-only results remain pending trained checkpoints.
Historical submissions 9783550, 9785335 and 9785340 retain their original
one-/two-level architecture labels and scores.
