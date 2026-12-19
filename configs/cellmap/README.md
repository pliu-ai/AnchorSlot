# CellMap protocol snapshots

`paper_dataset200/` is the intended leakage-free paper configuration. Its
`imagesTs` cases remain outside the training set.

The source Dataset200 `dataset.json` declared 215 training cases, while the raw
snapshot and every saved fold contain 202 cases. The paper copy corrects
`numTraining` to 202.

These JSON files contain metadata, plans, fingerprints, and split identifiers;
they do not redistribute image data.

## Manifest-locked official evaluation

`anchorslot_cellmap_evaluation` (installed with the package) is the paper evaluation entry point.
It validates native instance IDs, hashes the exact annotated manifest and truth
validation report into a truth lock, exports predictions, runs the evaluator at
the required commit, and records code/evaluator provenance. The experiment
matrix is `evaluation_registry.tsv`.

The 32-nm holdout contains only native parent-instance annotations for `nuc`,
`mito`, and `perox`. Therefore the official semantic and geometric-overall
fields are not applicable for that cohort; compare its instance score. The
`common_parent_instance` protocol filters 4-nm evaluation to the same three
classes and is the valid cross-resolution comparison.

```bash
anchorslot_cellmap_evaluation summarize \
  --registry configs/cellmap/evaluation_registry.tsv \
  --output-dir /path/to/summary
```
