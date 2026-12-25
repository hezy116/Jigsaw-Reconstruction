# Complex split manifests

All files are frozen JSON manifests under `data/splits/`; each has a SHA256 in `splits_manifest.json`.
Use `jigsaw.splits.validate_split()` and `puzzle_ids_for_role()` in experiments.

## Leakage rules

- `object_disjoint` splits: `train_objects`, `val_objects`, `test_objects` are pairwise disjoint by `object_id`
  (all three grid sizes of an image stay together).
- `controlled_shift` splits intentionally reuse the same source images across axes (size / corruption /
  repeated texture). They measure *controlled* shift, not unseen-image generalization. Never report them
  as object-disjoint generalization scores.
- `sealed_5_original23`: the 5 test images are fixed; tune only on the 18-image dev pool.
- `nested_group_cv_original23`: use inner folds for hyperparameters/thresholds, outer fold for the reported score.

## Split list

| split | type | train | test | what it tests |
|---|---|---|---|---|
| iid_5fold_original23 | object_disjoint | 5 folds | held-out fold | Object-grouped 5-fold on original 23 Met images. |
| iid_5fold_combined31 | object_disjoint | 5 folds | held-out fold | Object-grouped 5-fold on 23 Met + 8 Cleveland images. |
| sealed_5_original23 | object_disjoint | 18 dev objects | 5 sealed objects | Sealed 5-image test; 18-image dev pool. |
| loso_original23 | object_disjoint | 22 objects/fold | 1 object/fold | Leave-one-painting-out 23 folds. |
| nested_group_cv_original23 | object_disjoint | outer 5 / inner 4 | outer fold | Nested 5x4 grouped CV. |
| low_data_learning_curve | object_disjoint | 1/3/5/10/18 objects | 5 sealed objects | Low-data learning curve (1/3/5/10/18 images). |
| domain_shift_met_to_cleveland | object_disjoint | 23 Met | 8 Cleveland | Met -> Cleveland domain shift. |
| domain_shift_cleveland_to_met | object_disjoint | 8 Cleveland | 23 Met | Cleveland -> Met domain shift. |
| content_shift_nonflat_to_flat | object_disjoint | non-flat objects | flat/dark objects | Non-flat -> flat/dark content shift. |
| content_shift_flat_to_nonflat | object_disjoint | flat/dark objects | non-flat objects | Flat/dark -> non-flat content shift. |
| medium_shift_painting_to_nonpainting | object_disjoint | paintings | print/drawing/photo | Painting -> print/drawing/photo medium shift. |
| size_shift_official | controlled_shift | 4x5 + 6x8 | 8x10 | Official size shift 4x5+6x8 -> 8x10. |
| size_shift_to_large | controlled_shift | official sizes | 6x14/10x12/12x16 | Official sizes -> large stress grids. |
| corruption_shift | controlled_shift | clean | mild/medium/severe/low_contrast | Clean -> corruption ladder (mild/medium/severe/low-contrast). |
| repeated_texture_shift | controlled_shift | clean | synthetic repeated | Clean -> synthetic repeated-texture shift. |

## Stress datasets

- `data/stress/corruptions/{clean,mild,medium,severe,low_contrast}`: 8 images x 3 sizes = 24 puzzles each.
- `data/stress/large`: 6 images x (6x14, 10x12, 12x16) = 18 puzzles.
- `data/stress/repeated`: 6 images x 3 sizes = 18 synthetic near-repeated puzzles.

Regenerate: `python experiments/build_stress_datasets.py && python experiments/make_complex_splits.py`.
