# Approach B: Tomato Ripeness from Visible Red/Pink Coverage

Approach B estimates tomato ripeness by measuring what percentage of each
tomato's visible surface is red/pink, then mapping that percentage to one of
three ripeness classes: **green**, **half ripened**, **fully ripened**. It is
evaluated against Approach A (Linh's YOLO classifier) on the same test
tomatoes, as part of the CPS 843 crop maturity detection project.

**Dataset:** [LaboroTomato](https://github.com/laboroai/LaboroTomato)

See `plan.md` in this folder for the full phase-by-phase plan and progress log.

## Status

Phases 1-6 are implemented in `src/` and exercised by one notebook per phase
in `notebooks/`. They have been validated against a synthetic mini-dataset
only; running them against the real LaboroTomato data (which lives on Google
Drive, not in this repo) and checking the results against `plan.md` is still
outstanding -- in particular `configs/tuned_params.json` and every row of
`results/results.csv` are produced by Phases 4-6 and don't exist until those
notebooks are run on Drive.

## Layout

```
approach_b/
├── src/
│   ├── data.py         # Phase 1: load LaboroTomato COCO labels, merge to 3 stages
│   ├── masks.py         # Phase 2: polygon/bbox masks, erosion, glare/shadow exclusion
│   ├── color_rules.py   # Phase 3: HSV/Lab/RGB red-pink pixel rules, %red formula
│   ├── thresholds.py     # Phase 4/5: classification, metrics, threshold grid search
│   ├── lighting.py       # Phase 6: synthetic lighting conditions, gray-world correction
│   └── viz.py            # figure helpers used by the phase notebooks
├── notebooks/
│   ├── phase1_data_verification.ipynb
│   ├── phase2_mask_extraction.ipynb
│   ├── phase3_color_rules.ipynb
│   ├── phase4_threshold_tuning.ipynb
│   ├── phase5_test_evaluation.ipynb
│   └── phase6_lighting_robustness.ipynb
├── configs/              # tuned thresholds, saved by Phase 4/6
└── results/
    ├── results.csv       # appended to by Phase 5/6
    ├── figures/
    └── failures/
```

## How to run (Colab)

Each notebook mounts Google Drive and expects the LaboroTomato dataset at
`laboro_tomato/{train,test}/` under the repo root on Drive (same layout
produced by `01_setup_data.ipynb`). Run the notebooks in order:

1. `phase1_data_verification.ipynb` — loads and merges the labels, verifies
   class counts, checks for missing/rotated images, and pickles the
   flattened annotation tables to `approach_b/data/` for later phases.
2. `phase2_mask_extraction.ipynb` — builds cleaned tomato masks, flags
   too-small instances, and saves `results/figures/tomato_cutouts.png`.
3. `phase3_color_rules.ipynb` — computes %red per instance in all three
   color spaces and saves `results/figures/pixel_distributions.png`.
4. `phase4_threshold_tuning.ipynb` — grid-searches the pixel threshold and
   coverage cutoffs per color space x region type on the training set,
   saves `configs/tuned_params.json`, and draws
   `results/figures/coverage_histograms.png` and
   `results/figures/red_pixel_examples.png`.
5. `phase5_test_evaluation.ipynb` — applies the saved thresholds to the test
   set unchanged, appends every metric row to `results/results.csv`, and
   saves `results/figures/confusion_matrices_B.png`.
6. `phase6_lighting_robustness.ipynb` — re-measures the test set under four
   synthetic lighting conditions, tries gray-world correction with
   re-tuned thresholds, appends to `results/results.csv`, and saves
   `results/figures/lighting_robustness.png`.

`approach_b/data/` holds intermediate pickles and is git-ignored; rerun
Phase 1 after pulling if you don't have it locally.

Full usage instructions for the packaged module will be added once Approach
B is finalized (see `plan.md`, Phase 7).
