# Approach B: Tomato Ripeness from Visible Red/Pink Coverage

Approach B estimates tomato ripeness by measuring what percentage of each
tomato's visible surface is red/pink, then mapping that percentage to one of
three ripeness classes: **green**, **half ripened**, **fully ripened**. It is
evaluated against Approach A (Linh's YOLO classifier) on the same test
tomatoes, as part of the CPS 843 crop maturity detection project.

**Dataset:** [LaboroTomato](https://github.com/laboroai/LaboroTomato)

See `PLAN.md` at the repo root for the full phase-by-phase plan and progress log.

## Status

Phases 1-5 are implemented in `src/` and exercised by one notebook per phase
in `notebooks/`. Phase 4 has been run for real off the committed
`data/train_pct_red.pkl` (no images needed), so `configs/cutoffs.json` and
its training-set rows in `results/results.csv` are real numbers. Phase 5
needs the real LaboroTomato test images (which live on Google Drive, not in
this repo) and hasn't been run yet, so `results/test_results.csv` and
`results/figures/confusion_matrix_B.png` don't exist until that notebook is
run on Drive. Phase 6 (see `PLAN.md`) is the write-up step, not a notebook.

## Layout

```
approach_b/
├── src/
│   ├── data.py          # Phase 1: load LaboroTomato COCO labels, merge to 3 stages
│   ├── masks.py          # Phase 2: polygon/bbox masks, erosion, glare/shadow exclusion
│   ├── color_rules.py    # Phase 3: HSV/Lab/RGB red-pink pixel rules, %red formula
│   ├── thresholds.py     # Phase 4/5: classification, metrics, cutoff grid search
│   └── viz.py             # figure helpers used by the phase notebooks
├── notebooks/
│   ├── phase1_data_verification.ipynb
│   ├── phase2_mask_extraction.ipynb
│   ├── phase3_color_rules.ipynb
│   ├── phase4_threshold_tuning.ipynb
│   └── phase5_test_evaluation.ipynb
├── configs/               # cutoffs.json, saved by Phase 4
└── results/
    ├── results.csv        # appended to by Phase 4/5
    ├── test_results.csv   # Phase 5's test-set table
    ├── figures/
    └── failures/
```

## How to run (Colab)

Each notebook that needs images mounts Google Drive and expects the
LaboroTomato dataset at `laboro_tomato/{train,test}/` under the repo root on
Drive. Run the notebooks in order:

1. `phase1_data_verification.ipynb` — loads and merges the labels, verifies
   class counts, checks for missing/rotated images, and pickles the
   flattened annotation tables to `approach_b/data/` for later phases.
2. `phase2_mask_extraction.ipynb` — builds cleaned tomato masks, flags
   too-small instances, and saves `results/figures/tomato_cutouts.png`.
3. `phase3_color_rules.ipynb` — computes %red per instance in all three
   color spaces, saves `data/train_pct_red.pkl`, and draws
   `results/figures/pixel_distributions.png`.
4. `phase4_threshold_tuning.ipynb` — grid-searches the coverage cutoffs
   (c1, c2) per color space on `data/train_pct_red.pkl`. No images or Drive
   mount needed. Saves `configs/cutoffs.json` and
   `results/figures/coverage_histograms.png`.
5. `phase5_test_evaluation.ipynb` — computes %red on the test set, applies
   Phase 4's cutoffs unchanged, saves `results/test_results.csv`, and draws
   `results/figures/confusion_matrix_B.png`.

`approach_b/data/` holds intermediate pickles and is git-ignored except for
the ones already committed (`train_annotations.pkl`, `train_pct_red.pkl`,
etc.); rerun the earlier phase after pulling if a pickle you need is
missing locally.
