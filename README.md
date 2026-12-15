# Crop Maturity Detection — Tomato Ripeness

**Course:** CPS 843 · **Final deadline:** December 14, 2026
**Team:** Abdub (Approach B), Linh (Approach A)

This project predicts a tomato's ripeness stage — **green**, **half ripened**,
or **fully ripened** — from a photo, and compares two independent approaches
to the problem on the same held-out test tomatoes:

| | Approach | Owner | Idea |
|---|---|---|---|
| **A** | YOLO classifier | Linh | Learned classifier trained end-to-end on tomato crops/boxes |
| **B** | Red/pink surface coverage | Abdub | Hand-designed rule: measure what % of a tomato's visible surface is red/pink, then threshold that percentage into a ripeness class |

Approach B lives entirely under [`approach_b/`](approach_b/) and is the part
of the repo that's implemented so far; Approach A is being developed
separately by Linh. See [`PLAN.md`](PLAN.md) for the full phase-by-phase plan
and progress log for Approach B.

## Dataset

[**LaboroTomato**](https://github.com/laboroai/LaboroTomato) — COCO-style
instance segmentation labels for tomatoes photographed in a greenhouse, with
six categories that encode both size and ripeness (`b_green`, `l_green`,
`b_half_ripened`, `l_half_ripened`, `b_fully_ripened`, `l_fully_ripened`;
`b` = normal, `l` = cherry). Both approaches merge these six categories down
to the three ripeness stages used for evaluation, keeping size as a separate
field.

| Class | Train | Test |
|---|---|---|
| 0: Green | 5,134 (66%) | 1,316 (66%) |
| 1: Half ripened | 1,317 (17%) | 339 (17%) |
| 2: Fully ripened | 1,330 (17%) | 341 (17%) |
| **Total** | **7,781** | **1,996** |

Because the classes are imbalanced (always predicting "green" already gets
66% accuracy), both approaches report **macro-F1** alongside accuracy, and
always include an "always predict green" baseline for comparison.

`01_setup_data.ipynb` downloads and unpacks the raw dataset
(`laboro_tomato.zip`) into Google Drive for use from Colab — run this first
if you don't already have the dataset.

## Repository structure

```
crop-maturity-detection/
├── 01_setup_data.ipynb     # downloads + unzips LaboroTomato on Google Drive
├── PLAN.md                 # Approach B phase-by-phase plan and checklist
├── README.md                # this file
└── approach_b/               # Approach B: red/pink surface coverage
    ├── README.md            # Approach B overview, layout, how to run
    ├── report_draft.md       # write-up draft (numbers filled in as phases run)
    ├── report_outline.md     # report outline + where each number/figure comes from
    ├── src/                  # reusable modules (data, masks, color rules, thresholds, viz)
    ├── notebooks/            # one Colab notebook per phase
    ├── configs/               # tuned cutoffs (cutoffs.json)
    ├── data/                  # cached pickles (annotations, mask stats, %red)
    └── results/
        ├── results.csv       # running log of every experiment's metrics
        ├── figures/           # report figures (cutout checks, distributions, histograms, confusion matrix)
        └── failures/          # failure-case crops for error analysis
```

## Approach B: red/pink surface coverage

**Method:** for each labeled tomato, build a cleaned pixel mask from its
polygon (erode the edges, drop glare and shadow pixels), compute what
percentage of the remaining pixels count as "red/pink" under three candidate
color rules (HSV hue, Lab a\*, and a naive RGB red-minus-green baseline), then
convert that `% red` into a class using two cutoffs (`green` if
`% red < c1`, `half ripened` if `c1 ≤ % red < c2`, `fully ripened` if
`% red ≥ c2`). The cutoffs are chosen per color space by grid search for the
best **training-set** macro-F1 — never tuned on the test set.

**Pipeline (phases, see [`PLAN.md`](PLAN.md) for full detail):**

| Phase | Notebook | What it does |
|---|---|---|
| 1 | `phase1_data_verification.ipynb` | Load LaboroTomato COCO labels, merge to 3 ripeness stages, verify class counts, check for missing/rotated images |
| 2 | `phase2_mask_extraction.ipynb` | Build cleaned tomato masks (polygon → erosion → drop glare/shadow), flag too-small instances |
| 3 | `phase3_color_rules.ipynb` | Compute `% red` per instance in HSV, Lab, and RGB; plot pixel-value distributions by class |
| 4 | `phase4_threshold_tuning.ipynb` | Grid-search the two coverage cutoffs per color space on training data only; pick the best color space |
| 5 | `phase5_test_evaluation.ipynb` | Apply Phase 4's cutoffs unchanged to the test set; report accuracy, macro-F1, and a confusion matrix |

**Status:** Phases 1–4 have been run for real (off the committed
`data/train_pct_red.pkl`, no images needed). Phase 4's results:

| Color space | c1 | c2 | Train macro-F1 |
|---|---|---|---|
| **HSV (best)** | 2.0 | 42.0 | **0.735** |
| Lab | 2.0 | 56.0 | 0.723 |
| RGB | 4.0 | 74.0 | 0.719 |

HSV is the best-performing color space on training data and is the rule
Phase 5 will apply to the test set. Phase 5 needs the real LaboroTomato test
images (on Google Drive, not in this repo) and hasn't been run yet, so
`results/test_results.csv` and `results/figures/confusion_matrix_B.png`
don't exist until that notebook is run on Drive. Phase 6 (write-up) is
tracked in `approach_b/report_draft.md` / `report_outline.md`, not a
notebook.

See [`approach_b/README.md`](approach_b/README.md) for the detailed folder
layout and how to run each notebook in Colab.

## Credits

- Dataset: [LaboroTomato](https://github.com/laboroai/LaboroTomato) (Laboro.AI)
- Libraries: OpenCV, NumPy, pandas, scikit-learn, matplotlib
