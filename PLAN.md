# Approach B: Tomato Ripeness from Visible Red/Pink Coverage

**Owner:** Abdub · **Course:** CPS 843 · **Final deadline:** December 14, 2026

Approach B judges ripeness by measuring what percentage of each tomato's visible surface is red/pink, then converting that percentage into one of the three dataset classes: **green**, **half ripened**, **fully ripened**. It is compared against Approach A (Linh's YOLO classifier) on the same test tomatoes.

Each phase below ends with a **commit**. Tick the boxes as you go and commit this file along with your work, so the checklist doubles as a progress log.

---

## Ground rules (apply to every phase)

- **Never tune anything on the test set.** All thresholds, the choice of color space, and any parameter are chosen on training data only. The test set is used only to report final numbers.
- **Report macro-F1, not just accuracy.** 66% of tomatoes are green, so predicting "green" every time already gets 66% accuracy. Always show this "always green" baseline next to your results.
- **Use the same random seed (42) and the same train/validation split as Linh.**
- **Don't commit large or private files:** the dataset, images, model weights (`.pt`), and cached feature files go in `.gitignore`. Commit code, small result tables (`.csv`), config files (`.json`), and figures (`.png`).
- **Keep a results log.** Every experiment adds rows to `approach_b/results/results.csv`, so writing the report is just copying numbers.

### Class distribution (reference)

| Class | Train | Test |
|---|---|---|
| 0: Green | 5,134 (66%) | 1,316 (66%) |
| 1: Half ripened | 1,317 (17%) | 339 (17%) |
| 2: Fully ripened | 1,330 (17%) | 341 (17%) |
| **Total** | **7,781** | **1,996** |

---

## Suggested folder layout

```
approach_b/
├── README.md            # short description + how to run
├── plan.md              # this file
├── notebooks/           # Colab notebooks, one per phase or one combined
├── src/                 # reusable code (the module the website imports)
├── configs/             # final thresholds (.json)
└── results/
    ├── results.csv      # every metric from every experiment
    ├── figures/         # all report figures
    └── failures/        # failure-case crops + labeling spreadsheet
```

---

## Phase 0: Repository setup
**Target:** Nov 26

**Goal:** a clean place to work that both of you can push to.

- [ ] Create the `approach_b/` folder structure shown above
- [ ] Add a `.gitignore` entry for the dataset, image folders, `.pt` files, and cache files
- [ ] Write a short `approach_b/README.md`: what Approach B is, which dataset it uses, and that full instructions come later
- [ ] Add this `plan.md`
- [ ] Confirm with Linh which branch you'll each work on (e.g. `approach-b` for you), or agree to both push to `main`

**Done when:** the folder exists on GitHub and Linh can see it.

**Commit:** `Phase 0: set up approach_b folder, gitignore, and plan`

---

## Phase 1: Load the data and verify the labels
**Target:** Nov 27

**Goal:** confirm you're reading the dataset correctly before measuring anything.

- [ ] Load the training and test annotation files from LaboroTomato
- [ ] Merge the 6 original classes into 3 ripeness stages (ignore normal vs. cherry for the label, but **keep size as a separate field** for later analysis)
- [ ] Print a class-count table and check it matches the table above exactly
- [ ] Count normal vs. cherry tomatoes in each split
- [ ] Check that every image referenced in the annotations is actually found on disk
- [ ] Check whether any images load rotated compared with their labels (phone photos sometimes carry a rotation flag)

**Done when:** your printed table matches the reference table, and no images are missing.

**Commit:** `Phase 1: load LaboroTomato labels, merge to 3 stages, verify class counts`

---

## Phase 2: Isolate each tomato's pixels
**Target:** Nov 28–29

**Goal:** for every labeled tomato, get only the pixels that belong to the fruit.

- [ ] Build each tomato's mask from its polygon outline in the dataset
- [ ] Shrink each mask slightly at the edges (erosion), so leaf and background pixels at the border aren't counted
- [ ] Skip **glare** pixels (very bright and washed out) and **shadow** pixels (very dark), since they carry no reliable color
- [ ] Set a **minimum pixel count** below which a tomato is flagged as "too small to measure reliably," and record how many tomatoes fall below it
- [ ] Also prepare a **bounding-box version** (all pixels in the box, no mask) for the mask vs. box experiment in Phase 5
- [ ] Make a visual-check figure: for a few tomatoes per class, show the original crop, the pixels that are counted, and the pixels that are ignored
- [ ] Write down the values you chose (erosion size, glare/shadow limits, minimum pixel count) and why

**Done when:** the visual-check figure clearly shows clean tomato cut-outs with no leaves or background.

**Report figure:** `figures/tomato_cutouts.png`

**Commit:** `Phase 2: extract tomato pixels with cleaned masks, skip glare and shadow`

---

## Phase 3: Define "red/pink pixel" in three color spaces
**Target:** Nov 30 – Dec 1

**Goal:** have three competing rules for deciding if a pixel is red/pink.

- [ ] **HSV:** a pixel is red/pink if its hue is near red (remember red wraps around both ends of the hue scale) and it's saturated and bright enough to trust its hue
- [ ] **Lab:** a pixel is red/pink if its a\* value (green-to-red axis) is above a threshold
- [ ] **RGB (naive baseline):** a pixel is red/pink if its red channel is much larger than its green channel
- [ ] Make a **pixel distribution figure** from training data: how hue and a\* values are spread for green vs. half-ripened vs. fully-ripe tomatoes
- [ ] Define the coverage formula you'll use everywhere:
      `% red = red/pink pixels ÷ counted pixels × 100`

**Done when:** you can compute % red for any tomato in all three color spaces, and the distribution figure shows the classes separating.

**Report figure:** `figures/pixel_distributions.png`

**Commit:** `Phase 3: add HSV, Lab, and RGB red/pink pixel rules and distribution plot`

---

## Phase 4: Convert % red into a class
**Target:** Nov 30
 
- [x] Load `approach_b/data/train_pct_red.pkl` (no images needed)
- [x] For each color space (HSV, Lab, RGB), find the two cutoffs with the best **training macro-F1**:
      green if % red < c1, half ripened if c1 ≤ % red < c2, fully ripened if % red ≥ c2
- [x] Pick the best color space using training results only
- [x] Save the cutoffs to `approach_b/configs/cutoffs.json`
- [x] Save one figure: % red histogram per true class, with c1 and c2 drawn as lines
**Report figure:** `results/figures/coverage_histograms.png`
 
**Commit:** `Phase 4: convert % red into ripeness class with training-set cutoffs`
 
---
 
## Phase 5: Test it
**Target:** Dec 1–2
 
- [ ] Compute % red on the test set (rerun the Phase 3 loop on `test_df` / `TEST_DIR`) and save `approach_b/data/test_pct_red.pkl`
- [ ] Apply the saved cutoffs without changing them
- [ ] Results table: "always green" baseline, HSV, Lab, RGB, with **accuracy** and **macro-F1**
- [ ] One confusion matrix for the best color space
- [ ] Save the table to `approach_b/results/test_results.csv`
**Report figure:** `results/figures/confusion_matrix_B.png`
 
**Commit:** `Phase 5: test Approach B on the test set`
 
---
 
## Phase 6: Write it up
**Target:** Dec 3–13 (submit Dec 14)
 
- [ ] **Method:** mask cleanup, red/pink rules, the % red formula, the cutoff rule (cutoffs chosen on training data only)
- [ ] **Results:** the cutoff table, the results table, the two figures, and 2–3 sentences on what went wrong (e.g. half ripened is hardest)
- [ ] **Limitations:** % red is visible surface color, not true maturity; pixel thresholds were fixed; too-small tomatoes were skipped
- [ ] Give Linh your results table for the A vs. B comparison
- [ ] Short `approach_b/README.md`: what each notebook does; cite LaboroTomato, OpenCV, scikit-learn
**Commit:** `Phase 6: finalize Approach B results and README`
