# Analysis plan

Written and committed on 16 December 2026, before any model was trained and before any test-tray result existed. Anything changed after this commit is listed under "Deviations" at the end, with its date and reason.

## Question

When the same plant is photographed twice on one day, how often does a weed-identification model change its species call? How much do two simple fixes reduce that, and what do they cost in accuracy?

Only same-day pairs count toward the main number. Plants grow from day to day, so a change across days can be correct.

## Data

Moving Fields Weed Dataset (MFWD; Genze et al. 2024, *Scientific Data* 11: 109): JPEG tray photos and `gt.csv` from [mediaTUM](https://mediatum.ub.tum.de/1717366), licence CC BY 4.0.

- **Classes (8).** The six weed species with the most plants in `gt.csv`, each sown in 11 or more trays: ALOMY (black-grass), ARTVU (mugwort), ECHCG (barnyard grass), POAAN (annual meadow-grass), PULDY (common fleabane), SOLNI (black nightshade). Plus the maize and the sorghum variety with the most plants: ZEALP (maize, Lidea Palladium) and SORFR (sorghum, KWS Freya). The label "Weed" is not one species and is left out.
- **Trays.** The 189 trays sown with these classes: folders ALOMY, ARTVU, ECHCG, POAAN, PULDY and SOLNI, SORVU trays 121806 to 121832 and ZEAMX trays 127801 to 127838. Plants of the eight classes that grew as volunteers in other species' trays (7 trays) are not used. Other plants inside the 189 trays are not classified.
- **Crops.** Every box of the eight classes, as a square window on the box centre (side = the longer box side, moved to stay inside the photo), resized to 224 x 224 px. 61,329 crops of 2,349 plants. A plant is one `track_id`.
- **Split.** By tray, within each sown species: trays shuffled with seed 20261216, 15% to test and 15% to validation (at least one tray each), the rest to training. No tray or plant is in two splits. The tray list is `data/splits.csv`, committed with this file.

| | Training | Validation | Test |
|---|---:|---:|---:|
| Trays | 131 | 29 | 29 |
| Plants | 1,726 | 286 | 337 |
| Crops | 44,510 | 7,915 | 8,904 |

Test plants per class: ALOMY 120, ARTVU 54, ECHCG 46, POAAN 44, PULDY 10, SOLNI 16, SORFR 17, ZEALP 30.

## Models

1. **DINOv2 + logistic regression.** Frozen DINOv2 ViT-B/14 (`timm` `vit_base_patch14_dinov2.lvd142m`, the Cambridge weights). L2-normalised embedding, then StandardScaler and LogisticRegression(C = 0.1, max_iter = 3000) fitted on the training crops. These are the Cambridge settings; they are not tuned.
2. **BioCLIP 2 + logistic regression.** Frozen BioCLIP 2 (`open_clip` `hf-hub:imageomics/bioclip-2`), same classifier. **This is the primary model.**
3. **Fine-tuned CNN.** EfficientNet-B0 (`timm` `efficientnet_b0`, ImageNet weights), all layers trained: AdamW, learning rate 3e-4, batch 64, 5 epochs, random horizontal and vertical flips, cross-entropy. The epoch with the best validation accuracy is kept. This is the only choice made with labels, and it uses validation trays only.

## Measures

All on the 29 test trays. Intervals are 95% percentile intervals from 2,000 bootstrap draws (seed 20261216) that resample plants. A second interval resamples trays, because plants in one tray share conditions. Every model uses the same draws, so the difference between a fix and its baseline is paired.

- **Accuracy.** Share of test crops whose predicted species (highest probability) is correct.
- **Flip rate (headline).** A same-day pair is two crops of the same plant from different photos taken on the same calendar day. Every such pair in the test trays counts. Flip rate = share of pairs whose two predicted species differ.
- **Confidence gap.** Mean over same-day pairs of |top probability in one photo - top probability in the other|. It catches near-flips that the flip rate misses.
- **Background test.** For each crop, a 224 x 224 px window from the same photo, at full resolution, that overlaps no annotated plant box of any label, at a random position (seeded per crop, up to 50 tries; crops with no such window get none). DINOv2 embedding and the same logistic regression, fitted on training-tray windows and scored on test-tray windows as balanced accuracy (chance 12.5%), next to the DINOv2 plant model's balanced accuracy on the same crops. A score well above chance means the ground around a plant predicts its species on trays the model never saw, so a model could learn the tray instead of the plant.
- **Breakdowns** (descriptive; no claims rest on them). Flip rate by light (a photo is "day" if taken 06:00 to 19:59, otherwise "night"; pairs are night-night, day-day or night-day), plant age (days since the plant's first photo, quartiles of the test pairs), plant size (mean box area of the two photos, quartiles) and species.

## Fixes

- **Fix 1 (primary): flips and rotations.** Average the predicted probabilities over the 8 flips and 90-degree rotations of each crop. All three models.
- **Fix 2: the Cambridge correction (WCCN; Hatch et al. 2006).** Fitted on training trays only: PCA of the L2-normalised training embeddings to 128 dimensions; within-plant covariance from the differences of all same-day pairs in the training trays, shrunk halfway to the scaled identity; whiten, L2-normalise, refit the logistic regression. 128 dimensions and 50% shrinkage are the Cambridge settings, not tuned. Frozen-embedding models only (DINOv2 and BioCLIP 2).

## What counts as a result

The headline sentence uses the primary model and Fix 1, both named here before any result: "BioCLIP 2 changed its answer on X% of same-day pairs (95% CI); averaging over flips and rotations cut that to Y%, while accuracy moved Z points." Fix 1 reduces flips if the plant-bootstrap interval of its flip rate minus the baseline's lies below zero. If flips are rare, the rate and its interval are the finding. Every other model, fix and breakdown is reported in full as secondary.

## Order of work

1. This file, `data/splits.csv` and `src/crop.py` are committed before any model sees a crop.
2. Validation trays only: baseline validation accuracy and pipeline checks (`src/evaluate.py --split val`).
3. The full code is committed, then `src/evaluate.py` runs once on the test trays. No setting changes after that.

## Changes from the project plan, decided before any result

- **Background test without the masks set.** The project plan put the background test on the masks set, but that set has one tray per species, so tray and species cannot be told apart there. Plant-free windows from held-out trays test the same shortcut, in the same tray split as the main test, so the masks set is not downloaded.
- **Primary model and fix named in advance** (BioCLIP 2 and Fix 1), so the headline is not chosen after seeing the results.

## Deviations

1. **16 December 2026, before any model ran: background windows stay on the soil.** A contact sheet of the first patches (one training-split tray, no model involved) showed most windows landing on the tray frame and its white and blue edges, which plant crops rarely contain. Windows are now drawn only inside the rectangle spanned by the photo's plant boxes. Everything else about the background test is unchanged.
2. **16 December 2026, after the single test run: a post hoc weighting check.** The test pairs are uneven: on some days POAAN plants were photographed up to 16 times, so POAAN supplies 42% of test pairs (67% of the pairs where both photos were taken by day). `src/posthoc.py` recomputes the flip rate with each plant-day, or each plant, weighted equally, on the same bootstrap draws, and writes `results/posthoc_weighting.csv`. It is exploratory. Nothing above changes, and the preregistered headline stands.
3. **16 December 2026, after the single test run: a post hoc box-size check, and fixes that change no result.** `src/posthoc_size.py` splits the test pairs by how much the plant's two boxes differ in area and writes `results/posthoc_size.csv`; it is exploratory. `src/crop.py` now also asserts that no plant spans two trays (none does). For future runs, `src/evaluate.py` also saves the code commit, whether tracked files had uncommitted changes, and how many plants have a same-day pair; the test run was not repeated. The figure's subtitle now counts the 312 plants that have same-day pairs, not all 337 test plants.
