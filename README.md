# Same plant, two photos

**A weed-identification model (BioCLIP 2 with a logistic-regression head) changed its species call on 18.1% of same-day photo pairs of the same plant (95% interval 14.6 to 22.0%). Averaging its scores over flipped and rotated copies of each photo cut that to 13.0% (9.4 to 16.9%), while accuracy rose from 88.0% to 89.9%.**

The test used 7,634 same-day pairs from 312 plants on 29 trays the models never saw during training, from the Moving Fields Weed Dataset. The 5.1-point drop has a 95% interval of 2.6 to 8.0 points when resampling plants, the test for this fix set in [PLAN.md](PLAN.md) before any result, and 1.6 to 7.2 points when resampling trays; both exclude zero. How high the rate is depends on the trays and on how pairs are weighted (12.9% to 22.0%; see Limits), but Fix 1 lowered it in every model under every weighting. A fine-tuned EfficientNet-B0 flipped far less, 6.5% (5.2% with the same fix), at 92.9% accuracy. The second fix, a correction learned from same-plant pairs, did not reduce flips. Most flips are in the smallest and youngest seedlings. One-page write-up: [writeup/writeup.pdf](writeup/writeup.pdf).

![Flip rate of each model before and after each fix, with 95% intervals, and four same-day pairs whose call flipped](results/figure.png)

## Reproduce

Python 3.12, about 30 GB of free disk, and an Apple-silicon Mac or a CUDA GPU. The run took about 3 hours on an M5 Pro laptop.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
git clone https://github.com/grimmlab/MFWD data/MFWD && .venv/bin/python data/MFWD/download_by_ftp.py species -files "ALOMY,ARTVU,ECHCG,POAAN,PULDY,SOLNI,SORFR,ZEALP" -save_path data/raw
./run.sh
```

The second command fetches `gt.csv` and 196 zipped trays of JPEG photos (18 GB) into `data/raw/`. If the FTP server stops accepting logins, the same files are served at `rsync://m1717366@dataserv.ub.tum.de/m1717366/` (password `m1717366`, as in the dataset's own script). `run.sh` crops the plants, embeds them, trains, and writes everything in `results/`, including the two post hoc checks described under Limits.

## Results on the 29 held-out trays

Flip rates and intervals are in percent. Intervals are 95% percentile intervals from 2,000 bootstrap draws that resample plants, or trays. Accuracy changes are in points against the baseline, computed before rounding.

| Model | Version | Accuracy | Flip rate | 95% interval, plants | 95% interval, trays | Flip rate minus baseline (95% interval: plants; trays) | Confidence gap |
|---|---|---:|---:|---:|---:|---:|---:|
| BioCLIP 2 + logistic regression (primary) | Baseline | 88.0% | 18.1% | 14.6 to 22.0 | 9.5 to 22.3 |  | 0.099 |
|  | Fix 1: flips and rotations | 89.9% (+2.0) | 13.0% | 9.4 to 16.9 | 7.7 to 15.9 | −5.1 (−8.0 to −2.6; −7.2 to −1.6) | 0.090 |
|  | Fix 2: WCCN | 84.8% (−3.1) | 19.9% | 16.1 to 23.9 | 12.8 to 23.4 | +1.8 (−0.8 to 4.5; 0.7 to 4.2) | 0.104 |
| DINOv2 + logistic regression | Baseline | 87.6% | 17.7% | 13.7 to 22.1 | 9.7 to 21.5 |  | 0.093 |
|  | Fix 1: flips and rotations | 89.8% (+2.2) | 14.3% | 10.7 to 18.1 | 7.6 to 17.5 | −3.4 (−6.0 to −1.4; −4.0 to −2.0) | 0.094 |
|  | Fix 2: WCCN | 86.3% (−1.3) | 18.0% | 14.3 to 22.4 | 11.4 to 21.2 | +0.3 (−2.6 to 2.9; −0.6 to 2.3) | 0.111 |
| EfficientNet-B0, fine-tuned | Baseline | 92.9% | 6.5% | 4.6 to 8.9 | 5.0 to 8.9 |  | 0.047 |
|  | Fix 1: flips and rotations | 93.8% (+0.9) | 5.2% | 3.2 to 7.6 | 3.7 to 6.8 | −1.3 (−2.2 to −0.6; −2.4 to −0.7) | 0.054 |

**Background test.** A classifier shown only a patch of soil from the same photo, never the plant, named the species of held-out trays with 41.4% balanced accuracy (95% interval 39.0 to 43.9%; 32.8 to 48.4% resampling trays), against 12.5% by chance. The DINOv2 plant model scored 89.7% on the same crops. So the trays differ in ways that predict their species, and a model could partly learn the tray instead of the plant. Both photos in a pair come from the same tray, so tray cues would make a model look more consistent, not less.

**Where the flips are** (primary model, descriptive; all models in [results/breakdown.csv](results/breakdown.csv)):

- **Plant size.** 40.8% of pairs flipped in the smallest quarter of boxes (up to 1,207 px², about 35 × 35 px in a 2,454 × 2,056 px photo), against 2.5% in the largest quarter.
- **Plant age.** 26.6% within 2 days of the plant's first photo, 13.3% at 3 to 14 days, and 4.8% after that.
- **Species.** ALOMY (black-grass, 35.9%) and POAAN (annual meadow-grass, 24.3%) flipped most. ECHCG (6.2%), ARTVU (7.6%) and SOLNI (8.5%) flipped least.
- **Light.** 21.0% when both photos were taken by day and 14.3% when one was taken at night. This is mostly species, not light: POAAN supplies two thirds of the day-only pairs.

## How it was measured

The full plan is [PLAN.md](PLAN.md). It was committed before any model saw a crop, and the code was committed before the single run on the test trays. Its deviations are logged at its end.

- **Data.** Eight classes from the Moving Fields Weed Dataset: six weeds plus one maize and one sorghum variety, chosen as those with the most plants. 189 trays, 61,329 plant crops of 2,349 plants. Each crop is a square around the plant's box, resized to 224 px.
- **Split.** By tray, 70/15/15 within each species (seed 20261216; [data/splits.csv](data/splits.csv)). No tray or plant is in two splits. The test set is 29 trays, 337 plants and 8,904 crops.
- **Models.** BioCLIP 2 (primary) and DINOv2 ViT-B/14, both frozen, each with a logistic regression; and EfficientNet-B0, fine-tuned for 5 epochs. Nothing was tuned on the test trays.
- **Flip rate.** A same-day pair is two crops of one plant from different photos taken on the same calendar day. The flip rate is the share of pairs whose predicted species differ. In the test set, 312 of the 337 plants have at least one such pair.
- **Confidence gap.** The mean change in the top probability between the two photos of a pair.
- **Fix 1.** Average the predicted probabilities over the 8 flips and 90-degree rotations of each crop.
- **Fix 2.** Within-class covariance normalisation (WCCN; Hatch et al. 2006) of the frozen embeddings, learned from the same-day pairs of training trays only, then a refitted logistic regression.
- **Background test.** For each crop, a 224 px window of soil from the same photo that touches no plant box. A logistic regression on DINOv2 embeddings of these windows, trained on training trays, guesses the species on test trays.

## Limits

- **One facility.** Potted trays under one camera in one greenhouse, not plants in a field or frames of a robot's video.
- **Weighting.** The flip rate counts every pair, as preregistered, so plants photographed more often weigh more: on some days POAAN plants were photographed up to 16 times, and POAAN supplies 42% of the test pairs. A post hoc check ([PLAN.md](PLAN.md) deviation 2, [results/posthoc_weighting.csv](results/posthoc_weighting.csv)) weights each plant-day equally: 12.9%, and 9.8% with Fix 1. Weighting each plant equally gives 22.0% and 18.5%. Fix 1 lowers the rate under all three weightings, with intervals below zero.
- **Trays differ.** The validation trays flipped less (10.4% for BioCLIP 2) than the test trays (18.1%). The tray-resampled interval, 9.5 to 22.3%, is the better guide to how much the rate moves between sets of trays.
- **Few trays for two species.** POAAN supplies 42% of the test pairs from only two test trays, and ALOMY, the species that flips most, also comes from two ([data/splits.csv](data/splits.csv)). Results for these species rest on very few trays.
- **Box sizes vary.** Within a day, a plant's two boxes can differ in area, by more than twofold in 6.7% of test pairs. Flips rise with that difference: for BioCLIP 2, 16.8% of pairs flipped when the two boxes were within 25% of each other in area, against 25.7% when one was two to four times the other; for the fine-tuned CNN, 5.2% against 14.1% (post hoc, [PLAN.md](PLAN.md) deviation 3, [results/posthoc_size.csv](results/posthoc_size.csv)). Some flips may come from how a plant was boxed, or from leaves moving between photos, rather than from the model alone.
- **Small classes.** The test set has 10 PULDY, 16 SOLNI and 17 SORFR plants, so their per-species rates are rough.
- **Untuned models.** The classifier settings were copied from earlier work and not tuned. The CNN was trained once, with one seed.
- **Tiny seedlings.** Crops are resized to 224 px, so the smallest seedlings are enlarged several times over, and most of the flips are in them.
- **Background test.** It uses soil patches from the same photo rather than masked plants, so it tests the tray shortcut, not every background cue.

## Data credit and citation

Photos and annotations are from the Moving Fields Weed Dataset, [mediaTUM 1717366](https://mediatum.ub.tum.de/1717366), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example photos in the figure are crops of it, resized. The photos are not in this repository.

> Genze, N., Vahl, W.K., Groth, J. et al. Manually annotated and curated Dataset of diverse Weed Species in Maize and Sorghum for Computer Vision. *Sci Data* **11**, 109 (2024). https://doi.org/10.1038/s41597-024-02945-6

## Related work

- Prabhakar et al. 2026: [arXiv:2608.21254](https://doi.org/10.48550/arXiv.2608.21254). Weed detectors trained on one field and tested on others.
- Dalal et al. 2026: [arXiv:2609.14654](https://doi.org/10.48550/arXiv.2609.14654). What models learn from background patches alone, on eight farm image datasets.

## Species codes

| Code | Species | Common name |
|---|---|---|
| ALOMY | *Alopecurus myosuroides* | black-grass |
| ARTVU | *Artemisia vulgaris* | mugwort |
| ECHCG | *Echinochloa crus-galli* | barnyard grass |
| POAAN | *Poa annua* | annual meadow-grass |
| PULDY | *Pulicaria dysenterica* | common fleabane |
| SOLNI | *Solanum nigrum* | black nightshade |
| SORFR | *Sorghum bicolor*, variety KWS Freya | sorghum |
| ZEALP | *Zea mays*, variety Lidea Palladium | maize |

Codes are EPPO codes, except SORFR and ZEALP, which are the dataset's codes for the two crop varieties.

## License

The code is MIT-licensed ([LICENSE](LICENSE)). The photos and annotations, including the cropped examples in the figures, come from the Moving Fields Weed Dataset and stay under its CC BY 4.0 license.
