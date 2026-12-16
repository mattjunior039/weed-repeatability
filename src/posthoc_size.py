"""Post hoc, written after the one test run (PLAN.md deviation 3): do flips rise when a plant's two boxes differ in size?

Within one day a plant's box can change size: leaves fold or open, the plant moves, or the box is drawn differently.
This splits the test same-day pairs by the ratio of the larger box area to the smaller and gives each model's flip rate
in each group, on the same bootstrap draws as evaluate.py. It is exploratory.
  python src/posthoc_size.py   -> results/posthoc_size.csv
"""
import json

import numpy as np
import pandas as pd

from evaluate import MODELS, PREDS, ROOT, Boot, ci, same_day_pairs

BINS = [1, 1.25, 1.5, 2, 4, np.inf]  # larger box area / smaller box area

idx = pd.read_csv(ROOT / "data" / "index.csv", keep_default_na=False)
met = json.loads((ROOT / "results" / "metrics.json").read_text())
i, j = same_day_pairs(idx, "test")
boot = Boot(idx, np.flatnonzero(idx.split == "test"))
area = idx.area.to_numpy().astype(float)
ratio = np.maximum(area[i], area[j]) / np.minimum(area[i], area[j])
groups = pd.cut(ratio, BINS, include_lowest=True)
level = np.asarray(groups.astype(str))
out = []
for m in MODELS:
    p = np.load(PREDS / f"{m}.npy").argmax(1)
    flips = (p[i] != p[j]).astype(float)
    assert abs(flips.mean() - met["models"][m]["flip_rate"]["est"]) < 1e-4, m  # same pairs as evaluate.py
    for L in (str(c) for c in groups.categories):
        mask = (level == L).astype(float)
        out.append({"model": m, "box_area_ratio": L, "pairs": int(mask.sum()), "share_of_pairs": round(float(mask.mean()), 4),
                    **ci(*boot.ratio(flips * mask, mask, i))})
pd.DataFrame(out).to_csv(ROOT / "results" / "posthoc_size.csv", index=False)
print(pd.DataFrame(out).to_string(index=False))
