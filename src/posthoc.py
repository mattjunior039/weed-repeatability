"""Post hoc, written after the one test run (PLAN.md deviation 2): does the flip rate depend on how pairs are weighted?

The preregistered flip rate counts every same-day pair, so plants photographed more often weigh more. This recomputes
it with each plant-day, or each plant, weighted equally, on the same bootstrap draws as evaluate.py.
  python src/posthoc.py   -> results/posthoc_weighting.csv
"""
import json

import numpy as np
import pandas as pd

from evaluate import PREDS, ROOT, Boot, ci, same_day_pairs

idx = pd.read_csv(ROOT / "data" / "index.csv", keep_default_na=False)
met = json.loads((ROOT / "results" / "metrics.json").read_text())
i, j = same_day_pairs(idx, "test")
boot = Boot(idx, np.flatnonzero(idx.split == "test"))
groups = {"pair (preregistered)": np.arange(len(i)),
          "plant-day": pd.factorize(idx.track_id.astype(str).to_numpy()[i] + idx.time.str[:10].to_numpy()[i])[0],
          "plant": idx.track_id.to_numpy()[i]}  # all nested in plants, so resampling plants keeps each group whole
out = []
for scheme, g in groups.items():
    w = 1 / np.bincount(pd.factorize(g)[0])[pd.factorize(g)[0]]  # every group weighs 1 in total
    res = {}
    for m in ["bioclip2", "bioclip2_tta", "dinov2", "dinov2_tta", "cnn", "cnn_tta"]:
        p = np.load(PREDS / f"{m}.npy").argmax(1)
        res[m] = boot.ratio((p[i] != p[j]) * w, w, i)
        if scheme.startswith("pair"):  # self-check: equal weights reproduce evaluate.py
            assert abs(res[m][0] - met["models"][m]["flip_rate"]["est"]) < 1e-4, m
        out.append({"weighting": scheme, "model": m, **ci(*res[m])})
        if m.endswith("_tta"):
            (e, d), (be, bd) = res[m], res[m[:-4]]
            out.append({"weighting": scheme, "model": f"{m} minus {m[:-4]}", **ci(e - be, {u: d[u] - bd[u] for u in d})})
pd.DataFrame(out).to_csv(ROOT / "results" / "posthoc_weighting.csv", index=False)
print(pd.DataFrame(out).to_string(index=False))
