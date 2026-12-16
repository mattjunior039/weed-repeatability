"""Accuracy, flip rate, confidence gap and the background test on held-out trays, as defined in PLAN.md.

  python src/evaluate.py               test trays       -> results/metrics.json, results/breakdown.csv
  python src/evaluate.py --split val   validation trays -> results/val/ (pipeline checks only)
95% percentile intervals from 2,000 cluster-bootstrap draws over plants (primary) and trays (secondary).
Every model is scored on the same draws, so fix-minus-baseline differences are paired.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "data" / "preds"
CLASSES = ["ALOMY", "ARTVU", "ECHCG", "POAAN", "PULDY", "SOLNI", "SORFR", "ZEALP"]  # same order as crop.py
MODELS = ["bioclip2", "dinov2", "cnn"]  # bioclip2 is the primary model
FIXES = ["tta", "wccn"]  # Fix 1 (primary), Fix 2
UNITS = {"plant": "track_id", "tray": "tray_id"}
DRAWS, SEED = 2000, 20261216


def same_day_pairs(idx, split):
    """Positional pairs (i, j), i < j: same plant, same calendar day, different photo, within one split."""
    d = idx.assign(pos=np.arange(len(idx)), date=idx.time.str[:10])
    m = d[d.split == split].merge(d[d.split == split], on=["track_id", "date"])
    m = m[(m.pos_x < m.pos_y) & (m.photo_x != m.photo_y)]
    return m.pos_x.to_numpy(), m.pos_y.to_numpy()


class Boot:
    """Resampling weights over the split's plants and trays, drawn once and shared by every model."""

    def __init__(self, idx, rows):
        rng = np.random.default_rng(SEED)
        self.code, self.W = {}, {}
        for u, col in UNITS.items():
            c = np.full(len(idx), -1)
            c[rows] = pd.factorize(idx[col].to_numpy()[rows])[0]
            G = c.max() + 1
            self.code[u], self.W[u] = c, rng.multinomial(G, np.full(G, 1 / G), size=DRAWS)

    def ratio(self, num, den, at):
        """sum(num) / sum(den) and its bootstrap draws; item k belongs to the plant and tray of crop at[k]."""
        draws = {}
        with np.errstate(invalid="ignore", divide="ignore"):
            for u, W in self.W.items():
                g = self.code[u][at]
                draws[u] = (W @ np.bincount(g, num, W.shape[1])) / (W @ np.bincount(g, den, W.shape[1]))
        return num.sum() / den.sum(), draws

    def balanced_accuracy(self, pred, y, at):
        """Mean per-class recall over the crops at[]; chance is 1 / number of classes."""
        per = [self.ratio(((pred == c) & (y == c)).astype(float), (y == c).astype(float), at) for c in range(len(CLASSES))]
        return np.mean([e for e, _ in per]), {u: np.nanmean([d[u] for _, d in per], 0) for u in UNITS}


def ci(est, draws):
    out = {"est": round(float(est), 4)}
    for u, d in draws.items():
        out[f"{u}_ci"] = [round(float(v), 4) for v in np.nanpercentile(d, [2.5, 97.5])]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["test", "val"])
    a = p.parse_args()
    out = ROOT / "results" / ("" if a.split == "test" else "val")
    out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(ROOT / "data" / "index.csv", keep_default_na=False)
    y = idx.species.map({c: k for k, c in enumerate(CLASSES)}).to_numpy()
    rows = np.flatnonzero(idx.split == a.split)
    i, j = same_day_pairs(idx, a.split)
    boot = Boot(idx, rows)
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    # audit trail: the plan and the code this run used, and whether tracked files had uncommitted changes
    res = {"split": a.split, "plan_md_commit": git("log", "-1", "--format=%h %cI", "--", "PLAN.md"),
           "code_commit": git("log", "-1", "--format=%h %cI"),
           "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
           "crops": len(rows), "plants": int(idx.track_id[rows].nunique()),
           "plants_with_pairs": int(pd.unique(idx.track_id.to_numpy()[i]).size),
           "trays": int(idx.tray_id[rows].nunique()), "same_day_pairs": len(i), "models": {}}
    draws, flips = {}, {}
    for name in [m + s for m in MODELS for s in ["", *("_" + f for f in FIXES)]]:
        f = PREDS / f"{name}.npy"
        if not f.exists():
            continue
        P = np.load(f)
        if np.isnan(P[rows]).any():  # TTA predictions exist for test trays only
            continue
        pred, top = P.argmax(1), P.max(1)
        flips[name] = (pred[i] != pred[j]).astype(float)
        draws[name] = {"accuracy": boot.ratio((pred[rows] == y[rows]).astype(float), np.ones(len(rows)), rows),
                       "flip_rate": boot.ratio(flips[name], np.ones(len(i)), i),
                       "confidence_gap": boot.ratio(np.abs(top[i] - top[j]), np.ones(len(i)), i)}
        r = res["models"][name] = {k: ci(*v) for k, v in draws[name].items()}
        base = name.rsplit("_", 1)[0]
        if base != name and base in draws:
            r["minus_baseline"] = {k: ci(e - draws[base][k][0], {u: d[u] - draws[base][k][1][u] for u in UNITS})
                                   for k, (e, d) in draws[name].items()}

    # breakdowns (descriptive): light, plant age, plant size, species
    t = pd.to_datetime(idx.time)
    day = ((t.dt.hour >= 6) & (t.dt.hour < 20)).to_numpy()
    age = (t.dt.normalize() - t.groupby(idx.track_id).transform("min").dt.normalize()).dt.days.to_numpy()
    area = idx.area.to_numpy()

    def quartiles(x):
        c = pd.qcut(x, 4, duplicates="drop")
        return np.asarray(c.astype(str)), [str(v) for v in c.categories]

    factors = {"light": (np.where(day[i] & day[j], "day-day", np.where(day[i] | day[j], "night-day", "night-night")),
                         ["night-night", "day-day", "night-day"]),
               "plant_age_days": quartiles(age[i]),
               "box_area_px": quartiles((area[i] + area[j]) / 2),
               "species": (idx.species.to_numpy()[i], CLASSES)}
    table = []
    for name in (n for n in MODELS if n in flips):
        for fac, (lev, order) in factors.items():
            for L in order:
                mask = (lev == L).astype(float)
                if mask.any():
                    table.append({"model": name, "factor": fac, "level": L, "pairs": int(mask.sum()),
                                  **ci(*boot.ratio(flips[name] * mask, mask, i))})
    pd.DataFrame(table).to_csv(out / "breakdown.csv", index=False)

    # background test: plant-free patches from held-out trays vs the DINOv2 plant model on the same crops
    if (PREDS / "bg_dinov2.npy").exists() and "dinov2" in draws:
        B, D = np.load(PREDS / "bg_dinov2.npy"), np.load(PREDS / "dinov2.npy")
        ok = rows[~np.isnan(B[rows]).any(1)]
        res["background_test"] = {"crops_with_patch": len(ok), "chance": round(1 / len(CLASSES), 4),
                                  "background_only_balanced_accuracy": ci(*boot.balanced_accuracy(B[ok].argmax(1), y[ok], ok)),
                                  "plant_balanced_accuracy_same_crops": ci(*boot.balanced_accuracy(D[ok].argmax(1), y[ok], ok))}

    (out / "metrics.json").write_text(json.dumps(res, indent=1) + "\n")
    for name, r in res["models"].items():
        print(f"{name:14s} acc {r['accuracy']['est']:.3f}  flip {r['flip_rate']['est']:.4f} {r['flip_rate']['plant_ci']}"
              f"  gap {r['confidence_gap']['est']:.4f}")
    print(json.dumps(res.get("background_test"), indent=1))


if __name__ == "__main__":
    main()
