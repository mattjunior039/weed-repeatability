"""The README figure: flip rate of each model before and after each fix (95% intervals), and four
same-day pairs whose call flipped.

  python src/figures.py               -> results/figure.png      (test trays)
  python src/figures.py --split val   -> results/val/figure.png  (layout check)
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from evaluate import CLASSES, MODELS, same_day_pairs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
VARIANTS = {"": ("Baseline", "#257de0"), "_tta": ("Fix 1: flips and rotations", "#f47230"), "_wccn": ("Fix 2: WCCN", "#00b894")}
NAMES = {"bioclip2": "BioCLIP 2 + logistic regression (primary)", "dinov2": "DINOv2 + logistic regression",
         "cnn": "EfficientNet-B0, fine-tuned"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "axes.edgecolor": AXIS, "axes.linewidth": 1})


def flip_panel(fig, met):
    groups = [(m, [s for s in VARIANTS if m + s in met["models"]]) for m in MODELS if m in met["models"]]
    axes = fig.subplots(len(groups), 1, sharex=True, gridspec_kw={"height_ratios": [len(v) for _, v in groups], "hspace": 0.7})
    hi_x = max(met["models"][m + s]["flip_rate"]["plant_ci"][1] for m, v in groups for s in v) * 100
    for ax, (m, variants) in zip(np.atleast_1d(axes), groups):
        for y, s in enumerate(variants):
            f, color = met["models"][m + s]["flip_rate"], VARIANTS[s][1]
            ax.plot([100 * v for v in f["plant_ci"]], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(100 * f["est"], y, "o", ms=8, color=color, mec="white", mew=2, zorder=3)
            if m == MODELS[0] and s in ("", "_tta"):  # label only the headline numbers
                ax.text(100 * f["plant_ci"][1] + hi_x * 0.015, y, f"{100 * f['est']:.1f}%", va="center", color=INK, fontsize=9)
        ax.set_yticks(range(len(variants)), [VARIANTS[s][0] for s in variants])
        ax.set_ylim(len(variants) - 0.5, -0.5)
        ax.set_title(NAMES[m], loc="left", fontsize=9.5, fontweight="bold", pad=4)
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    ax.set_xlim(0, hi_x * 1.12)
    ax.set_xlabel("Flip rate: share of same-day pairs where the species call changed (%)")
    fig.suptitle("How often the call changes between two photos of the same plant on the same day",
                 x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.02, 0.905, f"{met['same_day_pairs']:,} same-day pairs from {met['plants_with_pairs']} plants on {met['trays']} held-out trays. "
             "Dot: flip rate; line: 95% interval, resampling plants.", color=INK2, fontsize=9)
    fig.subplots_adjust(left=0.26, right=0.97, top=0.82, bottom=0.17)


def pairs_panel(fig, split):
    idx = pd.read_csv(ROOT / "data" / "index.csv", keep_default_na=False)
    P = np.load(ROOT / "data" / "preds" / f"{MODELS[0]}.npy")
    i, j = same_day_pairs(idx, split)
    pred, top = P.argmax(1), P.max(1)
    d = pd.DataFrame({"i": i, "j": j, "conf": np.minimum(top[i], top[j]), "species": idx.species.to_numpy()[i]})
    d = d[pred[i] != pred[j]].sort_values("conf", ascending=False).drop_duplicates("species").head(4)
    fig.suptitle(f"Four flips by the primary model ({NAMES[MODELS[0]].split(' +')[0]}): its most confident, one per species",
                 x=0.02, y=0.97, ha="left", fontsize=10, fontweight="bold")
    ratios = [1, 1, 0.3] * 3 + [1, 1]  # two photos per pair, a spacer between pairs
    axes = fig.subplots(1, len(ratios), gridspec_kw={"width_ratios": ratios, "wspace": 0.05})
    for ax in axes:
        ax.set_axis_off()
    for n, row in enumerate(d.itertuples()):
        axes[3 * n].set_title(f"{row.species} plant, {idx.time[row.i][:10]}", loc="left", fontsize=9)
        for ax, k in ((axes[3 * n], row.i), (axes[3 * n + 1], row.j)):
            ax.imshow(Image.open(ROOT / idx.crop[k]))
            ax.text(0.5, -0.05, f"{idx.time[k][11:16]}\n{CLASSES[pred[k]]} {100 * top[k]:.0f}%", transform=ax.transAxes,
                    ha="center", va="top", fontsize=8)
    fig.text(0.02, 0.03, "Under each photo: time taken, then the predicted species and its probability. "
             "Photos: Moving Fields Weed Dataset (Genze et al. 2024), CC BY 4.0.", color=INK2, fontsize=8)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.76, bottom=0.25)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["test", "val"])
    a = p.parse_args()
    out = ROOT / "results" / ("" if a.split == "test" else "val")
    met = json.loads((out / "metrics.json").read_text())
    if "plants_with_pairs" not in met:  # metrics.json written before evaluate.py saved this count
        idx = pd.read_csv(ROOT / "data" / "index.csv", keep_default_na=False)
        met["plants_with_pairs"] = int(pd.unique(idx.track_id.to_numpy()[same_day_pairs(idx, a.split)[0]]).size)
    fig = plt.figure(figsize=(10, 7.4), dpi=200, facecolor="white")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.8, 1])
    flip_panel(top, met)
    pairs_panel(bottom, a.split)
    fig.savefig(out / "figure.png", facecolor="white")
    print(out / "figure.png")


if __name__ == "__main__":
    main()
