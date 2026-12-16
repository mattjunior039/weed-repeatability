"""Crop the eight classes' plants from their tray photos, split trays 70/15/15, write data/index.csv.

Also cuts one plant-free 224 px background patch per crop from the same photo (background test).
Usage: python src/crop.py   (reads data/raw/gt.csv and data/raw/jpegs/<folder>/<tray>.zip)
"""
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CLASSES = ["ALOMY", "ARTVU", "ECHCG", "POAAN", "PULDY", "SOLNI", "SORFR", "ZEALP"]
SOWN = ["ALOMY", "ARTVU", "ECHCG", "POAAN", "PULDY", "SOLNI", "SORVU", "ZEAMX"]  # tray folders sown with them
SEED = 20261216
SIZE = 224


def load_gt():
    g = pd.read_csv(DATA / "raw" / "gt.csv")
    g["folder"] = g.filename.str.split("/").str[0]
    stamp = g.filename.str.extract(r"_(\d{4}Y\d{2}M\d{2}D_\d{2}H\d{2}M\d{2}S)_img$")[0]
    g["time"] = pd.to_datetime(stamp, format="%YY%mM%dD_%HH%MM%SS")
    g = g[g.folder.isin(SOWN)]
    return g[g.tray_id.isin(g.tray_id[g.label_id.isin(CLASSES)])]  # SORVU/ZEAMX: only the Freya/Palladium trays


def split_trays(g):
    """Within each sown species, shuffled trays: 15% test, 15% val (at least one each), the rest train."""
    rng = np.random.default_rng(SEED)
    rows = []
    for f in SOWN:
        trays = np.sort(g.loc[g.folder == f, "tray_id"].unique())
        rng.shuffle(trays)
        k = max(1, round(0.15 * len(trays)))
        rows += [(t, f, "test" if i < k else "val" if i < 2 * k else "train") for i, t in enumerate(trays)]
    return pd.DataFrame(rows, columns=["tray_id", "sown", "split"])


def square(x0, y0, x1, y1, W, H):
    """Square window on the box centre, side = longer box side, shifted to stay inside the photo."""
    s = max(x1 - x0, y1 - y0)
    left = round(min(max((x0 + x1 - s) / 2, 0), max(W - s, 0)))
    top = round(min(max((y0 + y1 - s) / 2, 0), max(H - s, 0)))
    return left, top, left + s, top + s


def plant_free(boxes, rng, tries=50):
    """A SIZE x SIZE window that overlaps no annotated plant box, inside the area the boxes span
    (the soil, not the tray frame), or None."""
    (lx, ly), (hx, hy) = boxes[:, :2].min(0), boxes[:, 2:].max(0)
    if hx - lx <= SIZE or hy - ly <= SIZE:
        return None
    for _ in range(tries):
        x, y = int(rng.integers(lx, hx - SIZE)), int(rng.integers(ly, hy - SIZE))
        hit = (boxes[:, 0] < x + SIZE) & (boxes[:, 2] > x) & (boxes[:, 1] < y + SIZE) & (boxes[:, 3] > y)
        if not hit.any():
            return x, y, x + SIZE, y + SIZE
    return None


def do_tray(job):
    zpath, photos = job
    out = []
    with zipfile.ZipFile(zpath) as z:
        # look photos up by tray + timestamp: maize zips name them ZEAMX_..., gt.csv says ZEALP_...
        member = {n.split("_", 1)[1]: n for n in z.namelist() if n.endswith(".jpeg")}
        for fname, all_boxes, sel in photos:
            im = Image.open(z.open(member[fname.rsplit("/", 1)[1].split("_", 1)[1] + ".jpeg"])).convert("RGB")
            W, H = im.size
            for bbox_id, x0, y0, x1, y1 in (map(int, r) for r in sel):
                crop = f"data/crops/{bbox_id}.jpg"
                im.crop(square(x0, y0, x1, y1, W, H)).resize((SIZE, SIZE), Image.BICUBIC).save(ROOT / crop, quality=95)
                win = plant_free(all_boxes, np.random.default_rng([SEED, bbox_id]))
                bg = f"data/bg/{bbox_id}.jpg" if win else ""
                if win:
                    im.crop(win).save(ROOT / bg, quality=95)
                out.append((bbox_id, crop, bg))
    return out


def main():
    g = load_gt()
    splits = split_trays(g)
    splits.to_csv(DATA / "splits.csv", index=False)
    (DATA / "crops").mkdir(exist_ok=True)
    (DATA / "bg").mkdir(exist_ok=True)
    box = ["xmin", "ymin", "xmax", "ymax"]
    jobs = []
    for (folder, tray), d in g.groupby(["folder", "tray_id"]):
        photos = [(f, dd[box].to_numpy(), list(dd.loc[dd.label_id.isin(CLASSES), ["bbox_id"] + box].itertuples(index=False, name=None)))
                  for f, dd in d.groupby("filename")]
        jobs.append((DATA / "raw" / "jpegs" / folder / f"{tray}.zip", [p for p in photos if p[2]]))
    with ProcessPoolExecutor() as ex:
        paths = pd.DataFrame([r for res in ex.map(do_tray, jobs) for r in res], columns=["bbox_id", "crop", "bg"])

    idx = (g[g.label_id.isin(CLASSES)].merge(paths, on="bbox_id").merge(splits[["tray_id", "split"]], on="tray_id")
           .rename(columns={"label_id": "species", "filename": "photo"}))
    idx["area"] = (idx.xmax - idx.xmin) * (idx.ymax - idx.ymin)
    idx = idx[["bbox_id", "crop", "bg", "track_id", "tray_id", "species", "split", "photo", "time", "area"]]
    idx.sort_values("bbox_id").to_csv(DATA / "index.csv", index=False)

    # self-checks: no tray or plant in two splits, every class in every split, nothing lost
    assert idx.groupby("tray_id").split.nunique().max() == 1 and idx.groupby("track_id").split.nunique().max() == 1
    # evaluate.py pairs photos by track_id and date alone, so a plant must never span two trays
    assert idx.groupby("track_id").tray_id.nunique().max() == 1, "a track_id spans two trays"
    counts = idx.groupby(["species", "split"]).track_id.nunique().unstack().reindex(CLASSES)
    assert counts.notna().all().all(), counts
    assert len(idx) == g.label_id.isin(CLASSES).sum()
    print("plants per class and split:\n", counts[["train", "val", "test"]].to_string())
    print("trays per split:", splits.split.value_counts().to_dict(), " crops:", len(idx),
          " background patches:", (idx.bg != "").sum())


if __name__ == "__main__":
    main()
