"""Embed crops with a frozen model into data/emb/, rows aligned with data/index.csv.

  python src/embed.py dinov2|bioclip2          every crop             -> <model>.npy      (n, d)
  python src/embed.py dinov2 --bg              background patches     -> <model>_bg.npy   (n, d), NaN where none
  python src/embed.py dinov2|bioclip2 --tta    test crops, 8 flips and 90-degree rotations each
                                                                      -> <model>_tta.npy  (n_test, 8, d)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
DEV = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


class Images(Dataset):
    def __init__(self, paths, tf, labels=None):
        self.paths, self.tf, self.labels = list(paths), tf, labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = self.tf(Image.open(ROOT / self.paths[i]).convert("RGB"))
        return x if self.labels is None else (x, int(self.labels[i]))


def dihedral(x):
    """The 8 flips/rotations of an image batch (B, C, H, W) -> (B, 8, C, H, W); copy 0 is the original."""
    return torch.stack([torch.rot90(t, k, (2, 3)) for t in (x, x.flip(3)) for k in range(4)], 1)


def encoder(name):
    if name == "dinov2":  # same weights and preprocessing as the Cambridge project
        import timm
        m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
        cfg = timm.data.resolve_data_config({}, model=m)
        cfg.update(input_size=(3, 224, 224), crop_pct=1.0)
        return m.eval().to(DEV), timm.data.create_transform(**cfg)
    import open_clip
    m, _, tf = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
    return m.eval().to(DEV).encode_image, tf


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["dinov2", "bioclip2"])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--bg", action="store_true")
    g.add_argument("--tta", action="store_true")
    a = p.parse_args()
    idx = pd.read_csv(ROOT / "data" / "index.csv", keep_default_na=False)
    rows = idx.index[idx.bg != ""] if a.bg else idx.index[idx.split == "test"] if a.tta else idx.index
    paths = idx.loc[rows, "bg" if a.bg else "crop"]
    fwd, tf = encoder(a.model)
    out = []
    for x in DataLoader(Images(paths, tf), batch_size=32 if a.tta else 128, num_workers=8):
        x = x.to(DEV)
        f = fwd(dihedral(x).flatten(0, 1)).unflatten(0, (len(x), 8)) if a.tta else fwd(x)
        out.append(f.float().cpu().numpy())
        print(f"\r{sum(map(len, out))}/{len(paths)}", end="", flush=True)
    F = np.concatenate(out)
    if a.bg:
        full = np.full((len(idx), F.shape[1]), np.nan, np.float32)
        full[rows] = F
        F = full
    (ROOT / "data" / "emb").mkdir(exist_ok=True)
    np.save(ROOT / "data" / "emb" / f"{a.model}{'_bg' if a.bg else '_tta' if a.tta else ''}.npy", F)
    print(f"\n{a.model}: {F.shape}")


if __name__ == "__main__":
    main()
