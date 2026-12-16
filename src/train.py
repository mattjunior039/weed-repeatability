"""Train the classifiers; write class probabilities for every crop to data/preds/<name>.npy (rows = index.csv).

  python src/train.py lr    logistic regression on frozen DINOv2 and BioCLIP 2 embeddings: plain, Fix 1 (TTA,
                            once embed.py --tta has run) and Fix 2 (WCCN); plus DINOv2 on background patches only
  python src/train.py cnn   fine-tuned EfficientNet-B0: plain and Fix 1 (TTA)
Validation accuracy of each is written to results/val_accuracy.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from crop import CLASSES, SEED
from evaluate import same_day_pairs

ROOT = Path(__file__).resolve().parents[1]
EMB, PREDS = ROOT / "data" / "emb", ROOT / "data" / "preds"
K = len(CLASSES)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def logreg(X, y):  # the Cambridge setting, not tuned
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(X, y)


def wccn(V, diffs, d=128, alpha=0.5):
    """Fix 2, ported from insect-image-dna tools/wccn.py: PCA to d dimensions, then whiten the within-plant
    covariance of same-plant differences, shrunk halfway to the scaled identity. Returns the transform."""
    mean = V.mean(0)
    P = np.linalg.svd(V - mean, full_matrices=False)[2][:d]
    Dz = diffs @ P.T
    W = np.cov(np.vstack([Dz, -Dz]).T) / 2
    W = (1 - alpha) * W + alpha * np.trace(W) / d * np.eye(d)
    ev, evec = np.linalg.eigh(W)
    T = evec @ np.diag(ev ** -0.5) @ evec.T
    return lambda X: unit((X - mean) @ P.T @ T)


def save(name, P, idx, y):
    PREDS.mkdir(parents=True, exist_ok=True)
    np.save(PREDS / f"{name}.npy", P.astype(np.float32))
    val = (idx.split == "val").to_numpy() & ~np.isnan(P).any(1)
    if val.any():
        acc = float((P[val].argmax(1) == y[val]).mean())
        f = ROOT / "results" / "val_accuracy.json"
        d = json.loads(f.read_text()) if f.exists() else {}
        d[name] = round(acc, 4)
        f.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
        print(f"{name}: validation accuracy {acc:.3f}")


def lr(idx, y):
    tr, test = (idx.split == "train").to_numpy(), (idx.split == "test").to_numpy()
    i, j = same_day_pairs(idx, "train")
    for m in ["dinov2", "bioclip2"]:
        E = unit(np.load(EMB / f"{m}.npy"))
        clf = logreg(E[tr], y[tr])
        save(m, clf.predict_proba(E), idx, y)
        Z = wccn(E[tr], E[i] - E[j])(E)
        save(f"{m}_wccn", logreg(Z[tr], y[tr]).predict_proba(Z), idx, y)
        if (EMB / f"{m}_tta.npy").exists():
            T = unit(np.load(EMB / f"{m}_tta.npy"))  # (n_test, 8 copies, d)
            assert (T[:, 0] * E[test]).sum(1).min() > 0.999, "copy 0 must be the plain test crop (row alignment)"
            P = np.full((len(idx), K), np.nan)
            P[test] = clf.predict_proba(T.reshape(-1, T.shape[-1])).reshape(len(T), 8, K).mean(1)
            save(f"{m}_tta", P, idx, y)
    B = np.load(EMB / "dinov2_bg.npy")
    ok = ~np.isnan(B).any(1)
    P = np.full((len(idx), K), np.nan)
    P[ok] = logreg(unit(B[ok & tr]), y[ok & tr]).predict_proba(unit(B[ok]))
    save("bg_dinov2", P, idx, y)


def cnn(idx, y, epochs=5):
    import timm
    import torch
    from torchvision import transforms as T
    from embed import DEV, Images, dihedral

    @torch.inference_mode()
    def probs(paths, tta=False):
        m.eval()
        out = []
        for x in torch.utils.data.DataLoader(Images(paths, plain), batch_size=32 if tta else 128, num_workers=8):
            x = x.to(DEV)
            z = m(dihedral(x).flatten(0, 1)).softmax(-1).unflatten(0, (len(x), 8)).mean(1) if tta else m(x).softmax(-1)
            out.append(z.float().cpu().numpy())
        return np.concatenate(out)

    torch.manual_seed(SEED)
    m = timm.create_model("efficientnet_b0", pretrained=True, num_classes=K).to(DEV)
    cfg = timm.data.resolve_data_config({}, model=m)
    norm = [T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])]
    plain = T.Compose(norm)
    tr, va, te = (np.flatnonzero(idx.split == s) for s in ("train", "val", "test"))
    aug = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip()] + norm)
    dl = torch.utils.data.DataLoader(Images(idx.crop[tr], aug, y[tr]),
                                     batch_size=64, shuffle=True, num_workers=8, persistent_workers=True,
                                     generator=torch.Generator().manual_seed(SEED))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    ckpt, best = ROOT / "data" / "cnn.pt", -1.0
    for ep in range(epochs):
        m.train()
        for b, (x, t) in enumerate(dl):
            loss = torch.nn.functional.cross_entropy(m(x.to(DEV)), t.to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
            print(f"\repoch {ep + 1} batch {b + 1}/{len(dl)} loss {loss.item():.3f}", end="", flush=True)
        acc = float((probs(idx.crop[va]).argmax(1) == y[va]).mean())
        print(f"\nepoch {ep + 1}: validation accuracy {acc:.3f}")
        if acc > best:  # keep the epoch with the best validation accuracy
            best = acc
            torch.save(m.state_dict(), ckpt)
    m.load_state_dict(torch.load(ckpt))
    save("cnn", probs(idx.crop), idx, y)
    P = np.full((len(idx), K), np.nan)
    P[te] = probs(idx.crop[te], tta=True)
    save("cnn_tta", P, idx, y)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["lr", "cnn"])
    a = p.parse_args()
    idx = pd.read_csv(ROOT / "data" / "index.csv", keep_default_na=False)
    y = idx.species.map({c: k for k, c in enumerate(CLASSES)}).to_numpy()
    (lr if a.what == "lr" else cnn)(idx, y)
