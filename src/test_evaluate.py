"""Self-check for the pairing and bootstrap in evaluate.py: python src/test_evaluate.py"""
import numpy as np
import pandas as pd

from evaluate import CLASSES, Boot, same_day_pairs

# plant 1: three photos on day 1 (3 pairs) and one on day 2 (none); plant 2: two photos, one day, but in val;
# plant 3: a repeated row of the same photo (not a pair)
idx = pd.DataFrame({
    "track_id": [1, 1, 1, 1, 2, 2, 3, 3],
    "tray_id": [10, 10, 10, 10, 20, 20, 30, 30],
    "split": ["test"] * 4 + ["val"] * 2 + ["test"] * 2,
    "photo": ["a", "b", "c", "d", "e", "f", "g", "g"],
    "time": ["2021-07-01 02:00:00", "2021-07-01 13:00:00", "2021-07-01 14:00:00", "2021-07-02 02:00:00",
             "2021-07-01 02:00:00", "2021-07-01 13:00:00", "2021-07-01 02:00:00", "2021-07-01 02:00:00"]})
i, j = same_day_pairs(idx, "test")
assert sorted(zip(i, j)) == [(0, 1), (0, 2), (1, 2)], list(zip(i, j))
assert list(zip(*same_day_pairs(idx, "val"))) == [(4, 5)]

# ratio estimator: point estimate is pooled; if every plant has the same rate, every draw equals it
rows = np.flatnonzero(idx.split == "test")
b = Boot(idx, rows)
est, d = b.ratio(np.array([1.0, 0, 1]), np.ones(3), np.array([0, 0, 1]))
assert np.isclose(est, 2 / 3) and d["plant"].shape == (2000,)
est, d = b.ratio(np.array([1.0, 1, 2, 2]), np.array([2.0, 2, 4, 4]), np.array([0, 1, 6, 7]))
assert est == 0.5 and np.allclose(d["plant"], 0.5) and np.allclose(d["tray"], 0.5)

# balanced accuracy: perfect = 1, always guessing one class = 1 / classes
K = len(CLASSES)
big = pd.DataFrame({"track_id": np.arange(4 * K), "tray_id": np.arange(4 * K) // 2, "split": "test"})
y = np.repeat(np.arange(K), 4)
b = Boot(big, np.arange(4 * K))
assert np.isclose(b.balanced_accuracy(y, y, np.arange(4 * K))[0], 1)
assert np.isclose(b.balanced_accuracy(np.zeros_like(y), y, np.arange(4 * K))[0], 1 / K)
print("evaluate.py self-check passed")
