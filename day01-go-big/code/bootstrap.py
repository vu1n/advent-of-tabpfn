"""Paired bootstrap of the AUC gain from 10M rows over smaller TabPFN-4 contexts (needs preds/)."""
import os, numpy as np
from sklearn.metrics import roc_auc_score
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = np.load(os.environ.get("HIGGS_NPY", "data/higgs.npy"), mmap_mode="r")
y = np.asarray(D[-500_000:][::10, 0])
P = {n: np.load(f"{OUT}/preds/tabpfn_v4_n{n}_e1.npy") for n in (100_000, 1_000_000, 3_000_000, 10_000_000)}
rng = np.random.default_rng(0); idx = [rng.integers(0, len(y), len(y)) for _ in range(200)]
for a in (100_000, 1_000_000, 3_000_000):
    d = [roc_auc_score(y[i], P[10_000_000][i]) - roc_auc_score(y[i], P[a][i]) for i in idx]
    print(f"10M vs {a:>9,}: +{np.mean(d):.4f}  95% [{np.percentile(d, 2.5):.4f}, {np.percentile(d, 97.5):.4f}]")
