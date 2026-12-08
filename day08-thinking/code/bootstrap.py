"""Paired bootstrap (500 resamples of the test rows) of each Thinking run against Thinking off."""
import os, sys, json, glob, numpy as np
from sklearn.metrics import roc_auc_score
sys.argv = sys.argv[:1]; OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the day directory
sys.path.insert(0, os.path.join(OUT, "code")); from data import load
rng = np.random.default_rng(0)
for ds in ("credit_g", "house_sales", "bike_hourly", "higgs100k"):
    *_, yte, task = load(ds); yte = np.asarray(yte)
    base = np.load(f"{OUT}/preds/{ds}_off.npy"); idx = [rng.integers(0, len(yte), len(yte)) for _ in range(500)]
    f = (lambda y, p: 1 - roc_auc_score(y, p)) if task == "clf" else (lambda y, p: float(np.sqrt(np.mean((y - p) ** 2))))
    for path in sorted(glob.glob(f"{OUT}/preds/{ds}_*.npy")):
        m = os.path.basename(path)[len(ds) + 1:-4]
        if m == "off": continue
        p = np.load(path); d = [100 * (1 - f(yte[i], p[i]) / f(yte[i], base[i])) for i in idx]
        print(f"{ds:12s} {m:13s} error cut {np.mean(d):+.2f}%  95% [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]")
