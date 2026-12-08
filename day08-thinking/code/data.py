"""The four door-8 datasets and their fixed train/test splits."""
import os, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

def load(ds):
    if ds == "higgs100k":
        D = np.load(os.environ.get("HIGGS_NPY", "data/higgs.npy"), mmap_mode="r")
        ev = np.asarray(D[-500_000:][::10])
        return (pd.DataFrame(np.asarray(D[:100_000, 1:])), np.asarray(D[:100_000, 0]).astype(int),
                pd.DataFrame(ev[:, 1:]), ev[:, 0].astype(int), "clf")
    from sklearn.datasets import fetch_openml
    if ds == "house_sales":     # OpenML 42731: 21,613 King County sales, target price
        d = fetch_openml(data_id=42731, as_frame=True, parser="auto")
        X, y = d.data.copy(), np.log(pd.to_numeric(d.target).to_numpy())   # log price
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
        return Xtr, ytr, Xte, yte, "reg"
    if ds == "credit_g":        # OpenML 31: 1,000 German credit applicants, good/bad
        d = fetch_openml(data_id=31, as_frame=True, parser="auto")
        X, y = d.data.copy(), (d.target == "bad").astype(int).to_numpy()
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
        return Xtr, ytr, Xte, yte, "clf"
    if ds == "bike_hourly":     # OpenML 42712: 17,379 hourly bike rentals 2011-12, rows in time order
        d = fetch_openml(data_id=42712, as_frame=True, parser="auto")
        X, y = d.data.copy(), pd.to_numeric(d.target).to_numpy().astype(float)
        X.insert(0, "t", np.arange(len(X)))          # hour index: the rows are in time order
        cut = int(len(X) * 0.8)                       # train on the first 80%, test on the last 20%
        return X.iloc[:cut], y[:cut], X.iloc[cut:], y[cut:], "reg"
    raise SystemExit(f"unknown dataset {ds}")
