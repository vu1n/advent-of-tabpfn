"""Nested logistic stack over members' OOF (logit of rank-normalised scores).
Scored on a second split (StratifiedKFold(5, shuffle, 7)) so no row is scored by a stacker
fitted on it. Usage: stack.py [--write NAME] MEMBER [...] (members from out/ and
/mnt/project-files/advent/s6e12-members/)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
DIRS = [Path(__file__).parent / "out", Path("/mnt/project-files/advent/s6e12-members")]
args = sys.argv[1:]; write = None
if args and args[0] == "--write": write = args[1]; args = args[2:]
y = (pd.read_csv("/root/.cache/wade-kaggle/s6e12/train.csv", usecols=["attrition"])["attrition"] == "Yes").astype(int).values
def load(kind, n):
    for d in DIRS:
        p = d / f"{kind}_{n}.npy"
        if p.exists(): return np.load(p)
    raise FileNotFoundError(n)
z = lambda v: norm.ppf((rankdata(v) - 0.5) / len(v))
O = np.column_stack([z(load("oof", n)) for n in args])
for n, c in zip(args, O.T): print(f"{n:16} {roc_auc_score(y, c):.5f}")
oof = np.zeros(len(y))
for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(O, y):
    oof[b] = LogisticRegression(C=1.0, max_iter=1000).fit(O[a], y[a]).decision_function(O[b])
print("nested stack", round(roc_auc_score(y, oof), 5))
lr = LogisticRegression(C=1.0, max_iter=1000).fit(O, y); print("weights", dict(zip(args, np.round(lr.coef_[0], 3))))
if write:
    T = np.column_stack([z(load("test", n)) for n in args])
    ids = pd.read_csv("/root/.cache/wade-kaggle/s6e12/test.csv", usecols=["id"])["id"]
    p = 1 / (1 + np.exp(-lr.decision_function(T)))
    pd.DataFrame({"id": ids, "attrition": p}).to_csv(write, index=False); print("wrote", write)
