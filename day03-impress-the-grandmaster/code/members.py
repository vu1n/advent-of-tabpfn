"""Stack members on the community split: StratifiedKFold(5, shuffle=True, random_state=42)
over train.csv in file order. Each member writes oof_<name>.npy and test_<name>.npy in
advent/stack/out. Usage: members.py NAME [NAME ...]"""
import sys, time, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
OUT = Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
D = "/root/.cache/wade-kaggle/s6e12/"
tr = pd.read_csv(D + "train.csv"); te = pd.read_csv(D + "test.csv")
y = (tr.pop("attrition") == "Yes").astype(int).values
cols = [c for c in tr.columns if c != "id"]
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
A = 20.0

def te_fit(Xt, yt, Xa):
    p0 = yt.mean(); out = {}
    for c in cols:
        s = pd.DataFrame({"v": Xt[c].astype(str).values, "y": yt}).groupby("v")["y"].agg(["sum", "count"])
        out["te_" + c] = Xa[c].astype(str).map((s["sum"] + A * p0) / (s["count"] + A)).fillna(p0).values
    return pd.DataFrame(out, index=Xa.index)

def inner_te(Xt, yt, k=5):
    rs = np.random.RandomState(0).permutation(len(Xt)) % k
    return pd.concat([te_fit(Xt[rs != j], yt[rs != j], Xt[rs == j]) for j in range(k)]).loc[Xt.index]

def raw(Xt, Xp):
    Ft, Fp = Xt[cols].copy(), Xp[cols].copy()
    for c in cols:
        if Ft[c].dtype == object or Ft[c].dtype == bool:
            cat = pd.CategoricalDtype(sorted(Ft[c].astype(str).unique()))
            Ft[c] = Ft[c].astype(str).astype(cat); Fp[c] = Fp[c].astype(str).astype(cat)
    return Ft, Fp

def with_te(Xt, yt, Xp):
    Ft, Fp = raw(Xt, Xp)
    return Ft.join(inner_te(Xt, yt)), Fp.join(te_fit(Xt, yt, Xp))

def lgb_model():
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.02, num_leaves=15, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5, verbose=-1, n_jobs=4)
def xgb_model():
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=2000, learning_rate=0.02, max_depth=4, subsample=0.8, colsample_bytree=0.5, min_child_weight=20, enable_categorical=True, tree_method="hist", n_jobs=4)
def cat_model():
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=1500, learning_rate=0.06, depth=6, verbose=0, thread_count=4)
def logit_tokens():
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=0.05, max_iter=2000)

def tokens(Xt, Xp):
    from sklearn.preprocessing import OneHotEncoder
    enc = OneHotEncoder(handle_unknown="ignore", min_frequency=20, dtype=np.float32)
    return enc.fit_transform(Xt[cols].astype(str)), enc.transform(Xp[cols].astype(str))
def glm_model():
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=0.1, max_iter=3000, solver="lbfgs")
def nb_model():
    from sklearn.naive_bayes import BernoulliNB
    return BernoulliNB(alpha=1.0)

MEMBERS = {
    "glm_tok": (tokens, glm_model),
    "nb_tok": (tokens, nb_model),
    "lgb_te": (with_te, lgb_model),
    "xgb_te": (with_te, xgb_model),
    "lgb_raw": (raw, lgb_model),
}

def glmboost(name):
    """LightGBM (shallow) started from a token GLM's cross-fitted logit, on raw + TE."""
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold as SKF
    def glm_logit(Xt, yt, Xp):
        A_, B_ = tokens(Xt, Xp); return glm_model().fit(A_, yt).decision_function(B_)
    def cross(Xt, yt):
        out = np.zeros(len(yt))
        for i, o in SKF(5, shuffle=True, random_state=1).split(np.zeros(len(yt)), yt):
            out[o] = glm_logit(Xt.iloc[i], yt[i], Xt.iloc[o])
        return out
    mk = lambda: lgb.LGBMClassifier(n_estimators=1500, learning_rate=0.02, num_leaves=4, min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5, verbose=-1, n_jobs=4)
    def fit_pred(Xt, yt, Xp):
        Ft, Fp = with_te(Xt, yt, Xp); it, ip = cross(Xt, yt), glm_logit(Xt, yt, Xp)
        m = mk().fit(Ft, yt, init_score=it); return 1 / (1 + np.exp(-(m.predict(Fp, raw_score=True) + ip)))
    oof = np.zeros(len(y)); t = time.time()
    for k, (a, b) in enumerate(FOLDS):
        oof[b] = fit_pred(tr.iloc[a], y[a], tr.iloc[b]); print(name, "fold", k, round(roc_auc_score(y[b], oof[b]), 5), f"{time.time()-t:.0f}s", flush=True)
    print(name, "OOF AUC", round(roc_auc_score(y, oof), 5), flush=True); np.save(OUT / f"oof_{name}.npy", oof)
    np.save(OUT / f"test_{name}.npy", fit_pred(tr, y, te)); print(name, "done", flush=True)

def run(name):
    if name == "glmboost": return glmboost(name)
    feats, model = MEMBERS[name]
    oof = np.zeros(len(y)); t = time.time()
    for k, (a, b) in enumerate(FOLDS):
        Xa, Xb = (feats(tr.iloc[a], y[a], tr.iloc[b]) if feats is with_te else feats(tr.iloc[a], tr.iloc[b]))
        oof[b] = model().fit(Xa, y[a]).predict_proba(Xb)[:, 1]
        print(name, "fold", k, round(roc_auc_score(y[b], oof[b]), 5), f"{time.time()-t:.0f}s", flush=True)
    print(name, "OOF AUC", round(roc_auc_score(y, oof), 5), flush=True)
    np.save(OUT / f"oof_{name}.npy", oof)
    Xa, Xb = (feats(tr, y, te) if feats is with_te else feats(tr, te))
    np.save(OUT / f"test_{name}.npy", model().fit(Xa, y).predict_proba(Xb)[:, 1])
    print(name, "done", f"{time.time()-t:.0f}s", flush=True)

if __name__ == "__main__":
    for n in sys.argv[1:]: run(n)
