"""LightGBM on the same HIGGS rows: train on the first N, early-stop on rows 10.0M-10.1M
(never used for training), score the same 50k eval rows as the TabPFN runs."""
import sys, json, time, os, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the day directory
n = int(sys.argv[1])
D = np.load(os.environ.get("HIGGS_NPY", "data/higgs.npy"), mmap_mode="r")
ev = np.asarray(D[-500_000:][::10]); va = np.asarray(D[10_000_000:10_100_000])
tr = lgb.Dataset(np.asarray(D[:n, 1:]), np.asarray(D[:n, 0]))
params = dict(objective="binary", learning_rate=0.1, num_leaves=255, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)
t0 = time.time()
m = lgb.train(params, tr, 5000, valid_sets=[lgb.Dataset(va[:, 1:], va[:, 0])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
t1 = time.time(); p = m.predict(ev[:, 1:]); t2 = time.time()
r = dict(tag=f"lgb_n{n}", train_rows=n, eval_rows=len(ev), best_iter=m.best_iteration,
         auc=roc_auc_score(ev[:, 0], p), acc=accuracy_score(ev[:, 0], p > .5),
         fit_s=t1 - t0, predict_s=t2 - t1, hardware="4 vCPU, 15 GB RAM", params=params)
os.makedirs(f"{OUT}/preds", exist_ok=True); os.makedirs(f"{OUT}/results", exist_ok=True)
np.save(f"{OUT}/preds/lgb_n{n}.npy", p)
json.dump(r, open(f"{OUT}/results/lgb_n{n}.json", "w"), indent=1)
print(r["tag"], r["auc"], r["best_iter"], round(r["fit_s"]))
