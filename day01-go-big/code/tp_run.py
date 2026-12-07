"""One TabPFN fit on HIGGS: train on the first N rows, predict a fixed 50k eval set from the
standard 500k test tail. Writes results/<tag>.json and preds/<tag>.npy."""
import os, sys, json, time, numpy as np, tabpfn_client as tc
from sklearn.metrics import roc_auc_score, accuracy_score
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the day directory
n = int(sys.argv[1]); mv = sys.argv[2] if len(sys.argv) > 2 else "v4"
ne = int(sys.argv[3]) if len(sys.argv) > 3 else 1
tag = f"tabpfn_{mv}_n{n}_e{ne}"
D = np.load(os.environ.get("HIGGS_NPY", "data/higgs.npy"), mmap_mode="r")
ev = np.asarray(D[-500_000:][::10])            # 50k eval rows, every 10th of the test tail
Xtr, ytr = np.asarray(D[:n, 1:]), np.asarray(D[:n, 0]).astype(int)
tc.set_access_token(os.environ["TABPFN_TOKEN"])
q = tc.estimate_cost(Xtr, ev[:, 1:], n_estimators=ne, model_version=mv).estimated_cost
u0 = tc.get_api_usage()
clf = tc.TabPFNClassifier(n_estimators=ne, model_path=f"{mv}_default")
t0 = time.time(); clf.fit(Xtr, ytr); t1 = time.time()
p = clf.predict_proba(ev[:, 1:])[:, 1]; t2 = time.time()
r = dict(tag=tag, model=mv, n_estimators=ne, train_rows=n, eval_rows=len(ev), quote=q,
         auc=roc_auc_score(ev[:, 0], p), acc=accuracy_score(ev[:, 0], p > .5),
         fit_s=t1 - t0, predict_s=t2 - t1, usage_before=u0, usage_after=tc.get_api_usage())
try: r["server_timings"] = clf.get_timings()
except Exception as e: r["server_timings"] = repr(e)
os.makedirs(f"{OUT}/results", exist_ok=True); os.makedirs(f"{OUT}/preds", exist_ok=True)
np.save(f"{OUT}/preds/{tag}.npy", p)
json.dump(r, open(f"{OUT}/results/{tag}.json", "w"), indent=1)
print(json.dumps(r, indent=1))
