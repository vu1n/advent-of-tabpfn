"""TabPFN-4 with Thinking off vs on (micro, mini) on one dataset; writes results/<ds>_<mode>.json.
usage: run.py DATASET MODE   (DATASET: higgs100k | house_sales | credit_g | bike_hourly; MODE: off | micro | mini | low)"""
import os, sys, json, time, re, numpy as np, pandas as pd, tabpfn_client as tc
from sklearn.metrics import roc_auc_score, accuracy_score, mean_squared_error, r2_score, log_loss
from sklearn.model_selection import train_test_split
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the day directory
ds, mode = sys.argv[1], sys.argv[2]
notime = mode.endswith("-notime"); mode = mode.removesuffix("-notime")   # ablation: Thinking without time_col

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from data import load

Xtr, ytr, Xte, yte, task = load(ds)
tc.set_access_token(os.environ["TABPFN_TOKEN"])
def used(): return int(re.search(r"used (\d+)", tc.get_api_usage()).group(1))
kw = dict(model_path="v4_default")
if mode != "off":
    kw.update(thinking_mode=True, thinking_effort=mode, thinking_metric="roc_auc" if task == "clf" else "rmse")
    if ds == "bike_hourly" and not notime: kw["time_col"] = "t"     # Thinking-only: tell it the rows are ordered in time
M = tc.TabPFNClassifier(**kw) if task == "clf" else tc.TabPFNRegressor(**kw)
if mode == "off": quote = tc.estimate_cost(Xtr, Xte).estimated_cost
else: quote = tc.estimate_cost(Xtr, operation="thinking_fit", thinking_effort=mode).estimated_cost
u0 = used(); t0 = time.time(); M.fit(Xtr, ytr); t1 = time.time()
if task == "clf":
    p = M.predict_proba(Xte)[:, 1]; t2 = time.time()
    metrics = dict(roc_auc=roc_auc_score(yte, p), accuracy=accuracy_score(yte, p > .5), log_loss=log_loss(yte, p))
else:
    p = M.predict(Xte); t2 = time.time()
    metrics = dict(rmse=float(np.sqrt(mean_squared_error(yte, p))), r2=r2_score(yte, p))
time.sleep(2); u1 = used()
mode = mode + ("-notime" if notime else "")
r = dict(dataset=ds, mode=mode, task=task, train_rows=len(Xtr), test_rows=len(Xte), n_features=Xtr.shape[1],
         **metrics, fit_s=t1 - t0, predict_s=t2 - t1, quote_fit_or_predict=quote, credits_charged=u1 - u0)
try: r["server_timings"] = M.get_timings()
except Exception as e: r["server_timings"] = repr(e)
np.save(f"{OUT}/preds/{ds}_{mode}.npy", p)
json.dump(r, open(f"{OUT}/results/{ds}_{mode}.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in r.items() if k != "server_timings"}, default=str))
