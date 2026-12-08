"""Table + Pareto plot for door 8. Credits per run: Thinking fits are billed by the server's fit time
(the quote is a reservation; unused time is refunded). We estimate each fit's charge as fit seconds x the
quote's rate (micro: 247,200 credits / 300 s = 824/s), plus the quoted predict. Summed over the day,
this matches the account's usage delta within 1% (see README)."""
import os, json, glob, numpy as np, tabpfn_client as tc, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the day directory
tc.set_access_token(os.environ["TABPFN_TOKEN"])
RATE = 247_200 / 300
R = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/results/*.json"))]
def credits(r):
    if r["mode"] == "off": return r["quote_fit_or_predict"]
    Xtr = np.zeros((r["train_rows"], r["n_features"])); Xte = np.zeros((r["test_rows"], r["n_features"]))
    pred = tc.estimate_cost(Xtr, Xte, operation="thinking_predict", model_version="v4", n_estimators=4).estimated_cost
    return round(RATE * r["server_timings"]["fit"]["fit_s"]) + pred
def err(r): return 1 - r["roc_auc"] if r["task"] == "clf" else r["rmse"]
rows = []
for r in R:
    base = next(b for b in R if b["dataset"] == r["dataset"] and b["mode"] == "off")
    st = r["server_timings"]["fit"] if isinstance(r.get("server_timings"), dict) else {}
    rows.append(dict(dataset=r["dataset"], mode=r["mode"], metric="ROC AUC" if r["task"] == "clf" else "RMSE",
                     score=r["roc_auc"] if r["task"] == "clf" else r["rmse"], err_cut=100 * (1 - err(r) / err(base)),
                     server_fit_s=st.get("fit_s") or 0.0, queue_s=st.get("queue_wait_s") or 0.0,
                     wall_s=r["fit_s"] + r["predict_s"], credits=credits(r)))
# the other way to spend credits on HIGGS: more rows, no Thinking (from door 1, same 50k eval rows)
G = os.path.join(OUT, "..", "day01-go-big", "results")
for n in (300_000, 1_000_000):
    g = json.load(open(f"{G}/tabpfn_v4_n{n}_e1.json"))
    base = next(b for b in R if b["dataset"] == "higgs100k" and b["mode"] == "off")
    rows.append(dict(dataset="higgs100k", mode=f"off, {n//1000}k rows" if n < 1e6 else "off, 1M rows", metric="ROC AUC",
                     score=g["auc"], err_cut=100 * (1 - (1 - g["auc"]) / (1 - base["roc_auc"])), server_fit_s=0.0, queue_s=0.0,
                     wall_s=g["fit_s"] + g["predict_s"], credits=g["quote"]))
json.dump(rows, open(f"{OUT}/summary.json", "w"), indent=1)
order = {"off": 0, "micro": 1, "mini": 2}
torder = {**order, "micro-notime": 1.5}
for x in sorted(rows, key=lambda x: (x["dataset"], torder.get(x["mode"], 3))):
    print(f'| {x["dataset"]} | {x["mode"]} | {x["score"]:.4f} | {x["err_cut"]:+.1f}% | {x["server_fit_s"]:.0f} s | {x["queue_s"]/60:.0f} min | {x["wall_s"]/60:.1f} min | {x["credits"]:,} |')
# plot: error reduction vs credits, one panel, one series per dataset (Thinking path) + HIGGS more-rows path
C = {"credit_g": ("#257de0", "credit-g (700 rows)"), "house_sales": ("#f47230", "House sales (17k)"),
     "bike_hourly": ("#00b894", "Bike hourly, time-ordered (14k)"), "higgs100k": ("#6a4ce2", "HIGGS (100k)")}
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200); fig.subplots_adjust(left=.1, right=.72, top=.86, bottom=.13)
for ds, (c, name) in C.items():
    pts = sorted([x for x in rows if x["dataset"] == ds and x["mode"] in order], key=lambda x: order[x["mode"]])
    if not pts: continue
    ax.plot([p["credits"] for p in pts], [p["err_cut"] for p in pts], color=c, lw=2, marker="o", ms=8, mec="white", mew=2, label=name)
    labs = []
    for p in pts[1:]:   # merge labels of runs that landed on the same fit (mini stopped as early as micro)
        if labs and abs(labs[-1][1]["err_cut"] - p["err_cut"]) < .05 and p["credits"] / labs[-1][1]["credits"] < 1.1:
            labs[-1][0] += " = " + p["mode"]
        else: labs.append([p["mode"], p])
    for lab, p in labs: ax.annotate(lab, (p["credits"], p["err_cut"]), xytext=(6, 5), textcoords="offset points", fontsize=8, color="#555")
alt = [x for x in rows if x["mode"].startswith("off, ")]
base = next(x for x in rows if x["dataset"] == "higgs100k" and x["mode"] == "off")
ax.plot([base["credits"]] + [a["credits"] for a in alt], [0] + [a["err_cut"] for a in alt], color="#6a4ce2", lw=2, ls="--",
        marker="s", ms=7, mec="white", mew=2, label="HIGGS: more rows instead")
for a in alt: ax.annotate(a["mode"].replace("off, ", ""), (a["credits"], a["err_cut"]), xytext=(6, -12), textcoords="offset points", fontsize=8, color="#555")
nt = [x for x in rows if x["mode"] == "micro-notime"]
for p in nt:
    ax.plot([p["credits"]], [p["err_cut"]], marker="o", ms=8, mfc="white", mec="#00b894", mew=2, ls="none")
    ax.annotate("micro, no time_col", (p["credits"], p["err_cut"]), xytext=(6, -12), textcoords="offset points", fontsize=8, color="#555")
ax.axhline(0, color="#9c9c9c", lw=1)
ax.set_xscale("log"); ax.set_xlabel("Credits per run (fit + predict)"); ax.set_ylabel("Error cut vs Thinking off (%)\n(1 - AUC, or RMSE)")
ax.grid(color="#e6e6e6"); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
fig.suptitle("TabPFN-4: what Thinking buys per credit, vs Thinking off", x=.02, ha="left", fontsize=12)
fig.savefig(f"{OUT}/pareto.png")
