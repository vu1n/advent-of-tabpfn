"""AUC vs training rows on HIGGS (fixed 50k eval rows) and wall time, from results/*.json."""
import json, glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the day directory
R = [json.load(open(f)) for f in glob.glob(f"{OUT}/results/*.json")]
S = {"TabPFN-4, 1 estimator": ("#257de0", "o", lambda r: r["tag"].startswith("tabpfn_v4_") and r["n_estimators"] == 1),
     "TabPFN-3.5": ("#f47230", "s", lambda r: r["tag"].startswith("tabpfn_v3.5_") and r["n_estimators"] == 1),
     "TabPFN-4, 4 estimators": ("#257de0", "D", lambda r: r["tag"].startswith("tabpfn_v4_") and r["n_estimators"] == 4),
     "LightGBM": ("#00b894", "^", lambda r: r["tag"].startswith("lgb_"))}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=200)
for ax, key, ylab in [(axes[0], "auc", "ROC AUC on 50k held-out rows"), (axes[1], "wall", "Wall time, fit + predict (s)")]:
    for name, (c, m, f) in S.items():
        rs = sorted([r for r in R if f(r)], key=lambda r: r["train_rows"])
        if not rs: continue
        x = [r["train_rows"] for r in rs]
        y = [r["auc"] if key == "auc" else r["fit_s"] + r["predict_s"] for r in rs]
        ax.plot(x, y, color=c, lw=2, ls="--" if "4 estimators" in name else "-", marker=m, ms=8, mec="white", mew=2, label=name)
        ax.annotate(name, (x[-1], y[-1]), xytext=(8, 10 if "4 est" in name else 0), textcoords="offset points", va="center", fontsize=9, color="#333")
        if key == "auc":
            ax.annotate(f"{y[-1]:.3f}", (x[-1], y[-1]), xytext=(8, -2 if "4 est" in name else -12), textcoords="offset points", va="center", fontsize=8, color="#666")
    ax.set_xscale("log"); ax.set_xlabel("Training rows (first N of HIGGS)")
    ax.set_ylabel(ylab); ax.grid(color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    if key == "wall": ax.set_yscale("log")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_xlim(right=ax.get_xlim()[1] * 4)
axes[0].legend(frameon=False, loc="lower right", fontsize=9)
fig.suptitle("HIGGS (11M rows): what more context buys TabPFN-4", x=0.01, ha="left", fontsize=12)
fig.tight_layout(); fig.savefig(f"{OUT}/scale_curve.png")
for r in sorted(R, key=lambda r: (r["tag"].split("_n")[0], r["train_rows"])):
    print(f'{r["tag"]:28s} {r["train_rows"]:>10,} auc {r["auc"]:.4f} acc {r["acc"]:.4f} time {r["fit_s"]+r["predict_s"]:7.1f}s quote {r.get("quote","")}')
