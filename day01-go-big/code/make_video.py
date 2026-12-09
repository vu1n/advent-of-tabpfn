"""Silent captioned explainer video for the Go Big entry: results/*.json -> video/go_big.mp4.
Each scene is a still frame held for a few seconds; ffmpeg stitches them with crossfades."""
import os, json, glob, subprocess, tempfile, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = [json.load(open(f)) for f in glob.glob(f"{OUT}/results/*.json")]
def series(pfx): return sorted([(r["train_rows"], r["auc"], r["fit_s"] + r["predict_s"]) for r in R if r["tag"].startswith(pfx) and r.get("n_estimators", 1) == 1])
T4, T35, LG = series("tabpfn_v4_"), series("tabpfn_v3.5_"), series("lgb_")
E4 = {r["train_rows"]: r for r in R if r["tag"].startswith("tabpfn_v4_") and r.get("n_estimators") == 4}
C4, C35, CL, INK, SUB = "#257de0", "#f47230", "#00b894", "#1a1a1a", "#666666"
W, H, DPI = 12.8, 7.2, 100
def fmt(n): return f"{n/1e6:g}M" if n >= 1e6 else f"{n/1e3:g}k"

def text_slide(title, lines, foot=None):
    f = plt.figure(figsize=(W, H), dpi=DPI); f.patch.set_facecolor("white")
    f.text(.07, .82, title, fontsize=34, weight="bold", color=INK, va="top")
    for i, l in enumerate(lines): f.text(.07, .64 - i * .095, l, fontsize=21, color=INK, va="top")
    if foot: f.text(.07, .07, foot, fontsize=14, color=SUB)
    return f

def curve(k4, show35=False, showlgb=False, caption="", metric="auc"):
    f, ax = plt.subplots(figsize=(W, H), dpi=DPI); f.subplots_adjust(left=.1, right=.86, top=.8, bottom=.2)
    j = 1 if metric == "auc" else 2
    def draw(S, c, m, name, n=None):
        S = S[:n] if n is not None else S
        if not S: return
        x = [s[0] for s in S]; y = [s[j] for s in S]
        ax.plot(x, y, color=c, lw=3, marker=m, ms=11, mec="white", mew=2.5)
        lab = f"{name}  {y[-1]:.3f}" if metric == "auc" else f"{name}  {y[-1]:,.0f} s"
        ax.annotate(lab, (x[-1], y[-1]), xytext=(12, 0), textcoords="offset points", va="center", fontsize=15, color=INK)
    if showlgb: draw(LG, CL, "^", "LightGBM")
    if show35: draw(T35, C35, "s", "TabPFN-3.5")
    draw(T4, C4, "o", "TabPFN-4", k4)
    ax.set_xscale("log"); ax.set_xlim(7e4, 4e7)
    if metric == "auc": ax.set_ylim(.805, .876); ax.set_ylabel("ROC AUC, same 50k held-out rows", fontsize=14)
    else: ax.set_yscale("log"); ax.set_ylim(3, 3000); ax.set_ylabel("Wall time, fit + predict (seconds)", fontsize=14)
    ax.set_xticks([1e5, 3e5, 1e6, 3e6, 1e7]); ax.set_xticklabels(["100k", "300k", "1M", "3M", "10M"], fontsize=13)
    ax.set_xlabel("Training rows in TabPFN's context", fontsize=14); ax.tick_params(labelsize=13)
    ax.grid(color="#e6e6e6"); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    f.text(.1, .9, "HIGGS: 11M rows, 28 physics features, signal vs background", fontsize=20, weight="bold", color=INK)
    f.text(.1, .06, caption, fontsize=19, color=INK)
    return f

t4 = {n: a for n, a, _ in T4}; l4 = {n: a for n, a, _ in LG}; t35 = {n: a for n, a, _ in T35}
tm4 = {n: s for n, _, s in T4}; tml = {n: s for n, _, s in LG}; tm35 = {n: s for n, _, s in T35}
scenes = [
    (text_slide("Go Big with TabPFN-4", ["TabPFN-4 fits 10 million rows in one context.",
        "Does a model actually get better with all of them?", "", "We gave it HIGGS at five sizes, from 100k to 10M rows."],
        "Advent of TabPFN-4, door 1, track 3: get the most out of it"), 6),
    (text_slide("Setup", ["Training set: the first N rows of HIGGS, N = 100k ... 10M",
        "Evaluation: the same 50k held-out rows for every run",
        "TabPFN-4: API defaults, 1 estimator, no tuning, no features",
        "Baselines: TabPFN-3.5 and LightGBM on the same rows"]), 8),
    (curve(1, caption=f"100k rows: AUC {t4[100_000]:.3f}"), 3),
    (curve(2, caption=f"300k rows: {t4[300_000]:.3f}"), 2.5),
    (curve(3, caption=f"1M rows: {t4[1_000_000]:.3f}"), 2.5),
    (curve(4, caption=f"3M rows: {t4[3_000_000]:.3f}"), 2.5),
    (curve(5, caption=f"10M rows: {t4[10_000_000]:.3f}. The last step is the biggest: no plateau yet."), 5),
    (curve(5, show35=True, caption=f"TabPFN-3.5 stops near 1M rows ({t35[1_000_000]:.3f}). On those rows 4 scores higher."), 5),
    (curve(5, show35=True, showlgb=True, caption=f"LightGBM on all 10M rows ({l4[10_000_000]:.3f}) matches TabPFN-4 at 1M."), 6),
    (curve(5, show35=True, showlgb=True, metric="time",
           caption=f"Time: 10M rows took {tm4[10_000_000]/60:.1f} min. At 1M, 4 was ~{tm35[1_000_000]/tm4[1_000_000]:.0f}x faster than 3.5."), 7),
    (text_slide("With the API default of 4 estimators", [f"10M rows: AUC {E4[10_000_000]['auc']:.3f} (1 estimator: {t4[10_000_000]:.3f})",
        f"1M rows: AUC {E4[1_000_000]['auc']:.3f} (1 estimator: {t4[1_000_000]:.3f})",
        f"10M rows took {(E4[10_000_000]['fit_s'] + E4[10_000_000]['predict_s'])/60:.0f} min and {E4[10_000_000]['quote']/1e6:.2f}M credits.",
        "More estimators add a little; more rows add a lot more."]), 7),
    (text_slide("What the extra rows buy", [f"+{t4[10_000_000]-t4[100_000]:.3f} AUC from 100k to 10M rows, +{t4[10_000_000]-t4[3_000_000]:.3f} from 3M",
        "Paired bootstrap 95% interval for 3M to 10M: +0.0095 to +0.0117",
        "Above 1M rows the credit quote was flat (547k credits)",
        "So on HIGGS: give it everything you have."]), 8),
    (text_slide("Caveats", ["One dataset. On a synthetic Kaggle set (S6E12),",
        "more rows bought TabPFN-4 nothing. Measure on your data.",
        "LightGBM was lightly tuned and not fully converged at 10M.",
        "Wall times: hosted API vs a 4-vCPU box."],
        "Code, results and one-command rerun: github.com/vu1n/advent-of-tabpfn/tree/main/day01-go-big"), 8),
]
tmp = tempfile.mkdtemp(); os.makedirs(f"{OUT}/video", exist_ok=True)
paths = []
for i, (fig, sec) in enumerate(scenes):
    p = f"{tmp}/s{i:02d}.png"; fig.savefig(p, dpi=DPI); plt.close(fig); paths.append((p, sec))
# stills -> one clip each, then crossfade-chain them
fade, args, filt = 0.4, [], []
for p, sec in paths: args += ["-loop", "1", "-t", str(sec), "-i", p]
off, prev = 0.0, "[0:v]"
for i in range(1, len(paths)):
    off += paths[i - 1][1] - fade
    filt.append(f"{prev}[{i}:v]xfade=transition=fade:duration={fade}:offset={off:.2f}[v{i}]"); prev = f"[v{i}]"
filt.append(f"{prev}format=yuv420p[out]")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args, "-filter_complex", ";".join(filt), "-map", "[out]",
                "-r", "30", "-c:v", "libx264", "-crf", "23", "-movflags", "+faststart", f"{OUT}/video/go_big.mp4"], check=True)
print(f"{OUT}/video/go_big.mp4", sum(s for _, s in paths), "s")
