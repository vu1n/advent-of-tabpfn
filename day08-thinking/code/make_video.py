"""Silent captioned video for door 8 from summary.json -> video/thinking.mp4 (stills + crossfades)."""
import os, json, subprocess, tempfile, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.image as mpimg
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = {(r["dataset"], r["mode"]): r for r in json.load(open(f"{OUT}/summary.json"))}
INK, SUB = "#1a1a1a", "#666666"; W, H, DPI = 12.8, 7.2, 100

def slide(title, lines, foot=None):
    f = plt.figure(figsize=(W, H), dpi=DPI)
    f.text(.07, .82, title, fontsize=32, weight="bold", color=INK, va="top")
    for i, l in enumerate(lines): f.text(.07, .64 - i * .09, l, fontsize=20, color=INK, va="top")
    if foot: f.text(.07, .07, foot, fontsize=14, color=SUB)
    return f

def bars(title, items, caption):
    """items: (label, error cut %, credits, colour)"""
    f, ax = plt.subplots(figsize=(W, H), dpi=DPI); f.subplots_adjust(left=.3, right=.9, top=.8, bottom=.2)
    y = range(len(items))[::-1]
    ax.barh(list(y), [i[1] for i in items], color=[i[3] for i in items], height=.55)
    for yy, (lab, v, cr, _) in zip(y, items):
        ax.text(max(v, 0) + .1, yy, f"{v:+.1f}%   ({cr/1000:,.0f}k credits)", va="center", fontsize=14, color=INK)
    ax.set_yticks(list(y)); ax.set_yticklabels([i[0] for i in items], fontsize=15)
    ax.axvline(0, color="#9c9c9c", lw=1); ax.set_xlabel("Error cut vs Thinking off", fontsize=14)
    ax.set_xlim(min(-.5, min(i[1] for i in items) - .3), max(i[1] for i in items) * 1.6 + .5)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(left=False, labelsize=12)
    f.text(.07, .9, title, fontsize=22, weight="bold", color=INK); f.text(.07, .06, caption, fontsize=18, color=INK)
    return f

def picture(path, caption):
    f = plt.figure(figsize=(W, H), dpi=DPI); ax = f.add_axes([.04, .14, .92, .84]); ax.imshow(mpimg.imread(path)); ax.axis("off")
    f.text(.07, .05, caption, fontsize=18, color=INK); return f

B, G, O, P = "#257de0", "#00b894", "#f47230", "#6a4ce2"
e = lambda ds, m: S[(ds, m)]["err_cut"]; c = lambda ds, m: S[(ds, m)]["credits"]
scenes = [
    (slide("TabPFN-4 Thinking: when is it worth it?", ["Thinking spends extra fit time to improve predictions.",
        "We switched it off, to micro (5 min) and to mini (15 min)", "on four datasets, and counted accuracy, time and credits."],
        "Advent of TabPFN-4, door 8"), 6),
    (bars("Where Thinking paid off: time-ordered data, with time_col", [
        ("Bike rentals, micro + time_col", e("bike_hourly", "micro"), c("bike_hourly", "micro"), G),
        ("Bike rentals, micro, no time_col", e("bike_hourly", "micro-notime"), c("bike_hourly", "micro-notime"), "#9c9c9c")],
        "RMSE -1.4% (95% CI 0.6 to 2.1%). Without the time column: nothing."), 7),
    (bars("Where it didn't: random splits, no structure", [
        ("House sales, micro", e("house_sales", "micro"), c("house_sales", "micro"), O),
        ("credit-g, micro (300 test rows)", e("credit_g", "micro"), c("credit_g", "micro"), B)],
        "House sales: zero. credit-g: +2%, but the 95% CI runs from -3% to +7%."), 7),
    (bars("HIGGS: Thinking vs simply adding rows", [
        ("100k rows, Thinking micro", e("higgs100k", "micro"), c("higgs100k", "micro"), P),
        ("100k rows, Thinking mini", e("higgs100k", "mini"), c("higgs100k", "mini"), P),
        ("300k rows, Thinking off", e("higgs100k", "off, 300k rows"), c("higgs100k", "off, 300k rows"), "#9c9c9c"),
        ("1M rows, Thinking off", e("higgs100k", "off, 1M rows"), c("higgs100k", "off, 1M rows"), "#9c9c9c")],
        "More rows bought about 30x more improvement per credit than Thinking."), 8),
    (picture(f"{OUT}/pareto.png", "All runs: error cut against credits spent."), 6),
    (slide("Billing and time", ["A Thinking quote is a reservation: 247k (micro), 742k (mini).",
        "Unused fit time is refunded: credit-g's 23 s fit cost about 19k.",
        "Mini returned the micro model on 3 of 4 datasets.",
        "On opening night, the queue (4-53 min) took longer than the fits."]), 8),
    (slide("Marzipan's rule of thumb", ["1. Rows ordered in time, or in groups? Thinking + time_col / group_col.",
        "2. Can you add rows? Do that first.", "3. Start with micro. If it finishes early, more effort won't help.",
        "4. Batch jobs only: submit_fit() now, collect later."],
        "Code, results and rerun: github.com/vu1n/advent-of-tabpfn/tree/main/day08-thinking"), 9),
]
tmp = tempfile.mkdtemp(); os.makedirs(f"{OUT}/video", exist_ok=True); paths = []
for i, (fig, sec) in enumerate(scenes):
    p = f"{tmp}/s{i:02d}.png"; fig.savefig(p, dpi=DPI); plt.close(fig); paths.append((p, sec))
fade, args, filt, off, prev = 0.4, [], [], 0.0, "[0:v]"
for p, sec in paths: args += ["-loop", "1", "-t", str(sec), "-i", p]
for i in range(1, len(paths)):
    off += paths[i - 1][1] - fade
    filt.append(f"{prev}[{i}:v]xfade=transition=fade:duration={fade}:offset={off:.2f}[v{i}]"); prev = f"[v{i}]"
filt.append(f"{prev}scale=1280:720,format=yuv420p[out]")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args, "-filter_complex", ";".join(filt), "-map", "[out]",
                "-r", "30", "-c:v", "libx264", "-crf", "23", "-movflags", "+faststart", f"{OUT}/video/thinking.mp4"], check=True)
print("ok", sum(s for _, s in paths))
