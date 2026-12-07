"""Figure and silent captioned video for the S6E12 write-up. Numbers are from LOG.md and the
Kaggle submissions list (public LB), copied here by hand."""
import os, subprocess, tempfile, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBS = [("TabPFN-4 alone,\nall 700k rows", 0.83747), ("Rank blend\nTabPFN-4 + GBMs", 0.83766),
        ("+ per-value target\nencoding (GBMs)", 0.83795), ("Nested stack:\nGBMs + 2 neural nets", 0.83857)]
TOP, MEDIAN, RANK, TEAMS = 0.83945, 0.83757, 269, 977
INK, SUB, BLUE = "#1a1a1a", "#666666", "#257de0"
W, H, DPI = 12.8, 7.2, 100

def lb_fig(k=len(SUBS), caption=""):
    f, ax = plt.subplots(figsize=(W, H), dpi=DPI); f.subplots_adjust(left=.1, right=.95, top=.8, bottom=.27)
    xs = range(len(SUBS))
    ax.plot(list(xs)[:k], [s for _, s in SUBS][:k], color=BLUE, lw=3, marker="o", ms=12, mec="white", mew=2.5)
    for i in range(k): ax.annotate(f"{SUBS[i][1]:.5f}", (i, SUBS[i][1]), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=14, color=INK)
    for y, lab in [(TOP, f"#1 on the board  {TOP}"), (MEDIAN, f"median  {MEDIAN}")]:
        ax.axhline(y, color="#9c9c9c", lw=1.2, ls="--"); ax.text(len(SUBS) - .55, y, lab, fontsize=12, color=SUB, va="bottom", ha="right")
    ax.set_xticks(list(xs)); ax.set_xticklabels([n for n, _ in SUBS], fontsize=12); ax.set_xlim(-.4, len(SUBS) - .5)
    ax.set_ylim(.8372, .8399); ax.set_ylabel("Public leaderboard ROC AUC", fontsize=14); ax.tick_params(axis="y", labelsize=12)
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    f.text(.1, .9, "Kaggle Playground S6E12 (employee attrition): our submissions", fontsize=20, weight="bold", color=INK)
    f.text(.1, .06, caption, fontsize=18, color=INK)
    return f

def slide(title, lines, foot=None):
    f = plt.figure(figsize=(W, H), dpi=DPI)
    f.text(.07, .82, title, fontsize=32, weight="bold", color=INK, va="top")
    for i, l in enumerate(lines): f.text(.07, .64 - i * .09, l, fontsize=20, color=INK, va="top")
    if foot: f.text(.07, .07, foot, fontsize=14, color=SUB)
    return f

if __name__ == "__main__":
    lb_fig().savefig(f"{OUT}/leaderboard.png", dpi=DPI)
    scenes = [
        (slide("Impress the Grandmaster: Track A", ["Kaggle Playground S6E12: will an employee leave?",
              "700k synthetic rows, 28 columns, scored by ROC AUC.",
              "Start with TabPFN-4, then find what the data rewards."], "Advent of TabPFN-4, door 3"), 6),
        (lb_fig(1, "TabPFN-4 with defaults on all 700k rows: 0.83747. It matched a tuned LightGBM out of the box."), 6),
        (slide("What the data told us", ["The generator gives each distinct value its own attrition rate:",
              "burnout 4.9 vs 5.0 moves attrition from 0.237 to 0.333.",
              "So every value is a category. We encoded that per value.",
              "It helped the GBMs (+0.0007 CV). TabPFN already saw it in context."]), 9),
        (lb_fig(3, "Rank blends with GBMs, then per-value target encoding: 0.83795."), 6),
        (lb_fig(4, f"A nested stack with two neural members: 0.83857, rank {RANK} of {TEAMS}."), 7),
        (slide("Honest findings", ["More rows did not help TabPFN-4 here: flat from 90k to 350k",
              "on the same validation rows. An early '200k beats 100k' was a split artefact.",
              "In the final stack, TabPFN-4 got a slightly negative weight.",
              "The top public scores come from stacking 200+ public models."],
              "Write-up, full log and code: github.com/vu1n/advent-of-tabpfn/tree/main/day03-impress-the-grandmaster"), 10),
    ]
    tmp = tempfile.mkdtemp(); paths = []
    for i, (fig, sec) in enumerate(scenes):
        p = f"{tmp}/s{i:02d}.png"; fig.savefig(p, dpi=DPI); plt.close(fig); paths.append((p, sec))
    fade, args, filt, off, prev = 0.4, [], [], 0.0, "[0:v]"
    for p, sec in paths: args += ["-loop", "1", "-t", str(sec), "-i", p]
    for i in range(1, len(paths)):
        off += paths[i - 1][1] - fade
        filt.append(f"{prev}[{i}:v]xfade=transition=fade:duration={fade}:offset={off:.2f}[v{i}]"); prev = f"[v{i}]"
    filt.append(f"{prev}format=yuv420p[out]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args, "-filter_complex", ";".join(filt), "-map", "[out]",
                    "-r", "30", "-c:v", "libx264", "-crf", "23", "-movflags", "+faststart", f"{OUT}/video/s6e12.mp4"], check=True)
    print("ok", sum(s for _, s in paths))
