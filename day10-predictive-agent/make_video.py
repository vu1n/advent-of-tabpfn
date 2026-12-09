"""Silent captioned video from the saved transcripts -> video/tinsel.mp4 (stills + crossfades)."""
import json, os, re, subprocess, tempfile, textwrap, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = os.path.dirname(os.path.abspath(__file__))
INK, SUB, BLUE, GREEN, ORANGE = "#1a1a1a", "#666666", "#257de0", "#00b894", "#f47230"
W, H, DPI = 12.8, 7.2, 100
COL = {"lookup": GREEN, "prediction": BLUE, "ambiguous": ORANGE}

def slide(title, lines, foot=None, size=20):
    f = plt.figure(figsize=(W, H), dpi=DPI)
    f.text(.06, .86, title, fontsize=30, weight="bold", color=INK, va="top")
    for i, l in enumerate(lines): f.text(.06, .68 - i * .085, l, fontsize=size, color=INK, va="top")
    if foot: f.text(.06, .06, foot, fontsize=14, color=SUB)
    return f

def plain(s):
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s); return s.replace("—", "-")

def transcript(name, max_lines=11, fs=13.5):
    t = json.load(open(f"{D}/transcripts/{name}.json"))
    r = t["route"] or {}; kind = r.get("kind", "?")
    f = plt.figure(figsize=(W, H), dpi=DPI)
    f.text(.06, .91, f"{t['data']}:", fontsize=15, color=SUB)
    long_q = len(t["question"]) > 110
    q = textwrap.wrap(f"“{t['question']}”", 92 if long_q else 70)
    f.text(.06, .86, "\n".join(q), fontsize=17 if long_q else 21, weight="bold", color=INK, va="top")
    f.text(.06, .73, f" {kind.upper()} ", fontsize=16, weight="bold", color="white", va="top",
           bbox=dict(boxstyle="round,pad=0.3", fc=COL.get(kind, SUB), ec="none"))
    f.text(.2, .73, "\n".join(textwrap.wrap(plain(r.get("reason", "")), 80)), fontsize=14, color=INK, va="top")
    tools = [s["tool"] for s in t["steps"] if s["tool"] != "route"]
    f.text(.06, .615, "Tools: " + (", ".join(tools) or "none"), fontsize=13, color=SUB, va="top")
    body, run = [], []
    for l in [l for l in plain(t["answer"]).splitlines() if l.strip() and not l.startswith("Route:")]:
        if re.match(r"\s*\d+\.\s", l):          # pack numbered lists four to a line
            run.append(l.strip())
            if len(run) == 4: body.append("    ".join(run)); run = []
            continue
        if run: body.append("    ".join(run)); run = []
        body.append(l)
    if run: body.append("    ".join(run))
    wrapped = [w for l in body for w in textwrap.wrap(l, 105)][:max_lines]
    f.text(.06, .56, "\n".join(wrapped), fontsize=fs, color=INK, va="top", linespacing=1.45)
    return f

ev = json.load(open(f"{D}/transcripts/route_eval.json"))["results"]
ok = sum(r["expected"] == r["got"] for r in ev); clear = [r for r in ev if r["expected"] != "ambiguous"]
score = open(f"{D}/transcripts/02_predict_churn_risk_scored.txt").read().splitlines()
scenes = [
    (slide("Tinsel: knows when a question is a prediction", ["An LLM agent for one table and one question.",
        "Lookups (“how many”, “which was”) go to SQL over the data.",
        "Predictions (“will”, “likely”, “what if”) go to TabPFN-4,",
        "with uncertainty, a holdout check and the features that mattered."], "Advent of TabPFN-4, door 10"), 6),
    (transcript("01_lookup_churned_m2m"), 7),
    (transcript("02_predict_churn_risk", 18, 11.5), 12),
    (slide("Did the churn predictions hold up?", ["The 542 'current customers' had their real outcome hidden from Tinsel.",
        *[s.replace("current customers,", "customers:") for s in score]], size=19), 8),
    (transcript("04_predict_whatif_rainy_monday", 15, 12), 11),
    (transcript("05_ambiguous_fiber"), 9),
    (slide("Routing benchmark: 24 labelled questions", [f"{ok}/24 routed as labelled; {sum(r['expected'] == r['got'] for r in clear)}/{len(clear)} on the clear-cut ones.",
        "The one clear-cut miss chose 'ambiguous' and still estimated the what-if.",
        "Two 'ambiguous' questions went to lookup with a stated reading.", "Only the routing step runs here: no TabPFN credits."]), 7),
    (slide("How it fits together", ["route  ->  sql (DuckDB)  or  predict (tabpfn-client, TabPFN-4)",
        "predict checks limits, picks classification or regression,", "drops ID columns, runs a holdout check vs a naive baseline,",
        "and one batched call for permutation importance."], "Code and transcripts: github.com/vu1n/advent-of-tabpfn/tree/main/day10-predictive-agent"), 8),
]
tmp = tempfile.mkdtemp(); os.makedirs(f"{D}/video", exist_ok=True); paths = []
for i, (fig, sec) in enumerate(scenes):
    p = f"{tmp}/s{i:02d}.png"; fig.savefig(p, dpi=DPI); plt.close(fig); paths.append((p, sec))
fade, args, filt, off, prev = 0.4, [], [], 0.0, "[0:v]"
for p, sec in paths: args += ["-loop", "1", "-t", str(sec), "-i", p]
for i in range(1, len(paths)):
    off += paths[i - 1][1] - fade
    filt.append(f"{prev}[{i}:v]xfade=transition=fade:duration={fade}:offset={off:.2f}[v{i}]"); prev = f"[v{i}]"
filt.append(f"{prev}scale=1280:720,format=yuv420p[out]")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args, "-filter_complex", ";".join(filt), "-map", "[out]",
                "-r", "30", "-c:v", "libx264", "-crf", "23", "-movflags", "+faststart", f"{D}/video/tinsel.mp4"], check=True)
print("ok", sum(s for _, s in paths))
