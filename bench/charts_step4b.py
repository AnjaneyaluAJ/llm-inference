"""Step 4b charts from results/step4b (same style as bench/charts_step4a.py).

Reads summary.csv and minutes.csv (written by bench/step4b_analyze.py).

Usage: python bench/charts_step4b.py results/step4b results/step4b/charts
"""
import csv, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
ROWS = {(r["engine"], r["arm"], int(r["sessions"])): r for r in csv.DictReader(open(D / "summary.csv"))}
MINS = list(csv.DictReader(open(D / "minutes.csv")))

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3de"
ENGINES = ["vllm", "sglang"]
NAME = {"vllm": "vLLM", "sglang": "SGLang"}
COL = {"vllm": "#2a78d6", "sglang": "#eb6834"}
ARMS = ["fp8kv", "fp8kv-cap", "fp8kv-gateway"]
ANAME = {"fp8kv": "No limit", "fp8kv-cap": "Engine cap on running requests", "fp8kv-gateway": "Gateway on active conversations"}
ACOL = {"fp8kv": "#8a8984", "fp8kv-cap": "#c2410c", "fp8kv-gateway": "#0f766e"}
K = {"vllm": 10, "sglang": 9}
LOADS = [16, 32]
GOOD, BAD, MID = "#0f766e", "#c2410c", "#b9b7af"
KICK = "Inference, Part 4b: past the cache limit"
plt.rcParams.update({"font.family": "Helvetica Neue", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})


def v(e, a, s, k):
    x = ROWS[(e, a, s)][k]
    return float(x) if x not in ("", None) else None


def figure(title, sub):
    fig = plt.figure(figsize=(12, 12), dpi=100, facecolor=SURFACE)
    fig.text(0.07, 0.92, KICK.upper(), fontsize=15, color=COL["vllm"], weight="bold")
    fig.text(0.07, 0.865, title, fontsize=34, weight="bold", va="center")
    fig.text(0.07, 0.81, sub, fontsize=17, color=INK2, va="center")
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.08, 0.08], color="#dcdbd5", lw=1.5))
    fig.text(0.07, 0.045, "github.com/AnjaneyaluAJ/llm-inference", fontsize=16, color=INK2, va="center")
    fig.text(0.93, 0.045, "Anjaneyalu Thippaiah", fontsize=16, color=INK2, va="center", ha="right")
    return fig


def style(ax, fs=15):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=fs, length=0, pad=8)


def arm_legend(fig, y):
    h = [plt.Rectangle((0, 0), 1, 1, color=ACOL[a], label=ANAME[a]) for a in ARMS]
    fig.legend(handles=h, loc="center left", bbox_to_anchor=(0.07, y), ncol=3, frameon=False, fontsize=13)


# 1. Turns per minute by arm ----------------------------------------------------------------------
fig = figure("Cap the conversations, not the requests", "Agent turns completed per minute, one L40S, Qwen3-32B 4-bit, FP8 KV cache")
for i, e in enumerate(ENGINES):
    ax = fig.add_axes((0.09 + i * 0.45, 0.25, 0.39, 0.46)); style(ax, 13)
    bw = 0.26
    for j, a in enumerate(ARMS):
        for k, s in enumerate(LOADS):
            x = k + (j - 1) * bw
            y = v(e, a, s, "turns_per_min")
            ax.bar(x, y, width=bw - 0.03, color=ACOL[a], zorder=3)
            ax.text(x, y + 0.8, f"{y:.1f}", ha="center", va="bottom", fontsize=12, color=INK)
    ax.set_xticks([0, 1], [f"{s} sessions" for s in LOADS], fontsize=13)
    ax.set_ylim(0, 46); ax.set_xlim(-0.55, 1.55)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"{NAME[e]}  (K = {K[e]})", fontsize=17, loc="left", pad=10, color=COL[e], weight="bold")
    if i == 0:
        ax.set_ylabel("turns per minute", fontsize=13)
arm_legend(fig, 0.765)
fig.text(0.07, 0.145, "K = KV cache tokens / 16,000, fixed before the run. The engine cap runs at most K requests at once; the\n"
         "gateway lets at most K conversations be active and queues the rest. The cap stays within 10% of no limit;\n"
         "the gateway serves 1.5-3.4x. One 30-minute run per bar, measured from minute 3.",
         fontsize=14, color=INK2, va="center")
fig.savefig(OUT / "01_turns.png", facecolor=SURFACE); plt.close(fig)

# 2. Minute by minute, vLLM ----------------------------------------------------------------------
fig = figure("The gateway stops the thrashing", "vLLM: turns started in each measured minute, coloured by the cache's hit rate")
panels = [("fp8kv", 16), ("fp8kv-cap", 16), ("fp8kv", 32), ("fp8kv-gateway", 32)]
for i, (a, s) in enumerate(panels):
    pts = [(int(m["minute"]), int(m["turns_started"]), float(m["cached_fraction"]) if m["cached_fraction"] else None)
           for m in MINS if (m["engine"], m["arm"], int(m["sessions"])) == ("vllm", a, s)]
    ax = fig.add_axes((0.09, 0.62 - i * 0.135, 0.84, 0.095)); style(ax, 11)
    cols = [MID if f is None else GOOD if f >= 0.6 else BAD if f < 0.5 else MID for _, _, f in pts]
    ax.bar([p[0] for p in pts], [p[1] for p in pts], width=0.8, color=cols, zorder=3)
    tpm, th = v("vllm", a, s, "turns_per_min"), int(v("vllm", a, s, "thrash_minutes"))
    ax.set_title(f"{ANAME[a]}, {s} sessions: {tpm:.1f} turns/min, {th} of 27 minutes thrashing", fontsize=13, loc="left",
                 pad=5, color=INK)
    ax.set_xlim(3.4, 30.6); ax.set_ylim(0, 60); ax.set_yticks([0, 30, 60])
    ax.set_xticks(range(4, 31), [str(m) if (m % 5 == 0 or m == 4) and i == 3 else "" for m in range(4, 31)], fontsize=11)
    ax.grid(axis="x", visible=False)
    if i == 3:
        ax.set_xlabel("minute of the run", fontsize=13)
h = [plt.Rectangle((0, 0), 1, 1, color=GOOD, label="cache hitting (≥ 0.60 of prompt tokens cached)"),
     plt.Rectangle((0, 0), 1, 1, color=BAD, label="thrashing (< 0.50)"),
     plt.Rectangle((0, 0), 1, 1, color=MID, label="in between")]
fig.legend(handles=h, loc="center left", bbox_to_anchor=(0.07, 0.765), ncol=3, frameon=False, fontsize=13)
fig.text(0.07, 0.145, "16 sessions need about 210k tokens of KV room; vLLM has 173,056 in FP8 (184,320 with the cap). With\n"
         "no limit or the cap, the cache swings between hitting and thrashing. With the gateway (10 active\n"
         "conversations), every minute of the 32-session run from minute 7 on is at 0.84-0.89 cached.",
         fontsize=14, color=INK2, va="center")
fig.savefig(OUT / "02_minutes.png", facecolor=SURFACE); plt.close(fig)

# 3. Conversation time: waiting vs serving ---------------------------------------------------------
fig = figure("Waiting in line still finishes sooner", "Mean minutes per conversation, 12 turns, waiting included (Little's law)")
for i, e in enumerate(ENGINES):
    ax = fig.add_axes((0.30, 0.50 - i * 0.24, 0.62, 0.18)); style(ax, 13)
    ys, labels = [], []
    for k, s in enumerate(LOADS):
        for j, a in enumerate(ARMS):
            y = (1 - k) * 4 + (2 - j)
            conv = s / (v(e, a, s, "turns_per_min") / 12)
            wait = (v(e, a, s, "admit_wait_p50_s") or 0) / 60
            if a == "fp8kv-gateway":
                ax.barh(y, wait, color=MID, height=0.75, zorder=3)
                ax.barh(y, conv - wait, left=wait, color=ACOL[a], height=0.75, zorder=3)
                ax.text(conv + 0.5, y, f"{conv:.1f} ({wait:.1f} waiting)", va="center", fontsize=12, color=INK)
            else:
                ax.barh(y, conv, color=ACOL[a], height=0.75, zorder=3)
                ax.text(conv + 0.5, y, f"{conv:.1f}", va="center", fontsize=12, color=INK)
            ys.append(y); labels.append(f"{s} sessions, {ANAME[a].split(' on ')[0].lower()}")
    ax.set_yticks(ys, labels, fontsize=12)
    ax.set_xlim(0, 44); ax.grid(axis="y", visible=False)
    ax.set_title(NAME[e], fontsize=16, loc="left", pad=8, color=COL[e], weight="bold")
    if i == 1:
        ax.set_xlabel("minutes per conversation", fontsize=13)
h = [plt.Rectangle((0, 0), 1, 1, color=MID, label="gateway: median wait before the first turn")] + \
    [plt.Rectangle((0, 0), 1, 1, color=ACOL[a], label=ANAME[a].split(" on ")[0]) for a in ARMS]
fig.legend(handles=h, loc="center left", bbox_to_anchor=(0.07, 0.765), ncol=2, frameon=False, fontsize=13)
fig.text(0.07, 0.145, "Closed loop: minutes per conversation = sessions / (turns per minute / 12). At 32 sessions without the\n"
         "gateway, each turn waited a median of 1.5-2.3 minutes for its first token. With it, a conversation\n"
         "waited about 6-7 minutes to start, then got first tokens in a median of 1.5-2.1 s.",
         fontsize=14, color=INK2, va="center")
fig.savefig(OUT / "03_conversation.png", facecolor=SURFACE); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
