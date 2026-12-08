"""Step 4c charts from results/step4c (same style as bench/charts_step4b.py).

Reads summary.csv and minutes.csv (written by bench/step4c_analyze.py).

Usage: python bench/charts_step4c.py results/step4c results/step4c/charts
"""
import csv, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
ALL = list(csv.DictReader(open(D / "summary.csv")))
ROWS = {(r["engine"], r["arm"], int(r["sessions"])): r for r in ALL if "partial" not in r["source"]}
PART = [r for r in ALL if "partial" in r["source"]]
MINS = list(csv.DictReader(open(D / "minutes.csv")))

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3de"
ENGINES = ["vllm", "sglang"]
NAME = {"vllm": "vLLM", "sglang": "SGLang"}
COL = {"vllm": "#2a78d6", "sglang": "#eb6834"}
ARMS = ["fp8kv", "fp8kv-cpu", "fp8kv-gateway"]
ANAME = {"fp8kv": "No limit", "fp8kv-cpu": "CPU KV offload", "fp8kv-gateway": "Gateway (Part 4b)"}
ACOL = {"fp8kv": "#8a8984", "fp8kv-cpu": "#7c3aed", "fp8kv-gateway": "#0f766e"}
LOADS = [16, 32]
GOOD, BAD, MID = "#0f766e", "#c2410c", "#b9b7af"
KICK = "Inference, Part 4c: CPU offload"
plt.rcParams.update({"font.family": "Helvetica Neue", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})


def v(e, a, s, k):
    r = ROWS.get((e, a, s))
    return float(r[k]) if r and r[k] not in ("", None) else None


def partial_tpm():
    return sum(float(r["turns_per_min"]) for r in PART) / len(PART)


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


def arm_legend(fig, y, extra=()):
    h = [plt.Rectangle((0, 0), 1, 1, color=ACOL[a], label=ANAME[a]) for a in ARMS] + list(extra)
    fig.legend(handles=h, loc="center left", bbox_to_anchor=(0.07, y), ncol=len(h), frameon=False, fontsize=13)


# 1. Turns per minute by arm ----------------------------------------------------------------------
fig = figure("Offload keeps the cache hitting", "Agent turns completed per minute, one L40S, Qwen3-32B 4-bit, FP8 KV cache")
for i, e in enumerate(ENGINES):
    ax = fig.add_axes((0.09 + i * 0.45, 0.25, 0.39, 0.46)); style(ax, 13)
    bw = 0.26
    for j, a in enumerate(ARMS):
        for k, s in enumerate(LOADS):
            x = k + (j - 1) * bw
            y = v(e, a, s, "turns_per_min")
            if y is None:  # vLLM offload at 32: failed twice, partial rate before failing
                y = partial_tpm()
                ax.bar(x, y, width=bw - 0.03, color="none", edgecolor=ACOL[a], hatch="//", lw=1.5, zorder=3)
                ax.text(x, y + 0.8, f"{y:.0f}*", ha="center", va="bottom", fontsize=12, color=BAD, weight="bold")
                continue
            ax.bar(x, y, width=bw - 0.03, color=ACOL[a], zorder=3)
            ax.text(x, y + 0.8, f"{y:.1f}", ha="center", va="bottom", fontsize=12, color=INK)
    ax.set_xticks([0, 1], [f"{s} sessions" for s in LOADS], fontsize=13)
    ax.set_ylim(0, 50); ax.set_xlim(-0.55, 1.55)
    ax.grid(axis="x", visible=False)
    ax.set_title(NAME[e], fontsize=17, loc="left", pad=10, color=COL[e], weight="bold")
    if i == 0:
        ax.set_ylabel("turns per minute", fontsize=13)
arm_legend(fig, 0.765)
fig.text(0.07, 0.145, "CPU offload: 100 GiB of host memory for the KV cache (vLLM OffloadingConnector, SGLang HiCache), no limit.\n"
         "Offload served 2-4x no limit and 1.1-1.2x the gateway. *vLLM with offload at 32 sessions hung once and\n"
         "crashed once, after 11-16 minutes; the hatched bar is its rate before failing. One 30-minute run per bar.",
         fontsize=14, color=INK2, va="center")
fig.savefig(OUT / "01_turns.png", facecolor=SURFACE); plt.close(fig)

# 2. Where the wait goes ----------------------------------------------------------------------------
fig = figure("Same speed, the wait moves", "32 sessions: minutes per conversation, and the median wait for each turn's first token")
for i, e in enumerate(ENGINES):
    ax = fig.add_axes((0.30, 0.53 - i * 0.26, 0.62, 0.17)); style(ax, 13)
    ys, labels = [], []
    for j, a in enumerate(ARMS):
        y = 2 - j
        tpm = v(e, a, 32, "turns_per_min")
        ttft = v(e, a, 32, "ttft_p50_s")
        hatch = None
        if tpm is None:
            pr = PART
            tpm = partial_tpm(); ttft = sum(float(r["ttft_p50_s"]) for r in pr) / len(pr); hatch = "//"
        conv = 32 / (tpm / 12)
        wait = (v(e, a, 32, "admit_wait_p50_s") or 0) / 60
        tt = f"{ttft / 60:.1f} min" if ttft >= 60 else f"{ttft:.0f} s"
        if a == "fp8kv-gateway":
            ax.barh(y, wait, color=MID, height=0.7, zorder=3)
            ax.barh(y, conv - wait, left=wait, color=ACOL[a], height=0.7, zorder=3)
            note = f"{conv:.1f} min: {wait:.1f} waiting to start, then turns with a {tt} first token"
        elif hatch:
            ax.barh(y, conv, color="none", edgecolor=ACOL[a], hatch=hatch, lw=1.5, height=0.7, zorder=3)
            note = f"{conv:.1f} min while it ran*; each turn waits {tt}"
        else:
            ax.barh(y, conv, color=ACOL[a], height=0.7, zorder=3)
            note = f"{conv:.1f} min; each turn waits {tt}"
        if conv > 25:  # long bar: label inside it
            ax.text(conv - 0.5, y, note, va="center", ha="right", fontsize=12, color="white")
        else:
            ax.text(conv + 0.5, y, note, va="center", fontsize=12, color=INK)
        ys.append(y); labels.append(ANAME[a].split(" (")[0])
    ax.set_yticks(ys, labels, fontsize=12)
    ax.set_xlim(0, 40); ax.grid(axis="y", visible=False)
    ax.set_title(NAME[e], fontsize=16, loc="left", pad=8, color=COL[e], weight="bold")
    if i == 1:
        ax.set_xlabel("minutes per conversation (12 turns)", fontsize=13)
h = [plt.Rectangle((0, 0), 1, 1, color=MID, label="gateway: median wait before the first turn")]
arm_legend(fig, 0.765, h)
fig.text(0.07, 0.145, "Closed loop: minutes per conversation = sessions / (turns per minute / 12). Offload and the gateway finish\n"
         "conversations in about the same time. The gateway makes a conversation wait once, then answers each turn\n"
         "in about 2 s; offload starts it at once, and every turn waits in the engine's queue. *vLLM failed twice.",
         fontsize=14, color=INK2, va="center")
fig.savefig(OUT / "02_wait.png", facecolor=SURFACE); plt.close(fig)

# 3. Minute by minute, 32 sessions with offload ---------------------------------------------------------
fig = figure("Fast until it failed", "32 sessions with CPU offload: turns started in each measured minute")
panels = [("sglang", "", "SGLang"), ("vllm", "partial, sweep (hung)", "vLLM, first try: hung after 16 minutes"),
          ("vllm", "partial, rerun (crashed)", "vLLM, second try: crashed after 11 minutes")]
for i, (e, src, title) in enumerate(panels):
    pts = [(int(m["minute"]), int(m["turns_started"]), float(m["cached_fraction"]) if m["cached_fraction"] else None)
           for m in MINS if (m["engine"], m["arm"], int(m["sessions"]), m["source"]) == (e, "fp8kv-cpu", 32, src)]
    ax = fig.add_axes((0.09, 0.58 - i * 0.16, 0.84, 0.11)); style(ax, 11)
    cols = [MID if f is None else GOOD if f >= 0.6 else BAD if f < 0.5 else MID for _, _, f in pts]
    ax.bar([p[0] for p in pts], [p[1] for p in pts], width=0.8, color=cols, zorder=3)
    last = max(p[0] for p in pts)
    if last < 30:
        ax.axvspan(last + 0.5, 30.6, color="#f3e4dc", zorder=1)
        ax.text((last + 31) / 2, 30, "no answers", ha="center", va="center", fontsize=13, color=BAD, weight="bold")
    ax.set_title(f"{title}", fontsize=13, loc="left", pad=5, color=COL[e], weight="bold")
    ax.set_xlim(3.4, 30.6); ax.set_ylim(0, 60); ax.set_yticks([0, 30, 60])
    ax.set_xticks(range(4, 31), [str(m) if m % 5 == 0 and i == 2 else "" for m in range(4, 31)], fontsize=11)
    ax.grid(axis="x", visible=False)
    if i == 2:
        ax.set_xlabel("minute of the run", fontsize=13)
h = [plt.Rectangle((0, 0), 1, 1, color=GOOD, label="cache hitting (≥ 0.60 of prompt tokens cached)")]
fig.legend(handles=h, loc="center left", bbox_to_anchor=(0.07, 0.765), ncol=1, frameon=False, fontsize=13)
fig.text(0.07, 0.145, "Every minute with offload was a hitting minute (0.86-0.90 cached), on both engines. SGLang ran all 30\n"
         "minutes. vLLM v0.34 hung once (a copy from CPU memory that never started) and crashed once (CUDA\n"
         "illegal memory access), each time with 23-30 requests queued and copies from the CPU tier in flight.",
         fontsize=14, color=INK2, va="center")
fig.savefig(OUT / "03_minutes.png", facecolor=SURFACE); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
