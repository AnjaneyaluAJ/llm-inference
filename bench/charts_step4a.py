"""Step 4a charts from results/step4a (same style as bench/charts_step3.py).

Reads summary.csv (written by bench/step4a_analyze.py), the turn logs of the two 30-minute extra runs
(extra/rep3|rep4/vllm/cache-fp8kv/s16.*) and the GSM8K answers in check/<engine>/<gpu|fp8kv>/quality.jsonl.

Usage: python bench/charts_step4a.py results/step4a results/step4a/charts
"""
import csv, json, math, statistics as st, sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
ROWS = list(csv.DictReader(open(D / "summary.csv")))

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3de"
ENGINES = ["vllm", "sglang"]
NAME = {"vllm": "vLLM", "sglang": "SGLang"}
COL = {"vllm": "#2a78d6", "sglang": "#eb6834"}
CONFIGS = ["nocache", "cache", "cache-fp8kv"]
CNAME = {"nocache": "No prefix cache", "cache": "Prefix cache, BF16 KV", "cache-fp8kv": "Prefix cache, FP8 KV"}
CCOL = {"nocache": "#8a8984", "cache": "#0f766e", "cache-fp8kv": "#7b5cd6"}
CMARK = {"nocache": "o", "cache": "s", "cache-fp8kv": "D"}
LOADS = [4, 8, 16, 32]
GOOD, BAD, MID = "#0f766e", "#c2410c", "#b9b7af"
KICK = "Inference, Part 4: agent traffic"
plt.rcParams.update({"font.family": "Helvetica Neue", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})


def reps(e, c, s, k):
    return [float(r[k]) for r in ROWS if (r["engine"], r["config"], int(r["sessions"])) == (e, c, s)]


def med(e, c, s, k):
    return st.median(reps(e, c, s, k))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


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


def engine_legend(fig, y):
    h = [plt.Rectangle((0, 0), 1, 1, color=COL[e], label=NAME[e]) for e in ENGINES]
    fig.legend(handles=h, loc="center left", bbox_to_anchor=(0.07, y), ncol=2, frameon=False, fontsize=15)


# 1. Turns per minute vs sessions -------------------------------------------------------------------
fig = figure("The cache gives 3x the turns, until it runs out", "Agent turns completed per minute, one L40S, Qwen3-32B 4-bit")
for i, e in enumerate(ENGINES):
    ax = fig.add_axes((0.09 + i * 0.45, 0.25, 0.39, 0.46)); style(ax, 13)
    for c in CONFIGS:
        ys = [med(e, c, s, "turns_per_min") for s in LOADS]
        if e == "vllm" and c == "cache-fp8kv":  # the repeats at 16 differ 2.8x: no median point there
            ax.plot([1, 2, 3], ys[1:], color=CCOL[c], lw=1.5, ls=(0, (2, 2)), zorder=2)
            ax.plot([0, 1], ys[:2], color=CCOL[c], lw=2.5, marker=CMARK[c], ms=9, mec=SURFACE, mew=2, zorder=3)
            ax.plot([3], ys[3:], color=CCOL[c], lw=2.5, marker=CMARK[c], ms=9, mec=SURFACE, mew=2, zorder=3)
        else:
            ax.plot(range(4), ys, color=CCOL[c], lw=2.5, marker=CMARK[c], ms=9, mec=SURFACE, mew=2, zorder=3)
    if e == "vllm":  # the cell whose two repeats differ 2.8x, plus the two 30-minute runs
        r = reps(e, "cache-fp8kv", 16, "turns_per_min")
        ax.plot([2] * 2, r, "D", color=SURFACE, mec=CCOL["cache-fp8kv"], mew=2, ms=9, zorder=4)
        ax.text(2, max(r) + 1.6, f"10-min repeats:\n{max(r):.1f} and {min(r):.1f}", ha="center", va="bottom", fontsize=11.5,
                color=INK2)
        ex = [json.loads((D / "extra" / f"rep{k}" / "vllm" / "cache-fp8kv" / "s16.json").read_text())["turns_per_min"]
              for k in (3, 4)]
        ax.plot([2.0] * 2, ex, "*", color=CCOL["cache-fp8kv"], ms=15, mec=SURFACE, mew=1, zorder=4)
        ax.text(2.12, st.mean(ex), f"30-min runs:\n{min(ex):.1f}, {max(ex):.1f}", ha="left", va="center", fontsize=11.5,
                color=INK2)
    for c in CONFIGS:  # label the 8-session point
        v = med(e, c, 8, "turns_per_min")
        ax.text(1, v + 1.6, f"{v:.1f}", ha="center", va="bottom", fontsize=12, color=CCOL[c], weight="bold")
    ax.set_xticks(range(4), [str(s) for s in LOADS], fontsize=13)
    ax.set_xlabel("concurrent agent sessions", fontsize=13)
    ax.set_ylim(0, 42)
    ax.set_title(NAME[e], fontsize=17, loc="left", pad=10, color=COL[e], weight="bold")
    if i == 0:
        ax.set_ylabel("turns per minute", fontsize=13)
h = [plt.Line2D([], [], color=CCOL[c], marker=CMARK[c], lw=2.5, ms=9, mec=SURFACE, mew=2, label=CNAME[c]) for c in CONFIGS]
fig.legend(handles=h, loc="center left", bbox_to_anchor=(0.07, 0.765), ncol=3, frameon=False, fontsize=14)
fig.text(0.07, 0.145, "Each turn resends the session's history: about 13k tokens on average, up to about 23k. KV room: 89,600\n"
         "tokens (vLLM) and 76,875 (SGLang) in BF16, about twice that in FP8. Median of 2 ten-minute runs. vLLM FP8\n"
         "at 16 sessions: hollow diamonds are the two repeats, stars two later 30-minute runs of that cell.",
         fontsize=14, color=INK2, va="center")
fig.savefig(OUT / "01_turns.png", facecolor=SURFACE); plt.close(fig)

# 2. Median time to first token at 4 and 8 sessions ----------------------------------------------
fig = figure("4 sessions: from 12-14 s to under 1 s", "Median time to first token per agent turn, without and with the prefix cache")
for i, s in enumerate((4, 8)):
    ax = fig.add_axes((0.27 + i * 0.36, 0.25, 0.29, 0.46)); style(ax, 13)
    bh = 0.36
    for k, c in enumerate(CONFIGS):
        y0 = 2 - k
        for j, e in enumerate(ENGINES):
            y = y0 + (0.5 - j) * bh
            v = med(e, c, s, "ttft_p50_s")
            ax.barh(y, v, height=bh - 0.04, color=COL[e], zorder=3)
            ax.text(v + 0.6, y, f"{v:.2f}" if v < 10 else f"{v:.1f}", va="center", fontsize=12, color=INK)
    ax.set_yticks([2, 1, 0], [CNAME[c].replace(", ", ",\n") for c in CONFIGS] if i == 0 else [""] * 3, fontsize=13)
    ax.set_xlim(0, 44); ax.set_ylim(-0.55, 2.55)
    ax.set_xlabel("seconds", fontsize=13)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{s} sessions", fontsize=16, loc="left", pad=10, color=INK)
engine_legend(fig, 0.765)
fig.text(0.07, 0.145, "At 4 sessions the cache cuts the median wait 12.5x (vLLM) and 14.9x (SGLang). At 8, the histories\n"
         "(about 104k tokens) exceed the BF16 KV room and FP8 doubles it. vLLM gains less: it still served 78%\n"
         "of prompt tokens from its BF16 cache, against SGLang's 67%. Median of 2 ten-minute runs.",
         fontsize=14, color=INK2, va="center")
fig.savefig(OUT / "02_first_token.png", facecolor=SURFACE); plt.close(fig)

# 3. Minute by minute, the two 30-minute runs ------------------------------------------------------
fig = figure("At the limit: hit, thrash, repeat", "vLLM, FP8 KV, 16 sessions: turns started in each minute of two 30-minute runs")
for i, k in enumerate((3, 4)):
    turns = [json.loads(l) for l in open(D / "extra" / f"rep{k}" / "vllm" / "cache-fp8kv" / "s16.turns.jsonl")]
    turns = [t for t in turns if t["error"] is None]  # as in the README's minute table
    n, cached, prompt = Counter(), Counter(), Counter()
    for t in turns:
        m = int(t["start"] // 60) + 1
        n[m] += 1; cached[m] += t["cached_tokens"]; prompt[m] += t["prompt_tokens"]
    mins = sorted(n)
    frac = {m: cached[m] / prompt[m] for m in mins}
    ax = fig.add_axes((0.09, 0.49 - i * 0.255, 0.84, 0.2)); style(ax, 12)
    ax.axvspan(0.5, 3.5, color=GRID, alpha=0.6, zorder=1)
    ax.text(2, 55, "warm-up", ha="center", va="center", fontsize=11, color=INK2)
    cols = [GOOD if frac[m] >= 0.6 else BAD if frac[m] <= 0.35 else MID for m in mins]
    ax.bar(mins, [n[m] for m in mins], width=0.8, color=cols, zorder=3)
    for m in mins:
        f = frac[m]  # 3 decimals where 2 would hide which side of a threshold the minute is on
        lab = f"{f:.3f}"[1:] if (round(f, 2) >= 0.6 > f) or (round(f, 2) <= 0.35 < f) else f"{f:.2f}"[1:]
        ax.text(m, n[m] + 1, lab, ha="center", va="bottom", fontsize=9, color=INK2)
    meas = [m for m in mins if m >= 4]
    good = sum(frac[m] >= 0.6 for m in meas); bad = sum(frac[m] <= 0.35 for m in meas)
    tpm = json.loads((D / "extra" / f"rep{k}" / "vllm" / "cache-fp8kv" / "s16.json").read_text())["turns_per_min"]
    ax.set_title(f"Run {i + 1}: {tpm:.1f} turns/min over minutes 4-30; {good} minutes hitting, {bad} thrashing",
                 fontsize=14, loc="left", pad=8, color=INK)
    ax.set_xlim(0.4, 30.6); ax.set_ylim(0, 60)
    ax.set_xticks(range(1, 31, 1), [str(m) if m % 5 == 0 or m == 1 else "" for m in range(1, 31)], fontsize=12)
    ax.set_yticks([0, 20, 40, 60])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("turns started", fontsize=12)
    if i == 1:
        ax.set_xlabel("minute of the run", fontsize=13)
h = [plt.Rectangle((0, 0), 1, 1, color=GOOD, label="cache hitting (≥ 0.60 of prompt tokens cached)"),
     plt.Rectangle((0, 0), 1, 1, color=BAD, label="thrashing (≤ 0.35)"),
     plt.Rectangle((0, 0), 1, 1, color=MID, label="in between")]
fig.legend(handles=h, loc="center left", bbox_to_anchor=(0.07, 0.765), ncol=3, frameon=False, fontsize=13)
fig.text(0.07, 0.145, "Number above each bar: fraction of that minute's prompt tokens served from the cache. The sessions\n"
         "need about 210k tokens of KV room; vLLM has 173,056 in FP8. Failed turns (11 in all) are left out.\n"
         "The two planned 10-minute repeats of this cell gave 27.0 and 9.7 turns/min: different phases of this cycle.",
         fontsize=14, color=INK2, va="center")
fig.savefig(OUT / "03_cycle.png", facecolor=SURFACE); plt.close(fig)

# 4. GSM8K, BF16 vs FP8 KV ----------------------------------------------------------------------------
fig = figure("FP8 KV: no measurable cost on GSM8K", "All 1,319 questions, greedy, accuracy with 95% interval")
ax = fig.add_axes((0.24, 0.25, 0.68, 0.46)); style(ax)
labels = []
for i, e in enumerate(ENGINES):
    q = {a: {json.loads(l)["i"]: json.loads(l)["correct"] for l in open(D / "check" / e / a / "quality.jsonl")}
         for a in ("gpu", "fp8kv")}
    for j, (a, lab) in enumerate((("gpu", "BF16 KV"), ("fp8kv", "FP8 KV"))):
        y = 3 - (2 * i + j)
        k, nq = sum(q[a].values()), len(q[a])
        lo, hi = wilson(k, nq)
        acc = 100 * k / nq
        ax.plot([lo, hi], [y, y], color=COL[e], lw=2.5, zorder=3)
        ax.plot(acc, y, "o" if a == "gpu" else "D", color=COL[e] if a == "gpu" else SURFACE, mec=COL[e], mew=2.5, ms=11,
                zorder=4)
        ax.text(hi + 0.12, y, f"{acc:.2f}%", va="center", fontsize=13, color=INK2)
        labels.append(f"{NAME[e]}\n{lab}")
    fixed = sum(1 for x in q["gpu"] if q["fp8kv"][x] and not q["gpu"][x])
    broke = sum(1 for x in q["gpu"] if q["gpu"][x] and not q["fp8kv"][x])
    ax.text(94.6, 2.5 - 2 * i, f"FP8 fixed {fixed},\nbroke {broke}", va="center", fontsize=12.5, color=INK2)
ax.set_yticks([3, 2, 1, 0], labels, fontsize=14)
ax.set_xlim(88.5, 96.2); ax.set_ylim(-0.6, 3.6)
ax.set_xticks([89, 90, 91, 92, 93, 94])
ax.set_xlabel("GSM8K accuracy, %", fontsize=15, labelpad=10)
ax.grid(axis="y", visible=False)
engine_legend(fig, 0.765)
fig.text(0.07, 0.145, "FP8 KV: -0.30 points on vLLM (paired McNemar p = 0.72) and -0.61 on SGLang (p = 0.40), not\n"
         "distinguishable from noise. FP8 scales left at the default 1.0. GSM8K prompts are short (about 1k\n"
         "tokens), so this does not test FP8 KV over the 20k-token histories of the agent runs.",
         fontsize=14, color=INK2, va="center")
fig.savefig(OUT / "04_quality.png", facecolor=SURFACE); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
