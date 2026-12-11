"""Ergo-1.0 on 8x H100 charts from results/ergo/summary.json (bench/ergo_analyze.py), Step 4c's style.

Usage: python bench/charts_ergo.py results/ergo results/ergo/charts
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
S = json.load(open(D / "summary.json"))

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3de"
BLUE, ORANGE, TEAL, RUST, GREY, PURPLE = "#2a78d6", "#eb6834", "#0f766e", "#c2410c", "#b9b7af", "#7c3aed"
KICK = "Inference, Part 5: Amazon Ergo on 8x H100"
plt.rcParams.update({"font.family": "Helvetica Neue", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})


def figure(title, sub):
    fig = plt.figure(figsize=(12, 12), dpi=100, facecolor=SURFACE)
    fig.text(0.07, 0.92, KICK.upper(), fontsize=15, color=BLUE, weight="bold")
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
    ax.tick_params(labelsize=fs, length=0)


# 1. memory per GPU (step 4g, from server.log and nvidia-smi)
fig = figure("Fits, with 2 GiB to spare", "Memory on each of the 8 H100s, GiB, serving config (step 4g)")
ax = fig.add_axes([0.07, 0.2, 0.86, 0.5])
total = 79.65
parts = [("MXFP4 weights", 73.61, BLUE), ("Activations, NCCL,\nCUDA context", 3.33, GREY),
         ("KV cache\n(139k tokens, FP8)", 0.55, TEAL), ("CUDA graphs", 0.17, PURPLE), ("Free", total - 77.66, "#ecebe6")]
left = 0
for name, v, c in parts:
    ax.barh([0], [v], left=left, color=c, height=0.5, edgecolor=SURFACE, lw=2)
    left += v
ax.set_xlim(0, total); ax.set_ylim(-0.6, 1.2); ax.set_yticks([])
style(ax); ax.grid(False); ax.spines["left"].set_visible(False)
ax.text(73.61 / 2, 0, "MXFP4 weights\n73.6", ha="center", va="center", fontsize=20, color="white", weight="bold")
lbl = [("Activations, NCCL, CUDA context 3.3", 73.61 + 1.6, 0.62), ("KV cache 0.55 (139k tokens, FP8)", 77.2, 0.9),
       ("CUDA graphs 0.17 · free 2.0", 78.3, -0.5)]
for t, x, y in lbl:
    ax.annotate(t, (x, 0.25 if y > 0 else -0.25), (x, y), fontsize=15, ha="right", color=INK2,
                arrowprops=dict(arrowstyle="-", color=MUTED))
ax.set_xlabel("GiB per GPU (79.65 total)", fontsize=15)
fig.text(0.07, 0.12, "The 3.24B speculative-decoding draft model needs ~3 GiB more per GPU: three attempts ran out of memory.",
         fontsize=15, color=INK2)
fig.savefig(OUT / "01_memory.png", facecolor=SURFACE); plt.close(fig)

# 2. speed vs streams (1k prompts)
A = [r for r in S["phaseA"] if r["prompt"] == 1000]
fig = figure("More streams, more total, slower each", "1k-token prompts, 1,024 output tokens, tokens/s")
ax = fig.add_axes([0.1, 0.17, 0.82, 0.56])
x = range(len(A)); w = 0.38
b1 = ax.bar([i - w / 2 for i in x], [r["total_tok_s"] for r in A], w, color=BLUE, label="Total, all streams")
b2 = ax.bar([i + w / 2 for i in x], [r["per_stream_tok_s"] for r in A], w, color=ORANGE, label="Each stream")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 12, f"{b.get_height():.0f}", ha="center", fontsize=17)
ax.set_xticks(list(x)); ax.set_xticklabels([f"{r['streams']} stream{'s' if r['streams'] > 1 else ''}" for r in A])
style(ax, 17); ax.grid(axis="x", visible=False)
ax.legend(fontsize=16, frameon=False, loc="upper left")
fig.text(0.07, 0.11, "Amazon's model card: over 400 tokens/s per stream on Bedrock. One stream here: 76.", fontsize=15, color=INK2)
fig.savefig(OUT / "02_speed.png", facecolor=SURFACE); plt.close(fig)

# 3. cost per million output tokens
fig = figure("5x Bedrock's price, unless spot", "$ per million output tokens, 1k-token prompts, p5.48xlarge in Ohio")
ax = fig.add_axes([0.1, 0.17, 0.82, 0.56])
cols = {"on-demand": BLUE, "capacity block": TEAL, "spot (approx.)": ORANGE}
w = 0.26
for k, (name, c) in enumerate(cols.items()):
    vals = [r["usd_per_m_out"][name] for r in A]
    bs = ax.bar([i + (k - 1) * w for i in x], vals, w, color=c,
                label={"on-demand": "On demand $55.04/h", "capacity block": "Capacity Block $34.61/h",
                       "spot (approx.)": "Spot ~$12/h (varies)"}[name])
    for b in bs:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.08, f"{b.get_height():.0f}" if b.get_height() >= 10 else f"{b.get_height():.1f}",
                ha="center", fontsize=14)
ax.set_yscale("log"); ax.set_ylim(1, 500)
ax.axhline(3.30, color=RUST, ls="--", lw=1.5, label="Bedrock list price: $3.30")
ax.set_xticks(list(x)); ax.set_xticklabels([f"{r['streams']} stream{'s' if r['streams'] > 1 else ''}" for r in A])
style(ax, 17); ax.grid(axis="x", visible=False)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
ax.legend(fontsize=15, frameon=False, loc="upper right")
fig.savefig(OUT / "03_cost.png", facecolor=SURFACE); plt.close(fig)

# 4. agent sessions
F = S["phaseF"]
fig = figure("Past the cache, throughput drops 56%", "Agent sessions (12 turns, ~11k-token prompts), 15-min runs")
ax = fig.add_axes([0.1, 0.17, 0.36, 0.56]); ax2 = fig.add_axes([0.58, 0.17, 0.36, 0.56])
xs = [str(r["sessions"]) for r in F]
bs = ax.bar(xs, [r["turns_per_min"] for r in F], color=[BLUE, BLUE, RUST], width=0.6)
for b, r in zip(bs, F):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{r['turns_per_min']:.0f}", ha="center", fontsize=18)
ax.set_title("Turns per minute", fontsize=18, loc="left"); ax.set_xlabel("Sessions", fontsize=16)
style(ax, 16); ax.grid(axis="x", visible=False)
bs = ax2.bar(xs, [r["cached_fraction"] * 100 for r in F], color=[TEAL, TEAL, RUST], width=0.6)
for b, r in zip(bs, F):
    ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
             f"{r['cached_fraction']:.0%}\n{r['ttft_p50_s']:.1f} s", ha="center", fontsize=16)
ax2.set_ylim(0, 110)
ax2.set_title("Prompt tokens from cache\n(and median first token)", fontsize=18, loc="left"); ax2.set_xlabel("Sessions", fontsize=16)
style(ax2, 16); ax2.grid(axis="x", visible=False)
fig.text(0.07, 0.095, "16 sessions x ~11k tokens is more than the 139k-token KV cache.", fontsize=15, color=INK2)
fig.savefig(OUT / "04_agents.png", facecolor=SURFACE); plt.close(fig)
# 5. hard reasoning, thinking on vs off (phase G)
G = S.get("phaseG", {})
if "mmlupro_nothink" in G:
    fig = figure("Thinking doubles AIME, adds 7 on MMLU-Pro", "Share of answers correct, thinking on vs off (phase G)")
    ax = fig.add_axes([0.1, 0.2, 0.82, 0.53])
    tests = [("AIME 2025\n30 problems x 4", "aime"), ("MMLU-Pro\n1,000 questions", "mmlupro")]
    w = 0.36
    for k, (mode, c, lab) in enumerate([("think", BLUE, "Thinking on"), ("nothink", ORANGE, "Thinking off")]):
        vals = [G[f"{t}_{mode}"]["accuracy"] * 100 for _, t in tests]
        bs = ax.bar([i + (k - 0.5) * w for i in range(2)], vals, w, color=c, label=lab)
        for b in bs:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=18)
    ax.set_xticks(range(2)); ax.set_xticklabels([n for n, _ in tests]); ax.set_ylim(0, 105)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    style(ax, 17); ax.grid(axis="x", visible=False)
    ax.legend(fontsize=16, frameon=False, loc="upper right", bbox_to_anchor=(1, 1.08), ncol=2)
    a = G["aime_think"]
    fig.text(0.07, 0.12, f"AIME with thinking: every answer that finished was right; all {a['finish_length']} misses hit the 32k-token cap.",
             fontsize=15, color=INK2)
    fig.savefig(OUT / "05_reasoning.png", facecolor=SURFACE); plt.close(fig)
# 6. Terminal-Bench (phase H)
HP = D / "phaseH/summary.json"
if HP.exists():
    H = json.load(open(HP))
    fig = figure("Terminal-Bench: 10% here, 49% on Amazon's API", "Share of tasks passed, Ergo with mini-swe-agent")
    ax = fig.add_axes([0.3, 0.3, 0.62, 0.42])
    bars = [("Artificial Analysis\nTB 4.1, Amazon's API", 49.0, GREY), ("Amazon's model card\nTB 4.0", 46.2, GREY),
            ("Vals AI\nTB 4.0, Bedrock", 42.9, GREY),
            (f"This run, 8x H100\nTB 4.1, first {H['scored_trials']} tasks", H["pass_rate_scored"] * 100, RUST)]
    ys = list(range(len(bars)))[::-1]
    for y, (lab, v, c) in zip(ys, bars):
        ax.barh(y, v, color=c, height=0.6)
        ax.text(v + 1, y, f"{v:.1f}%", va="center", fontsize=18)
    ax.set_yticks(ys); ax.set_yticklabels([b[0] for b in bars]); ax.set_xlim(0, 60)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    style(ax, 16); ax.grid(axis="y", visible=False)
    n_ctx = H["outcomes"].get("context full (prompt over 131,072)", 0) + H["outcomes"].get("context nearly full (no room left to answer)", 0)
    fig.text(0.07, 0.2, f"{n_ctx} of the {H['trials_where_model_ran']} tasks the model worked on ended because the conversation filled", fontsize=15, color=INK2)
    fig.text(0.07, 0.17, "the 131k-token context this machine can hold. Amazon serves Ergo with 1M tokens.", fontsize=15, color=INK2)
    fig.text(0.07, 0.125, "Published scores are other people's runs, not measured here.", fontsize=13, color=MUTED)
    fig.savefig(OUT / "06_terminal_bench.png", facecolor=SURFACE); plt.close(fig)
print("ok")
