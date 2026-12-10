"""Ergo-1.0 on 8x H100: tables for results/ergo/README.md from the raw files (docs/ergo_h100_plan.md).

Writes results/ergo/summary.json and prints markdown tables.

Usage: python bench/ergo_analyze.py results/ergo
"""
import json, re, statistics as st, sys
from pathlib import Path

D = Path(sys.argv[1])
PRICE = {"on-demand": 55.04, "capacity block": 34.61, "spot (approx.)": 12.0}  # $/h, p5.48xlarge us-east-2
BEDROCK_OUT = 3.30
KV_BYTES_PER_GPU, KV_TOKENS, NGPU = 590558003, 139036, 8  # step 4g


def load(p):
    return [json.loads(l) for l in open(p)]


def cache_frac(prefix):
    def get(f):
        d = {}
        for l in open(f):
            m = re.match(r"vllm:prefix_cache_(queries|hits)_total\{.*\} ([0-9.e+]+)", l)
            if m:
                d[m.group(1)] = d.get(m.group(1), 0) + float(m.group(2))
        return d
    a, b = get(f"{prefix}.metrics_start.txt"), get(f"{prefix}.metrics_end.txt")
    return (b["hits"] - a["hits"]) / (b["queries"] - a["queries"])


out = {}

# Phase A: speed
A = []
for name in ["p1k_c1", "p1k_c8", "p1k_c32", "p32k_c1", "p32k_c2", "p32k_c4"]:
    j = json.load(open(D / "phaseA" / f"{name}.json"))
    c = j["config"]
    A.append({"cell": name, "prompt": c["prompt_len"], "streams": c["concurrency"], "ok": j["requests_ok"],
              "err": j["requests_err"], "total_tok_s": j["output_tok_per_s"],
              "per_stream_tok_s": 1000 / j["tpot_ms"]["50"], "ttft_p50_s": j["ttft_ms"]["50"] / 1000,
              "ttft_p90_s": j["ttft_ms"]["90"] / 1000})
for r in A:
    r["usd_per_m_out"] = {k: p / (r["total_tok_s"] * 3600 / 1e6) for k, p in PRICE.items()}
out["phaseA"] = A

# Phase C/D: answers
def summ(rows):
    return {"n": len(rows), "errors": sum(1 for r in rows if r.get("error")),
            "accuracy": sum(bool(r["correct"]) for r in rows) / len(rows),
            "completion_p50": st.median(r["completion_tokens"] for r in rows),
            "reasoning_p50": st.median((r.get("reasoning_tokens") or 0) for r in rows),
            "finish_length": sum(1 for r in rows if r.get("finish") == "length")}

gsm = load(D / "phaseC/gsm8k.jsonl")
he = load(D / "phaseC/humaneval.jsonl")
off = load(D / "phaseD/gsm8k_nothink.jsonl")
ids = {r["i"] for r in off}
out["gsm8k"] = summ(gsm)
out["humaneval"] = summ(he)
out["gsm8k_first200_thinking_on"] = summ([r for r in gsm if r["i"] in ids])
out["gsm8k_first200_thinking_off"] = summ(off)
out["gsm8k_reasoning_tokens"] = sorted((r.get("reasoning_tokens") or 0) for r in gsm)
out["needle"] = {L: summ(load(D / f"phaseD/needle_{L}.jsonl")) for L in (32000, 64000, 120000)}
for L, rows in [(L, load(D / f"phaseD/needle_{L}.jsonl")) for L in (32000, 64000, 120000)]:
    out["needle"][L]["latency_p50_s"] = st.median(r["latency"] for r in rows)
    out["needle"][L]["prompt_tokens_p50"] = st.median(r["prompt_tokens"] for r in rows)

# Phase F: agent sessions
F = []
for s in (4, 8, 16):
    j = json.load(open(D / f"phaseF/s{s}.json"))
    win = (j["config"]["duration"] - j["config"]["warmup"]) / 60
    F.append({"sessions": s, "turns_per_min": j["turns_per_min"],
              "turns_per_min_incl_reasoning_only": (j["turns_ok"] + j["turns_err"]) / win,
              "reasoning_only_turns": j["turns_err"], "turns_ok": j["turns_ok"],
              "ttft_p50_s": j["ttft_ms"]["50"] / 1000, "ttft_p90_s": j["ttft_ms"]["90"] / 1000,
              "cached_fraction": cache_frac(D / f"phaseF/s{s}"), "mean_prompt_tokens": j["mean_prompt_tokens"]})
out["phaseF"] = F

# KV per token (prediction 3 / 14)
b = KV_BYTES_PER_GPU * NGPU / KV_TOKENS
out["kv"] = {"bytes_per_token": b, "kib_per_token": b / 1024, "gib_per_1m_tokens": b * 1e6 / 2**30}

# Phase G: hard reasoning (amendment 3)
G = {}
STEM = {"math", "physics", "chemistry", "engineering"}
for name in ("aime_think", "aime_nothink", "mmlupro_think", "mmlupro_nothink", "gpqa_think"):
    f = D / f"phaseG/{name}.jsonl"
    if not f.exists():
        continue
    rows = load(f)
    g = summ(rows)
    g["no_answer"] = sum(1 for r in rows if r.get("pred") is None)
    done = [r for r in rows if r.get("finish") != "length"]
    g["accuracy_excl_cutoff"] = sum(bool(r["correct"]) for r in done) / len(done)
    g["wall_s_total"] = None
    g["latency_p50_s"] = st.median(r["latency"] for r in rows)
    g["completion_tokens_total"] = sum(r["completion_tokens"] for r in rows)
    if name.startswith(("aime", "gpqa")):
        byq = {}
        for r in rows:
            byq.setdefault(r["i"], []).append(bool(r["correct"]))
        g["problems"] = len(byq)
        g["all_samples_right"] = sum(all(v) for v in byq.values())
        g["pass_at_4"] = sum(any(v) for v in byq.values()) / len(byq)
        g["cutoff_problems"] = sorted({r["i"] for r in rows if r.get("finish") == "length"}, key=str)
    if name.startswith("mmlupro"):
        cats = {}
        for r in rows:
            cats.setdefault(r["category"], []).append(bool(r["correct"]))
        g["by_category"] = {c: {"n": len(v), "accuracy": sum(v) / len(v)} for c, v in sorted(cats.items())}
    G[name] = g
if "mmlupro_think" in G and "mmlupro_nothink" in G:
    on, offc = G["mmlupro_think"]["by_category"], G["mmlupro_nothink"]["by_category"]
    gain = {c: on[c]["accuracy"] - offc[c]["accuracy"] for c in on if c in offc}
    def pooled(sel, which):
        rows = load(D / f"phaseG/mmlupro_{which}.jsonl")
        rr = [bool(r["correct"]) for r in rows if (r["category"] in STEM) == sel]
        return sum(rr) / len(rr), len(rr)
    st_on, n_st = pooled(True, "think"); st_off, _ = pooled(True, "nothink")
    ot_on, n_ot = pooled(False, "think"); ot_off, _ = pooled(False, "nothink")
    G["mmlupro_gain"] = {"by_category": gain, "stem_gain": st_on - st_off, "other_gain": ot_on - ot_off,
                         "stem_n": n_st, "other_n": n_ot, "stem_on": st_on, "stem_off": st_off,
                         "other_on": ot_on, "other_off": ot_off}
for name in list(G):
    sf = D / f"phaseG/{name}.summary.json"
    if sf.exists():
        G[name]["wall_s_total"] = json.load(open(sf))["wall_s"]
out["phaseG"] = G

json.dump(out, open(D / "summary.json", "w"), indent=1)

# markdown
print("| Prompt | Streams | Requests ok | Total output tok/s | Per stream tok/s | First token p50 / p90 | $/M out on-demand | spot ~$12/h |")
print("|---|---|---|---|---|---|---|---|")
for r in A:
    u = r["usd_per_m_out"]
    print(f"| {r['prompt']//1000}k | {r['streams']} | {r['ok']}/{r['ok']+r['err']} | {r['total_tok_s']:.0f} | "
          f"{r['per_stream_tok_s']:.0f} | {r['ttft_p50_s']:.1f} / {r['ttft_p90_s']:.1f} s | "
          f"{u['on-demand']:.1f} | {u['spot (approx.)']:.1f} |")
print()
for k in ("gsm8k", "humaneval", "gsm8k_first200_thinking_on", "gsm8k_first200_thinking_off"):
    print(k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in out[k].items()})
for L, v in out["needle"].items():
    print("needle", L, v)
print()
print("| Sessions | Turns/min | incl. reasoning-only turns | First token p50 / p90 | Prompt tokens cached |")
print("|---|---|---|---|---|")
for r in F:
    print(f"| {r['sessions']} | {r['turns_per_min']:.1f} | {r['turns_per_min_incl_reasoning_only']:.1f} "
          f"({r['reasoning_only_turns']} turns) | {r['ttft_p50_s']:.2f} / {r['ttft_p90_s']:.2f} s | {r['cached_fraction']:.1%} |")
print()
print("KV", out["kv"])
print()
print("| Test | Thinking | n | Correct | Correct when not cut off | Median output tokens | Median reasoning | Cut off | No answer | Wall time |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, g in G.items():
    if name == "mmlupro_gain":
        continue
    t, mode = name.split("_")
    print(f"| {t} | {'on' if mode == 'think' else 'off'} | {g['n']} | {g['accuracy']:.1%} | {g['accuracy_excl_cutoff']:.1%} | "
          f"{g['completion_p50']:,.0f} | {g['reasoning_p50']:,.0f} | {g['finish_length']} | {g['no_answer']} | "
          f"{(g['wall_s_total'] or 0)/60:.0f} min |")
    if "pass_at_4" in g:
        print(f"  {name}: problems {g['problems']}, all 4 right {g['all_samples_right']}, pass@4 {g['pass_at_4']:.1%}, cut-off problems {g['cutoff_problems']}")
if "mmlupro_gain" in G:
    m = G["mmlupro_gain"]
    print()
    print("| Category | n | Thinking on | Thinking off | Gain (points) |")
    print("|---|---|---|---|---|")
    on, offc = G["mmlupro_think"]["by_category"], G["mmlupro_nothink"]["by_category"]
    for c in sorted(m["by_category"], key=lambda c: -m["by_category"][c]):
        print(f"| {c} | {on[c]['n']} | {on[c]['accuracy']:.1%} | {offc[c]['accuracy']:.1%} | {100*m['by_category'][c]:+.1f} |")
    print(f"STEM (math, physics, chemistry, engineering; n={m['stem_n']}): {m['stem_on']:.1%} vs {m['stem_off']:.1%}, gain {100*m['stem_gain']:+.1f}; "
          f"rest (n={m['other_n']}): {m['other_on']:.1%} vs {m['other_off']:.1%}, gain {100*m['other_gain']:+.1f}")
