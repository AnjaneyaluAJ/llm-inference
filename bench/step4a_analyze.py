"""Step 4a analysis (docs/step4a_agent_1gpu_plan.md): agent traffic on one L40S, prefix cache and FP8 KV.

Reads results/step4a/rep*/<engine>/<config>/s<N>.json (+ .turns.jsonl), the sweep log for run start times,
gpu.csv for power, and check/<engine>/<argset>/quality.jsonl for GSM8K. Medians over the two repeats.

Usage: python bench/step4a_analyze.py [--root results/step4a]
Writes <root>/summary.csv and prints the tables used in the README.
"""
import argparse, csv, json, math, re, statistics as st
from datetime import datetime, timedelta
from pathlib import Path

ENGINES = ["vllm", "sglang"]
CONFIGS = ["nocache", "cache", "cache-fp8kv"]
LOADS = [4, 8, 16, 32]


def mcnemar_p(b, c):
    """Exact two-sided McNemar test on the discordant pairs."""
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def run_starts(log):
    """(rep, engine, config, load) -> UTC start datetime, from lines like '[rep1] vllm:cache s=8 (16:07:08): ...'.
    The sweep ran 2026-12-03 15:50 to 2026-12-04 01:06 UTC; times before 15:00 are on 12-04."""
    out = {}
    for m in re.finditer(r"\[rep(\d)\] (\w+):([\w-]+) s=(\d+) \((\d\d:\d\d:\d\d)\)", log):
        rep, eng, conf, s, hms = m.groups()
        day = "2026-12-03" if int(hms[:2]) >= 15 else "2026-12-04"
        out[(int(rep), eng, conf, int(s))] = datetime.fromisoformat(f"{day}T{hms}")
    return out


def load_power(path):
    pts = []
    with open(path) as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("timestamp"):
                continue
            try:
                pts.append((datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f"), float(row[4].split()[0])))
            except (ValueError, IndexError):
                continue
    return pts


def energy_j(power, t0, t1):
    return sum(w for t, w in power if t0 <= t < t1)  # 1 s samples -> joules


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/step4a")
    a = ap.parse_args()
    root = Path(a.root)
    starts = run_starts((root / "sweep4a.log").read_text())
    power = load_power(root / "gpu.csv")

    rows = []
    for f in sorted(root.glob("rep*/*/*/s*.json")):
        rep, eng, conf = int(f.parts[-4][3:]), f.parts[-3], f.parts[-2]
        s = int(f.stem[1:])
        d = json.loads(f.read_text())
        W, D = d["config"]["warmup"], d["config"]["duration"]
        t0 = starts[(rep, eng, conf, s)]
        e = energy_j(power, t0 + timedelta(seconds=W), t0 + timedelta(seconds=D))
        out_tok = d["output_tok_per_s"] * (D - W)
        rows.append({
            "rep": rep, "engine": eng, "config": conf, "sessions": s,
            "turns_per_min": d["turns_per_min"], "goodput_per_min": d["goodput_turns_per_min_ttft_2s"],
            "ttft_p50_s": d["ttft_ms"]["50"] / 1000, "ttft_p90_s": d["ttft_ms"]["90"] / 1000,
            "ttft_p99_s": d["ttft_ms"]["99"] / 1000,
            "turn_p50_s": d["turn_ms"]["50"] / 1000, "output_tok_s": d["output_tok_per_s"],
            "mean_prompt_tokens": d["mean_prompt_tokens"], "cached_fraction": d["client_cached_fraction"],
            "turns_ok": d["turns_ok"], "turns_err": d["turns_err"], "censored": d["censored_at_end"],
            "echoed": d.get("echoed_prompt_turns", 0),
            "j_per_out_token": e / out_tok if out_tok else None,
        })
    with open(root / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    def med(eng, conf, s, k):
        v = [r[k] for r in rows if (r["engine"], r["config"], r["sessions"]) == (eng, conf, s) and r[k] is not None]
        return st.median(v) if v else None

    def spread(eng, conf, s, k):
        v = [r[k] for r in rows if (r["engine"], r["config"], r["sessions"]) == (eng, conf, s)]
        return (max(v) - min(v)) / st.mean(v) if len(v) == 2 and st.mean(v) else None

    for k, label, fmt in [("turns_per_min", "Turns per minute", "{:.1f}"), ("ttft_p50_s", "Median time to first token (s)", "{:.2f}"),
                          ("ttft_p90_s", "p90 time to first token (s)", "{:.1f}"),
                          ("goodput_per_min", "Goodput: turns/min with first token <= 2 s", "{:.1f}"),
                          ("cached_fraction", "Fraction of prompt tokens served from cache", "{:.2f}"),
                          ("mean_prompt_tokens", "Mean prompt tokens of measured turns", "{:,.0f}"),
                          ("j_per_out_token", "GPU joules per output token", "{:.2f}")]:
        print(f"\n### {label} (median of 2 repeats)\n")
        print("| Engine | Config | " + " | ".join(f"{s} sessions" for s in LOADS) + " |")
        print("|---|---|" + "---|" * len(LOADS))
        for eng in ENGINES:
            for conf in CONFIGS:
                cells = [med(eng, conf, s, k) for s in LOADS]
                print(f"| {eng} | {conf} | " + " | ".join("-" if c is None else fmt.format(c) for c in cells) + " |")

    sp = [spread(e, c, s, "turns_per_min") for e in ENGINES for c in CONFIGS for s in LOADS]
    sp = [x for x in sp if x is not None]
    print(f"\nRepeat spread of turns/min (|r1-r2|/mean): median {st.median(sp):.1%}, max {max(sp):.1%}")
    print(f"Turns: ok {sum(r['turns_ok'] for r in rows)}, failed {sum(r['turns_err'] for r in rows)}, "
          f"censored {sum(r['censored'] for r in rows)}, vLLM prompt echoes stripped {sum(r['echoed'] for r in rows)}")

    print("\n### KV capacity at start-up (tokens)\n")
    kv = {}
    for eng in ENGINES:
        for argset in ["gpu", "fp8kv"]:
            t = (root / "check" / eng / argset / "server.log").read_text(errors="replace")
            m = re.findall(r"GPU KV cache size: ([\d,]+) tokens", t) or re.findall(r"max_total_num_tokens=(\d+)", t)
            kv[(eng, argset)] = int(m[0].replace(",", ""))
        print(f"| {eng} | BF16 {kv[(eng, 'gpu')]:,} | FP8 {kv[(eng, 'fp8kv')]:,} | {kv[(eng, 'fp8kv')] / kv[(eng, 'gpu')]:.2f}x |")

    print("\n### GSM8K, 1,319 questions\n")
    q = {}
    for eng in ENGINES:
        for argset in ["gpu", "fp8kv"]:
            q[(eng, argset)] = {json.loads(l)["i"]: json.loads(l)["correct"] for l in open(root / "check" / eng / argset / "quality.jsonl")}
        b16, f8 = q[(eng, "gpu")], q[(eng, "fp8kv")]
        fixed = sum(1 for i in b16 if f8[i] and not b16[i]); broke = sum(1 for i in b16 if b16[i] and not f8[i])
        acc16, acc8 = sum(b16.values()) / len(b16), sum(f8.values()) / len(f8)
        print(f"| {eng} | BF16 KV {acc16:.2%} | FP8 KV {acc8:.2%} | {100 * (acc8 - acc16):+.2f} pts | fixed/broke {fixed}/{broke} | "
              f"McNemar p {mcnemar_p(fixed, broke):.2f} |")

    print("\n### Predictions\n")
    r = lambda x, y: x / y if x and y else float("nan")  # noqa: E731
    for eng in ENGINES:
        print(f"P1 {eng}: TTFT p50 nocache/cache at 4 = {r(med(eng, 'nocache', 4, 'ttft_p50_s'), med(eng, 'cache', 4, 'ttft_p50_s')):.1f}x (>= 3x)")
    for eng in ENGINES:
        for s in (16, 32):
            print(f"P2 {eng} s={s}: turns/min cache/nocache = {r(med(eng, 'cache', s, 'turns_per_min'), med(eng, 'nocache', s, 'turns_per_min')):.2f}x (<= 1.5x)")
    for eng in ENGINES:
        print(f"P3 {eng}: TTFT p50 cache/fp8kv at 8 = {r(med(eng, 'cache', 8, 'ttft_p50_s'), med(eng, 'cache-fp8kv', 8, 'ttft_p50_s')):.2f}x (>= 1.5x)")
    for eng in ENGINES:
        print(f"P4 {eng} at 4: fp8kv/cache TTFT p50 {r(med(eng, 'cache-fp8kv', 4, 'ttft_p50_s'), med(eng, 'cache', 4, 'ttft_p50_s')):.2f}, "
              f"turns/min {r(med(eng, 'cache-fp8kv', 4, 'turns_per_min'), med(eng, 'cache', 4, 'turns_per_min')):.2f} (both within 0.85-1.15)")
    for s in LOADS:
        best = {e: max(med(e, c, s, "turns_per_min") for c in CONFIGS) for e in ENGINES}
        print(f"P7 s={s}: best turns/min vLLM {best['vllm']:.1f}, SGLang {best['sglang']:.1f}, ratio {max(best.values()) / min(best.values()):.2f} (<= 1.25)")


if __name__ == "__main__":
    main()
