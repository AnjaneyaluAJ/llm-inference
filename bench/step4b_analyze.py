"""Step 4b analysis (docs/step4b_cliff_plan.md): past the KV cache limit on one L40S, engine cap vs gateway.

Reads results/step4b/rep1/<engine>/<arm>/s<N>.json (+ .turns.jsonl, .metrics_start/_end.txt, server.log),
sweep4b.log for run start times and gpu.csv for power. One run per cell.

Usage: python bench/step4b_analyze.py [--root results/step4b]
Step 4c (docs/step4c_offload_1gpu_plan.md): python bench/step4b_analyze.py --root results/step4c
  --arms fp8kv,fp8kv-cpu,fp8kv-gateway --rep 2 --log sweep4c.log --date 2026-12-06
Writes <root>/summary.csv and <root>/minutes.csv, and prints the tables used in the README.
"""
import argparse, csv, json, re
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

ENGINES = ["vllm", "sglang"]
ARMS = ["fp8kv", "fp8kv-cap", "fp8kv-gateway"]
LOADS = [16, 32]
THRASH = 0.5  # plan: a minute whose started turns had a cached fraction below 0.5


def run_starts(log, rep, date):
    """(engine, arm, load) -> UTC start, from '[rep1] vllm:fp8kv s=16 (22:42:57): ...'. A time earlier than the
    first run's is taken to be on the next day."""
    out, first = {}, None
    for e, a, s, hms in re.findall(rf"\[rep{rep}\] (\w+):([\w-]+) s=(\d+) \((\d\d:\d\d:\d\d)\)", log):
        t = datetime.fromisoformat(f"{date}T{hms}")
        first = first or t
        out[(e, a, int(s))] = t if t >= first else t + timedelta(days=1)
    return out


def load_power(path):
    pts = []
    for row in csv.reader(open(path)):
        try:
            pts.append((datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f"), float(row[4].split()[0])))
        except (ValueError, IndexError):
            continue
    return pts


def metric(path, name):
    """Sum of a Prometheus counter over its label sets (one engine here)."""
    return sum(float(l.rsplit(" ", 1)[1]) for l in open(path) if l.startswith(name + "{") or l.startswith(name + " "))


def minutes(turns, warm_s, dur_s):
    """Per measured minute: turns started, cached fraction of their prompt tokens (failed turns left out)."""
    n, c, p = Counter(), Counter(), Counter()
    for t in turns:
        if t["error"] is None and warm_s <= t["start"] < dur_s:
            m = int(t["start"] // 60) + 1
            n[m] += 1; c[m] += t["cached_tokens"]; p[m] += t["prompt_tokens"]
    return [(m, n[m], c[m] / p[m] if p[m] else None) for m in range(warm_s // 60 + 1, dur_s // 60 + 1)]


def main():
    global ARMS
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/step4b")
    ap.add_argument("--arms", default="fp8kv,fp8kv-cap,fp8kv-gateway")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--log", default="sweep4b.log")
    ap.add_argument("--date", default="2026-12-04", help="UTC date of the first run")
    args = ap.parse_args()
    ARMS = args.arms.split(",")
    root = Path(args.root)
    starts = run_starts((root / args.log).read_text(), args.rep, args.date)
    power = load_power(root / "gpu.csv")

    rows, mrows = [], []
    for e in ENGINES:
        for a in ARMS:
            for s in LOADS:
                d = root / f"rep{args.rep}" / e / a
                j = json.loads((d / f"s{s}.json").read_text())
                W, D = int(j["config"]["warmup"]), int(j["config"]["duration"])
                turns = [json.loads(l) for l in open(d / f"s{s}.turns.jsonl")]
                mins = minutes(turns, W, D)
                for m, n, f in mins:
                    mrows.append({"engine": e, "arm": a, "sessions": s, "minute": m, "turns_started": n,
                                  "cached_fraction": "" if f is None else round(f, 4)})
                t0 = starts[(e, a, s)]
                pw = [w for t, w in power if t0 + timedelta(seconds=W) <= t < t0 + timedelta(seconds=D)]
                out_tok = j["output_tok_per_s"] * (D - W)
                pre = None
                if e == "vllm":
                    pre = metric(d / f"s{s}.metrics_end.txt", "vllm:num_preemptions_total") - \
                        metric(d / f"s{s}.metrics_start.txt", "vllm:num_preemptions_total")
                aw = j.get("admit_wait_s") or {}
                rows.append({
                    "engine": e, "arm": a, "sessions": s,
                    "turns_per_min": j["turns_per_min"], "goodput_per_min": j["goodput_turns_per_min_ttft_2s"],
                    "ttft_p50_s": j["ttft_ms"]["50"] / 1000, "ttft_p90_s": j["ttft_ms"]["90"] / 1000,
                    "ttft_p99_s": j["ttft_ms"]["99"] / 1000, "turn_p50_s": j["turn_ms"]["50"] / 1000,
                    "cached_fraction": j["client_cached_fraction"], "mean_prompt_tokens": j["mean_prompt_tokens"],
                    "thrash_minutes": sum(1 for _, n, f in mins if f is not None and f < THRASH),
                    "empty_minutes": sum(1 for _, n, f in mins if f is None),
                    "measured_minutes": len(mins),
                    "admit_wait_p50_s": aw.get("50"), "admit_wait_p90_s": aw.get("90"),
                    "sessions_admitted": j.get("sessions_admitted_in_window"),
                    "waiting_at_end": j.get("slots_waiting_at_gateway_at_end"),
                    "turns_ok": j["turns_ok"], "turns_err": j["turns_err"], "censored": j["censored_at_end"],
                    "echoed": j.get("echoed_prompt_turns", 0), "preemptions": pre,
                    "mean_power_w": sum(pw) / len(pw) if pw else None,
                    "j_per_out_token": sum(pw) / out_tok if out_tok else None,
                })
    for name, data in (("summary.csv", rows), ("minutes.csv", mrows)):
        with open(root / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

    R = {(r["engine"], r["arm"], r["sessions"]): r for r in rows}
    cols = [("turns_per_min", "Turns/min", "{:.1f}"), ("goodput_per_min", "Goodput", "{:.1f}"),
            ("ttft_p50_s", "TTFT p50 s", "{:.1f}"), ("ttft_p90_s", "TTFT p90 s", "{:.1f}"),
            ("ttft_p99_s", "TTFT p99 s", "{:.1f}"), ("cached_fraction", "Cached", "{:.2f}"),
            ("thrash_minutes", "Thrash min", "{}"), ("admit_wait_p50_s", "Wait p50 min", "min"),
            ("admit_wait_p90_s", "Wait p90 min", "min"), ("preemptions", "Preempt", "{:.0f}"),
            ("mean_prompt_tokens", "Prompt tok", "{:,.0f}"), ("j_per_out_token", "J/out tok", "{:.1f}")]
    print("| Engine | Arm | Sessions | " + " | ".join(c[1] for c in cols) + " |")
    print("|---|---|---|" + "---|" * len(cols))
    for e in ENGINES:
        for s in LOADS:
            for a in ARMS:
                r = R[(e, a, s)]
                cells = []
                for k, _, fmt in cols:
                    v = r[k]
                    cells.append("-" if v is None else f"{v / 60:.1f}" if fmt == "min" else fmt.format(v))
                print(f"| {e} | {a} | {s} | " + " | ".join(cells) + " |")
    print(f"\nTurns: ok {sum(r['turns_ok'] for r in rows)}, failed {sum(r['turns_err'] for r in rows)}, "
          f"censored {sum(r['censored'] for r in rows)}, vLLM prompt echoes stripped {sum(r['echoed'] for r in rows)}, "
          f"minutes with no turns started {sum(r['empty_minutes'] for r in rows)}")

    print("\n### KV capacity at start-up (tokens) and caps, from server.log")
    for e in ENGINES:
        for a in ARMS:
            t = (root / f"rep{args.rep}" / e / a / "server.log").read_text(errors="replace")
            kv = (re.findall(r"GPU KV cache size: ([\d,]+) tokens", t) or re.findall(r"max_total_num_tokens=(\d+)", t))[0]
            cap = re.findall(r"max_num_seqs['\"]?[:=] ?(\d+)", t) or re.findall(r"max_running_requests=(\d+)", t)
            print(f"| {e} | {a} | {int(kv.replace(',', '')):,} | cap {cap[0] if cap else 'default'} |")

    if "fp8kv-cap" not in ARMS:
        return
    print("\n### Predictions")
    x = lambda e, a, s, k="turns_per_min": R[(e, a, s)][k]  # noqa: E731
    for e in ENGINES:
        for s in LOADS:
            print(f"P1 {e} s={s}: cap/none = {x(e, 'fp8kv-cap', s) / x(e, 'fp8kv', s):.2f}x (<= 1.25)")
    for e in ENGINES:
        for s in LOADS:
            print(f"P2 {e} s={s}: gateway/none = {x(e, 'fp8kv-gateway', s) / x(e, 'fp8kv', s):.2f}x (>= 1.4), "
                  f"{x(e, 'fp8kv-gateway', s):.1f} turns/min (>= 30)")
    for e in ENGINES:
        print(f"P3 {e}: gateway 32/16 = {x(e, 'fp8kv-gateway', 32) / x(e, 'fp8kv-gateway', 16):.2f} (within 0.85-1.15)")
    for e in ENGINES:
        for s in LOADS:
            print(f"P4 {e} s={s}: gateway thrash minutes {x(e, 'fp8kv-gateway', s, 'thrash_minutes')} of "
                  f"{x(e, 'fp8kv-gateway', s, 'measured_minutes')} (<= 2)")
    for e in ENGINES:
        for s in LOADS:
            print(f"P5 {e} s={s}: gateway TTFT p90 {x(e, 'fp8kv-gateway', s, 'ttft_p90_s'):.1f} s (<= 4)")
    for e in ENGINES:
        for s, rng in ((16, "1-4"), (32, "4-12")):
            print(f"P6 {e} s={s}: median admission wait {x(e, 'fp8kv-gateway', s, 'admit_wait_p50_s') / 60:.1f} min ({rng})")


if __name__ == "__main__":
    main()
