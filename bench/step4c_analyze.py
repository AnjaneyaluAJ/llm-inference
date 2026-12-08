"""Step 4c analysis (docs/step4c_offload_1gpu_plan.md): past the KV cache limit on one L40S, CPU KV offload vs
the Step 4b gateway.

Data, all under results/step4c/:
  rep2/<engine>/<arm>/s<N>.*      the sweep, 2026-12-06 18:40 to 2026-12-07 01:12 UTC (sweep4c.log, gpu.csv)
  rerun/results/step4c_rerun_s<N>/rep2/vllm/fp8kv-cpu/s<N>.*
                                  vLLM fp8kv-cpu again, a fresh server per load, 2026-12-07 09:51-10:58 UTC
                                  (rerun/logs/rerun4c.log, gpu.csv in each folder)
  check/<engine>/fp8kv-cpu/       the checks before the sweep (offload_check.json, smoke run)

vLLM fp8kv-cpu: in the sweep its server hung 16 minutes into s32 and s16 then got no answers; in the rerun s16
ran cleanly and s32 crashed (CUDA illegal memory access) 11 minutes in. So s16 is taken from the rerun, and s32
is reported for each attempt over the measured minutes before the failure only (marked partial, not scored).

Usage: python bench/step4c_analyze.py [--root results/step4c] [--step4b results/step4b/summary.csv]
Writes <root>/summary.csv and <root>/minutes.csv, and prints the tables used in the README.
"""
import argparse, csv, json, re
from datetime import timedelta
from pathlib import Path

from step4b_analyze import load_power, metric, minutes, run_starts, THRASH
from agentload import pct

ENGINES = ["vllm", "sglang"]
ARMS = ["fp8kv", "fp8kv-cpu", "fp8kv-gateway"]
LOADS = [16, 32]


def summarize(turns, W, E):
    """agentload.py's window summary, with the window end E (seconds) in place of the run's duration."""
    meas = [r for r in turns if W <= r["start"] < E]
    ok = [r for r in meas if r["error"] is None and r["end"] < E]
    done_in = [r for r in turns if r["error"] is None and W <= r["end"] < E]
    mins = (E - W) / 60
    ttft = [r["ttft"] for r in ok]
    ct = [(r["cached_tokens"] or 0, r["prompt_tokens"]) for r in ok if r["prompt_tokens"] and r["cached_tokens"] is not None]
    pt = [r["prompt_tokens"] for r in ok if r["prompt_tokens"]]
    return {
        "turns_per_min": len(done_in) / mins,
        "goodput_turns_per_min_ttft_2s": sum(1 for r in done_in if r["ttft"] <= 2.0) / mins,
        "output_tok_per_s": sum(r["output_tokens"] for r in done_in) / (E - W),
        "ttft_ms": {str(p): 1000 * pct(ttft, p) for p in (50, 90, 99)},
        "turn_ms": {str(p): 1000 * pct([r["e2e"] for r in ok], p) for p in (50, 90, 99)},
        "client_cached_fraction": sum(c for c, _ in ct) / sum(p for _, p in ct),
        "mean_prompt_tokens": sum(pt) / len(pt),
        "turns_ok": len(ok), "turns_err": 0, "censored_at_end": 0, "echoed_prompt_turns": 0,
    }


def offload_bytes(d, s):
    """vLLM's CPU-tier traffic in the window: GB each way and the copy rate the counters imply."""
    out = {}
    for kind in ("CPU_to_GPU", "GPU_to_CPU"):
        def get(x, name):
            return sum(float(l.rsplit(" ", 1)[1]) for l in open(d / f"s{s}.metrics_{x}.txt")
                       if l.startswith(name + "{") and f'transfer_type="{kind}"' in l)
        b = get("end", "vllm:kv_offload_total_bytes_total") - get("start", "vllm:kv_offload_total_bytes_total")
        t = get("end", "vllm:kv_offload_total_time_total") - get("start", "vllm:kv_offload_total_time_total")
        out[kind] = (b / 1e9, b / 1e9 / t if t else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/step4c")
    ap.add_argument("--step4b", default="results/step4b/summary.csv")
    args = ap.parse_args()
    root = Path(args.root)
    rr = root / "rerun"
    sweep_starts = run_starts((root / "sweep4c.log").read_text(), 2, "2026-12-06")
    rerun_starts = run_starts((rr / "logs/rerun4c.log").read_text(), 2, "2026-12-07")
    power = {"sweep": load_power(root / "gpu.csv")}
    for s in LOADS:
        power[f"rerun{s}"] = load_power(rr / f"results/step4c_rerun_s{s}/gpu.csv")

    # (engine, arm, load, label) -> (folder, start time, power key, window end in s or None for the full run)
    cells = []
    for e in ENGINES:
        for a in ARMS:
            for s in LOADS:
                if (e, a) != ("vllm", "fp8kv-cpu"):
                    cells.append((e, a, s, "", root / f"rep2/{e}/{a}", sweep_starts[(e, a, s)], "sweep", None))
    vc = "vllm", "fp8kv-cpu"
    cells.append((*vc, 16, "rerun", rr / "results/step4c_rerun_s16/rep2/vllm/fp8kv-cpu",
                  rerun_starts[(*vc, 16)], "rerun16", None))
    # partial: whole measured minutes before the server stopped answering (last turn ended at 964 s and 661 s)
    cells.append((*vc, 32, "partial, sweep (hung)", root / "rep2/vllm/fp8kv-cpu", sweep_starts[(*vc, 32)], "sweep", 960))
    cells.append((*vc, 32, "partial, rerun (crashed)", rr / "results/step4c_rerun_s32/rep2/vllm/fp8kv-cpu",
                  rerun_starts[(*vc, 32)], "rerun32", 660))

    rows, mrows, offl = [], [], {}
    for e, a, s, label, d, t0, pk, end in cells:
        j = json.loads((d / f"s{s}.json").read_text())
        W, D = int(j["config"]["warmup"]), int(j["config"]["duration"])
        turns = [json.loads(l) for l in open(d / f"s{s}.turns.jsonl")]
        E = end or D
        if end:
            j = {**j, **summarize(turns, W, E)}
        mins = minutes(turns, W, E)
        for m, n, f in mins:
            mrows.append({"engine": e, "arm": a, "sessions": s, "source": label, "minute": m, "turns_started": n,
                          "cached_fraction": "" if f is None else round(f, 4)})
        pw = [w for t, w in power[pk] if t0 + timedelta(seconds=W) <= t < t0 + timedelta(seconds=E)]
        out_tok = j["output_tok_per_s"] * (E - W)
        pre = None
        if e == "vllm" and not end:
            pre = metric(d / f"s{s}.metrics_end.txt", "vllm:num_preemptions_total") - \
                metric(d / f"s{s}.metrics_start.txt", "vllm:num_preemptions_total")
        if e == "vllm" and a == "fp8kv-cpu" and not end:
            offl[s] = offload_bytes(d, s)
        aw = j.get("admit_wait_s") or {}
        rows.append({
            "engine": e, "arm": a, "sessions": s, "source": label, "window_min": (E - W) / 60,
            "turns_per_min": j["turns_per_min"], "goodput_per_min": j["goodput_turns_per_min_ttft_2s"],
            "ttft_p50_s": j["ttft_ms"]["50"] / 1000, "ttft_p90_s": j["ttft_ms"]["90"] / 1000,
            "ttft_p99_s": j["ttft_ms"]["99"] / 1000, "turn_p50_s": j["turn_ms"]["50"] / 1000,
            "cached_fraction": j["client_cached_fraction"], "mean_prompt_tokens": j["mean_prompt_tokens"],
            "thrash_minutes": sum(1 for _, n, f in mins if f is not None and f < THRASH),
            "empty_minutes": sum(1 for _, n, f in mins if f is None), "measured_minutes": len(mins),
            "admit_wait_p50_s": aw.get("50"), "admit_wait_p90_s": aw.get("90"),
            "turns_ok": j["turns_ok"], "turns_err": j["turns_err"], "censored": j["censored_at_end"],
            "echoed": j.get("echoed_prompt_turns", 0), "preemptions": pre,
            "mean_power_w": sum(pw) / len(pw) if pw else None,
            "j_per_out_token": sum(pw) / out_tok if out_tok else None,
        })
    for name, data in (("summary.csv", rows), ("minutes.csv", mrows)):
        with open(root / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

    full = {(r["engine"], r["arm"], r["sessions"]): r for r in rows if "partial" not in r["source"]}
    cols = [("window_min", "Min", "{:.0f}"), ("turns_per_min", "Turns/min", "{:.1f}"),
            ("goodput_per_min", "Goodput", "{:.1f}"), ("ttft_p50_s", "TTFT p50 s", "{:.1f}"),
            ("ttft_p90_s", "TTFT p90 s", "{:.1f}"), ("ttft_p99_s", "TTFT p99 s", "{:.1f}"),
            ("cached_fraction", "Cached", "{:.2f}"), ("thrash_minutes", "Thrash min", "{}"),
            ("admit_wait_p50_s", "Wait p50 min", "min"), ("preemptions", "Preempt", "{:.0f}"),
            ("mean_prompt_tokens", "Prompt tok", "{:,.0f}"), ("j_per_out_token", "J/out tok", "{:.1f}")]
    print("| Engine | Sessions | Arm | " + " | ".join(c[1] for c in cols) + " |")
    print("|---|---|---|" + "---|" * len(cols))
    for e in ENGINES:
        for s in LOADS:
            for r in [r for r in rows if r["engine"] == e and r["sessions"] == s]:
                cells_ = ["-" if r[k] is None else f"{r[k] / 60:.1f}" if f == "min" else f.format(r[k]) for k, _, f in cols]
                arm = r["arm"] + (f" ({r['source']})" if r["source"] else "")
                print(f"| {e} | {s} | {arm} | " + " | ".join(cells_) + " |")
    print(f"\nTurns (full runs): ok {sum(r['turns_ok'] for r in full.values())}, "
          f"failed {sum(r['turns_err'] for r in full.values())}, censored {sum(r['censored'] for r in full.values())}, "
          f"vLLM prompt echoes {sum(r['echoed'] for r in full.values())}, "
          f"minutes with no turns started {sum(r['empty_minutes'] for r in full.values())}")

    print("\n### vLLM CPU-tier traffic in the window (GB, GB/s while copying)")
    for s, o in offl.items():
        print(f"s{s}: " + ", ".join(f"{k} {g:,.0f} GB at {r:.1f} GB/s" for k, (g, r) in o.items()))

    print("\n### Offload check (before the sweep)")
    chk = {}
    for e in ENGINES:
        c = json.loads((root / f"check/{e}/fp8kv-cpu/offload_check.json").read_text())
        chk[e] = c
        rs = c["rows"]
        print(f"{e}: median TTFT cold {c['median_ttft']['ttft_cold']:.2f} s, after eviction "
              f"{c['median_ttft']['ttft_after_evict']:.2f} s, again {c['median_ttft']['ttft_again']:.2f} s; "
              f"first 64 tokens same as cold: after eviction {c['same_after_evict']}/{c['n']}, again {c['same_again']}/{c['n']}; "
              f"after eviction same as again {sum(r['after_evict'] == r['again'] for r in rs)}/{c['n']}; "
              f"cached tokens after eviction median {sorted(r['cached_after_evict'] for r in rs)[len(rs) // 2]}")

    print("\n### Predictions")
    x = lambda e, a, s, k="turns_per_min": full[(e, a, s)][k] if (e, a, s) in full else None  # noqa: E731
    for e in ENGINES:
        for s in LOADS:
            if (e, s) == ("vllm", 32):
                print(f"P1/P2/P3 vllm s=32: not scored (both attempts failed); partial rates below"); continue
            cpu, none, gw = x(e, "fp8kv-cpu", s), x(e, "fp8kv", s), x(e, "fp8kv-gateway", s)
            print(f"P1 {e} s={s}: cpu/none = {cpu / none:.2f}x (>= 1.4)")
            print(f"P2 {e} s={s}: cpu/gateway = {cpu / gw:.2f}x (>= 0.75)")
            print(f"P3 {e} s={s}: TTFT p50 cpu/gateway = {x(e, 'fp8kv-cpu', s, 'ttft_p50_s'):.1f}/"
                  f"{x(e, 'fp8kv-gateway', s, 'ttft_p50_s'):.1f} = "
                  f"{x(e, 'fp8kv-cpu', s, 'ttft_p50_s') / x(e, 'fp8kv-gateway', s, 'ttft_p50_s'):.1f}x (>= 3)")
    for r in rows:
        if "partial" in r["source"]:
            print(f"   partial vllm s=32 ({r['source']}, {r['window_min']:.0f} min): {r['turns_per_min']:.1f} turns/min = "
                  f"{r['turns_per_min'] / x('vllm', 'fp8kv', 32):.1f}x none, "
                  f"{r['turns_per_min'] / x('vllm', 'fp8kv-gateway', 32):.2f}x gateway; TTFT p50 {r['ttft_p50_s']:.1f} s; "
                  f"J/out tok {r['j_per_out_token']:.1f}")
    for e in ENGINES:
        m = chk[e]["median_ttft"]
        print(f"P4 {e}: TTFT after eviction / cold = {m['ttft_after_evict']:.2f}/{m['ttft_cold']:.2f} = "
              f"{m['ttft_after_evict'] / m['ttft_cold']:.3f} (<= 0.25)")
    for e in ENGINES:
        if e == "vllm":
            print("P5 vllm s=32: not scored (both attempts failed)"); continue
        print(f"P5 {e} s=32: J/out tok cpu/none = {x(e, 'fp8kv-cpu', 32, 'j_per_out_token'):.1f}/"
              f"{x(e, 'fp8kv', 32, 'j_per_out_token'):.1f} = "
              f"{x(e, 'fp8kv-cpu', 32, 'j_per_out_token') / x(e, 'fp8kv', 32, 'j_per_out_token'):.2f} (<= 0.5)")
    b4 = {(r["engine"], r["arm"], int(r["sessions"])): float(r["turns_per_min"]) for r in csv.DictReader(open(args.step4b))}
    for e in ENGINES:
        for a in ("fp8kv", "fp8kv-gateway"):
            for s in LOADS:
                tag = "(predicted)" if s == 32 else "(not predicted)"
                print(f"P6 {e} {a} s={s}: 4c {x(e, a, s):.1f} vs 4b {b4[(e, a, s)]:.1f} = "
                      f"{x(e, a, s) / b4[(e, a, s)]:.2f}x {tag} (within 0.75-1.25)")

    print("\n### KV capacity at start-up (tokens)")
    for e, a, s, label, d, *_ in cells:
        t = (d / "server.log").read_text(errors="replace")
        kv = (re.findall(r"GPU KV cache size: ([\d,]+) tokens", t) or re.findall(r"max_total_num_tokens=(\d+)", t))
        host = re.findall(r"host pool: (\d+) tokens", t)
        print(f"| {e} | {a} | s{s} {label} | {int(kv[0].replace(',', '')):,} | host {host[0] if host else '-'} |")


if __name__ == "__main__":
    main()
