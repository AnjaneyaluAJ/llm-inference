"""Phase H (docs/ergo_h100_plan.md, amendment 4): Terminal-Bench 4.1 on the self-hosted Ergo server.

Reads the Harbor job archive results/ergo/phaseH/tb41_pass1.tar.gz plus the server metrics before and after,
writes results/ergo/phaseH/summary.json and prints the markdown tables.

Usage: python bench/ergo_tb_analyze.py results/ergo/phaseH
"""
import json, re, statistics as st, sys, tarfile
from collections import Counter
from datetime import datetime
from pathlib import Path

D = Path(sys.argv[1])
STOP = datetime.fromisoformat("2026-12-11T08:24:51+00:00")  # STOP_AT_30 in phaseH.log (user decision)
GPU_TASKS = ["fp8-rmsnorm-gemm", "jax-speedrun-gpu", "math-eval-grader"]
N_ALL, CONTEXT = 66, 131072
AA = 49.0


def ts(x):
    return datetime.fromisoformat(x.replace("Z", "+00:00")) if x else None


def metrics(p):
    d = {}
    for l in open(p):
        m = re.match(r"(vllm:[a-z_]+)\{.*\} ([0-9.e+]+)$", l)
        if m:
            d[m.group(1)] = d.get(m.group(1), 0) + float(m.group(2))
    return d


trials = {}
with tarfile.open(D / "tb41_pass1.tar.gz") as tf:
    for m in tf.getmembers():
        parts = m.name.split("/")
        if len(parts) == 3 and parts[2] == "result.json":
            trials.setdefault(parts[1], {})["result"] = json.load(tf.extractfile(m))
        if len(parts) == 4 and parts[2:] == ["agent", "mini-swe-agent.trajectory.json"]:
            try:
                trials.setdefault(parts[1], {})["traj"] = json.load(tf.extractfile(m))
            except json.JSONDecodeError:
                pass

rows = []
for tid, t in sorted(trials.items()):
    r = t["result"]
    name = tid.split("__")[0]
    ex = (r.get("exception_info") or {}).get("exception_type")
    reward = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    fin = ts(r.get("finished_at"))
    ae = r.get("agent_execution") or {}
    tr = t.get("traj") or {}
    msgs = tr.get("messages", [])
    usage = [((m.get("extra") or {}).get("response") or {}).get("usage") or {} for m in msgs if m.get("role") == "assistant"]
    prompts = [u.get("prompt_tokens", 0) for u in usage]
    exit_status = (tr.get("info") or {}).get("exit_status") or ""
    if fin is None or fin > STOP:
        outcome = "stopped early"
    elif ex in ("ValueError",) and not msgs:
        outcome = "harness: agent lacks 'skills' support"
    elif exit_status == "ContextWindowExceededError":
        outcome = "context full (prompt over 131,072)"
    elif exit_status == "RepeatedFormatError":
        outcome = "context nearly full (no room left to answer)"
    elif exit_status == "Submitted":
        outcome = "submitted"
    else:
        outcome = exit_status or ex or "other"
    rows.append({"task": name, "trial": tid, "outcome": outcome, "reward": reward, "passed": reward == 1.0,
                 "exception": ex, "exit_status": exit_status, "steps": len(usage),
                 "max_prompt_tokens": max(prompts) if prompts else 0,
                 "output_tokens": sum(u.get("completion_tokens", 0) for u in usage),
                 "agent_minutes": (ts(ae["finished_at"]) - ts(ae["started_at"])).total_seconds() / 60
                 if ae.get("finished_at") and ae.get("started_at") else None})

scored = [r for r in rows if r["outcome"] != "stopped early"]
ran = [r for r in scored if not r["outcome"].startswith("harness")]
passed = sum(r["passed"] for r in scored)
ctx = [r for r in ran if r["outcome"].startswith("context")]
m0, m1 = metrics(D / "metrics_start.txt"), metrics(D / "metrics_end.txt")
dm = {k: m1.get(k, 0) - m0.get(k, 0) for k in m1}
mins = [r["agent_minutes"] for r in ran if r["agent_minutes"]]
log = open(D / "phaseH.log").read()
start = datetime.fromisoformat("2026-12-10T" + re.search(r"\[(\d\d:\d\d:\d\d)\] START", log).group(1) + "+00:00")

S = {
    "tasks_in_dataset": N_ALL, "gpu_tasks_not_run": GPU_TASKS, "trials_started": len(rows),
    "scored_trials": len(scored), "stopped_early": [r["task"] for r in rows if r["outcome"] == "stopped early"],
    "trials_where_model_ran": len(ran), "passed": passed, "passed_tasks": [r["task"] for r in scored if r["passed"]],
    "pass_rate_scored": passed / len(scored), "pass_rate_model_ran": passed / len(ran),
    "outcomes": Counter(r["outcome"] for r in scored),
    "passed_by_outcome": Counter(r["outcome"] for r in scored if r["passed"]),
    "context_limited_share_of_ran": len(ctx) / len(ran),
    "agent_minutes_p50": st.median(mins), "agent_minutes_max": max(mins),
    "steps_p50": st.median(r["steps"] for r in ran),
    "output_tokens_per_trial_p50": st.median(r["output_tokens"] for r in ran),
    "wall_hours_to_stop": (STOP - start).total_seconds() / 3600,
    "tasks_per_hour": len(scored) / ((STOP - start).total_seconds() / 3600),
    "server": {"preemptions": dm.get("vllm:num_preemptions_total"),
               "prompt_tokens": dm.get("vllm:prompt_tokens_total"),
               "generation_tokens": dm.get("vllm:generation_tokens_total"),
               "prefix_cache_hit_fraction": dm["vllm:prefix_cache_hits_total"] / dm["vllm:prefix_cache_queries_total"]},
    "artificial_analysis_tb41": AA,
    "rows": rows,
}
json.dump(S, open(D / "summary.json", "w"), indent=1, default=str)

print(f"scored {len(scored)} (model ran {len(ran)}), passed {passed}: {passed/len(scored):.1%} of scored, "
      f"{passed/len(ran):.1%} of model-ran; stopped early {S['stopped_early']}")
print(f"context-limited {len(ctx)}/{len(ran)} = {S['context_limited_share_of_ran']:.0%}; agent minutes p50 "
      f"{S['agent_minutes_p50']:.0f} max {S['agent_minutes_max']:.0f}; steps p50 {S['steps_p50']}; "
      f"output tokens p50 {S['output_tokens_per_trial_p50']:,.0f}")
print(f"{S['wall_hours_to_stop']:.1f} h to the stop, {S['tasks_per_hour']:.2f} tasks/h; server {S['server']}")
print()
print("| How the trial ended | Trials | Passed |")
print("|---|---|---|")
for k, v in S["outcomes"].most_common():
    print(f"| {k} | {v} | {S['passed_by_outcome'].get(k, 0)} |")
print()
print("| Task | Ended | Passed | Steps | Largest prompt | Output tokens | Agent minutes |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['task']} | {r['outcome']} | {'yes' if r['passed'] else ('-' if r['outcome'] == 'stopped early' else 'no')} | "
          f"{r['steps']} | {r['max_prompt_tokens']:,} | {r['output_tokens']:,} | "
          f"{'' if r['agent_minutes'] is None else round(r['agent_minutes'])} |")
