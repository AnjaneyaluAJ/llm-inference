# Step 4c results: past the cache limit, does CPU KV offload do what the gateway did?

Plan and predictions, written before the run: [docs/step4c_offload_1gpu_plan.md](../../docs/step4c_offload_1gpu_plan.md)
(committed 2026-12-06 17:08:19 UTC; the checks' first GPU sample is at 17:08:42). Every number below comes from
[summary.csv](summary.csv), [minutes.csv](minutes.csv) and the output of
`python bench/step4c_analyze.py --root results/step4c`. Raw data: the sweep archive sha256 `c1e314a9...0f18816f`
and the rerun archive `dccb676c...04785f21`, each matching the instance's copy. The crashed run's
`s32.turns.jsonl` in the repository leaves out 1,474,142 "Cannot connect to host" rows the client logged after
the engine died (the full 593 MB file is kept outside the repository); no turn the analysis reads is among them.

**Setup:**
- Qwen3-32B in 4-bit (`RedHatAI/Qwen3-32B-quantized.w4a16`) on one NVIDIA L40S 48 GB (AWS g6e.8xlarge,
  us-west-2a, 248 GiB RAM), the Step 4a-4b instance. Checks 2026-12-06 17:08-18:03 UTC, sweep 18:40 to
  01:12, rerun of one arm 2026-12-07 09:51-10:58.
- vLLM v0.34.0 and SGLang v0.5.23, prefix cache on, FP8 KV cache, default settings otherwise.
- The Step 4a/4b agent sessions, unchanged: a 3,000-token shared prefix, 12 turns each adding a 150-token reply
  and a 1,500-token tool result, a 2 s mean pause. The measured turns averaged 13.2k-13.6k prompt tokens in
  every cell.
- Three arms per engine. `fp8kv`: no limit. `fp8kv-cpu`: the same engine with a 100 GiB CPU tier for the KV
  cache (vLLM's `OffloadingConnector`, SGLang's HiCache), no limit. `fp8kv-gateway`: Step 4b's gateway, at most
  K conversations active (K = 10 on vLLM, 9 on SGLang).
- 16 and 32 concurrent sessions, closed loop. 30-minute runs measured from minute 3 (27 minutes). One run
  per cell, new seeds against Step 4b. Differences under ~25% are read as no difference.

## Results

| Engine | Arm | Sessions | Turns/min | Goodput* | TTFT p50 | TTFT p90 | TTFT p99 | Cached | Thrashing minutes | J per output token |
|---|---|---|---|---|---|---|---|---|---|---|
| vLLM | no limit | 16 | 16.4 | 4.6 | 5.6 s | 44.2 s | 60.5 s | 0.51 | 19 of 27 | 8.3 |
| vLLM | CPU offload | 16 | **44.8** | 14.9 | 3.1 s | 7.0 s | 13.0 s | 0.88 | **0** | **2.8** |
| vLLM | gateway 10 | 16 | 40.3 | **21.7** | **1.9 s** | **4.0 s** | 5.3 s | 0.88 | **0** | 3.0 |
| vLLM | no limit | 32 | 11.8 | 0.0 | 86 s | 118 s | 132 s | 0.24 | 26 | 11.7 |
| vLLM | CPU offload | 32 | failed twice; before failing: 42.9 and 43.0 (13 and 8 min) | 0.0 | 22 s | 29 s | 32 s | 0.87 | 0 | 2.8-2.9 |
| vLLM | gateway 10 | 32 | 38.1 | **21.9** | **1.7 s** | **4.3 s** | 16.5 s | 0.87 | **0** | 3.2 |
| SGLang | no limit | 16 | 21.9 | 0.4 | 18.9 s | 46.2 s | 79.8 s | 0.68 | 3 | 6.0 |
| SGLang | CPU offload | 16 | **42.7** | 1.1 | 6.9 s | 17.0 s | 20.2 s | 0.89 | **0** | **2.9** |
| SGLang | gateway 9 | 16 | 37.1 | **19.4** | **1.9 s** | **4.0 s** | 6.3 s | 0.89 | **0** | 3.2 |
| SGLang | no limit | 32 | 10.9 | 0.0 | 134 s | 179 s | 199 s | 0.24 | 21 | 12.4 |
| SGLang | CPU offload | 32 | **42.8** | 0.0 | 28.1 s | 39.0 s | 41.4 s | 0.89 | **0** | **2.8** |
| SGLang | gateway 9 | 32 | 34.8 | **18.5** | **1.8 s** | **4.6 s** | 16.9 s | 0.87 | **0** | 3.5 |

\*Goodput: turns per minute whose first token came within 2 s. Time to first token (TTFT) is measured from
when the turn is sent; for the gateway it excludes the wait before a conversation starts (median 1.8 / 6.0 min
on vLLM at 16 / 32 sessions, 2.3 / 6.8 min on SGLang). "Cached": fraction of prompt tokens the engine reported
as cached; both engines count tokens loaded back from the CPU tier as cached (checked before the sweep). A
thrashing minute is a measured minute whose started turns had a cached fraction below 0.5. Energy: GPU joules
per output token, gross; mean power was 299-346 W in every run.

vLLM with offload at 16 sessions is the rerun on a fresh server (below). Its 32-session row is the measured
minutes before the server stopped answering, in each of two attempts; it is not scored.

### Minute by minute

Turns started / cached fraction in each measured minute:

```
vLLM, 16, no limit:      9/.19  9/.17  8/.19 10/.21  8/.19  8/.24 24/.76 48/.85 47/.84 19/.55 10/.18 10/.18  7/.18  7/.16
                        10/.26  6/.17 12/.28 37/.81 49/.86 29/.72 15/.31  9/.17  9/.18  8/.16  9/.22  7/.20 16/.74
vLLM, 16, offload:      38/.89 47/.86 45/.86 46/.88 39/.90 42/.88 56/.86 47/.88 40/.89 40/.89 49/.86 48/.87 44/.89 40/.89
                        47/.87 48/.87 47/.89 41/.89 45/.88 48/.87 45/.88 42/.89 43/.88 48/.87 45/.88 44/.89 46/.88
vLLM, 32, offload (1):  42/.87 46/.88 40/.89 38/.89 41/.88 41/.87 46/.86 50/.87 42/.87 46/.86 43/.88 43/.88 13/.89 | hung
vLLM, 32, offload (2):  43/.87 45/.88 44/.88 40/.89 38/.88 43/.87 48/.86 20/.87 | crashed
SGLang, 32, offload:    32/.88 45/.89 39/.90 45/.90 39/.89 39/.89 56/.86 42/.88 42/.88 43/.88 47/.88 37/.90 38/.90 36/.90
                        52/.87 39/.87 47/.88 45/.88 41/.88 45/.89 49/.89 43/.89 39/.89 43/.88 47/.88 40/.89 43/.89
```

With offload, every minute is a hitting minute: 32-56 turns at 0.86-0.90 cached, at both loads, on both
engines, while it ran (the last minute before each failure is low because turns started in it had not
finished). Without a limit, vLLM at 16 sessions spent 19 of 27 minutes thrashing this time (Step
4b's run of the same cell: 5).

### Conversation time

By Little's law, as in Step 4b: minutes a slot spends on one conversation = sessions / (turns per minute / 12).

| Engine | Sessions | No limit | CPU offload | Gateway (of which waiting, median) |
|---|---|---|---|---|
| vLLM | 16 | 11.7 min | **4.3 min** | 4.8 min (1.8) |
| vLLM | 32 | 32.6 min | (8.9 min while it ran) | 10.1 min (6.0) |
| SGLang | 16 | 8.8 min | **4.5 min** | 5.2 min (2.3) |
| SGLang | 32 | 35.1 min | **9.0 min** | 11.0 min (6.8) |

Offload finished conversations a little sooner than the gateway (within the noise floor). The wait sits in a
different place: with the gateway, a conversation waits 6-7 minutes once and then each turn's first token
comes in about 2 s; with offload, it starts at once and at 32 sessions each of its 12 turns waits a median of
22-28 s.

### What the CPU tier did

- **Offload check** (10 prompts of 16k tokens, each pushed out of GPU memory by 224k tokens of other prompts,
  then sent again): median time to first token 7.5 s cold, **0.29 s** after eviction, 0.12 s with the prompt
  still on the GPU (vLLM); 8.0 s, **0.23 s**, 0.11 s (SGLang). The engines reported 16.8k-16.9k cached tokens
  after eviction, so the history came back from the CPU tier, not from a recompute.
- **Same output:** the first 64 greedy tokens after eviction equalled those with the prompt still on the GPU in
  10 of 10 prompts on each engine. Both differed from the cold run in 5 (vLLM) and 6 (SGLang) of 10, the usual
  difference between the cached and uncached arithmetic paths, not an offload effect.
- **Traffic (vLLM, 16 sessions, 27 minutes):** 402 GB copied back to the GPU and 261 GB copied out, at 13.3 and
  13.1 GB/s while copying, so about 50 s of copying in 27 minutes. SGLang's metrics endpoint returned nothing in
  this setup, so there are no SGLang counters.
- **KV room on the GPU** was unchanged by offload: 173,056 tokens (vLLM), 153,751 (SGLang). SGLang's host pool:
  762,940 tokens in 100 GB.

## The vLLM failures at 32 sessions

vLLM with offload at 32 sessions failed both times it was run, each time on a fresh server with 32 sessions as
its first load:

1. **Sweep, 2026-12-06:** 16 minutes in (22:18:54 UTC) the engine stopped making progress: 13 requests
   running, 14 waiting, 3 deferred, one KV fetch from the CPU tier "waiting to start" that never started,
   generation at 0 tokens/s. No error in the log. The server never recovered, so the 16-session run that
   followed on it got no answers (16 socket timeouts after 900 s). That run is kept in `rep2/` as evidence and
   replaced by the rerun.
2. **Rerun, 2026-12-07:** 11 minutes in (10:38:57 UTC) the engine died with `CUDA driver error: an illegal
   memory access was encountered` in a kernel launch (`EngineDeadError`), with 11 requests running, 12 waiting
   and 5 KV fetches waiting or in progress.

The 16-session rerun on its own fresh server ran all 30 minutes without a problem. In both failures the queue
was deep (23-30 requests in the engine) and several loads from the CPU tier were in flight; at 16 sessions the queue was
short. We did not find the cause, and we do not know whether a setting avoids it. SGLang's HiCache ran both
loads to the end.

## Predictions vs results

| # | Prediction | Result | Verdict |
|---|---|---|---|
| 1 | Offload ≥ 1.4x the turns/min of no limit, 16 and 32 sessions, both engines | 2.74x (vLLM 16); 1.96x, 3.92x (SGLang); vLLM 32 not scored (3.6-3.7x while it ran) | **held** where scored |
| 2 | Offload ≥ 0.75x the gateway's turns/min | 1.11x (vLLM 16); 1.15x, 1.23x (SGLang); vLLM 32 1.13x while it ran | **held** where scored |
| 3 | Offload's median TTFT ≥ 3x the gateway's | vLLM 16: 1.7x; SGLang: 3.7x, 15.2x; vLLM 32 13x while it ran | **partly wrong**: vLLM at 16 missed |
| 4 | Offload check: TTFT after eviction ≤ 0.25x cold | 0.039x (vLLM), 0.028x (SGLang) | **held** |
| 5 | At 32 sessions, offload ≤ 0.5x the J per output token of no limit | SGLang 0.23x; vLLM not scored (0.24x while it ran) | **held** where scored |
| 6 | No limit and gateway at 32 sessions within 25% of Step 4b | 0.99x, 1.01x (vLLM); 1.08x, 1.01x (SGLang) | **held** |

Four held where scored, one was partly wrong, and the vLLM 32-session cells of 1, 2, 3 and 5 could not be
scored because the server failed. The partial numbers point the same way as SGLang's.

**Why prediction 3 missed on vLLM at 16 sessions.** The prediction assumed most requests would wait inside the
engine. At 16 sessions the histories average about 13k tokens, about 210k in all, against vLLM's 173k of GPU
room: only a few requests at a time do not fit, so the queue stayed short and the median first token was 3.1 s.
SGLang, with 11% less room, queued more (6.9 s, 3.7x). At 32 sessions, where about 420k tokens compete for the
room, the median rose to 22-28 s on both.

**Prediction 1 on vLLM at 16 used a weak baseline.** This run's no-limit cell served 16.4 turns/min, against
27.9 in Step 4b (19 thrashing minutes against 5; this step's plan left it out of prediction 6 because it cycles between hitting and
thrashing). Against Step 4b's run, offload is 1.6x; it still clears 1.4x.

**Prediction 6 at 16 sessions** (not predicted): the gateway cells were within 2% of Step 4b, SGLang's no-limit
cell within 6%, and vLLM's no-limit cell 0.59x, the swing just described.

## What this shows

- **Offload kept the cache hitting without turning anyone away.** At 16 and 32 sessions it served 43-45 turns
  per minute on both engines while it ran, 2-4x no limit, with 0.87-0.90 of prompt tokens cached and no
  thrashing minute. The GPU copies back a history in a fraction of a second instead of re-reading it for 7-8 s.
- **It matched or beat the gateway on throughput, and lost on time to first token.** Offload served 1.1-1.2x the
  gateway's turns per minute (within the noise floor) and finished conversations 10-20% sooner. But past the GPU's
  room the engine queues requests, so each turn waits: a median of 3-7 s at 16 sessions and 22-28 s at 32,
  against about 2 s with the gateway. Goodput (first token within 2 s) was 0-15 turns/min with offload, 18-22
  with the gateway.
- **Which one fits depends on who waits.** For agents, where only the time to finish a task matters, offload
  is at least as good, with no wait to start. For a person watching each turn, the gateway's one wait before
  the conversation and 2 s turns may be better than 20-30 s before every reply at 32 sessions. The two can be
  combined; not tested here.
- **Energy per token fell 4x** at 32 sessions on SGLang (12.4 to 2.8 J), a little below the gateway's 3.5 J.
- **vLLM's offload was not stable at 32 sessions** in this version: it hung once and crashed once, after 11-16
  minutes. SGLang's ran the full time at both loads.

## Errors and engine quirks

- 30 of 9,217 measured turns in the full runs failed (0.3%): 28 "no text chunks received (usage said 150
  tokens)", as in Step 4b, and 2 where vLLM's stream carried 18k characters of echoed prompt that the client
  could not strip. Left out of turns per minute.
- vLLM echoed the prompt in 48 streams; the client strips the echo, as in Steps 4a-4b.
- 32 turns were still in flight at the end of the window (censored), all in the no-limit runs at 32 sessions.
- 6 measured minutes had no turns started, all at 32 sessions without a limit (5 in SGLang's run). They are not
  counted as thrashing minutes.

## Deviations from the plan

- **vLLM offload rerun.** The plan had one server per arm running both loads. After the hang, vLLM's offload arm
  was run again the next morning with a fresh server per load (16, then 32), same seeds and settings, written
  to `rerun/` (`python bench/agent_compare.py --args configs/step4c_engine_args.json --only vllm:fp8kv-cpu
  --loads <16 or 32> --reps 1 --first-rep 2 --duration 1800 --warmup 180`). The 16-session result is the rerun's; the 32-session cell failed again and is reported as
  partial, not scored. The machine sat idle from 01:12 to 09:51 UTC before the rerun.
- **Partial windows** for the failed runs: whole measured minutes before the last completed turn (minutes
  4-16 and 4-11), with turns per minute counted from turns that ended in that window, as the load generator
  does for full runs.
- **Not recorded:** SGLang's offload counters (its metrics endpoint returned an empty page in all runs) and host
  memory used during the runs.
- The analysis adds the conversation-time table and vLLM's CPU-tier traffic, which the plan named only as
  "offload counters".

## Limits

- One run per cell. The offload and gateway arms differ by 11-23% in throughput, inside the ~25% noise floor;
  read them as about the same. Both are far from no limit.
- Two failures of vLLM's offload are enough to say it is not reliable at 32 sessions in this setup, not to say
  why, or how often in general.
- One GPU, one 4-bit model, FP8 KV, offload to CPU memory with default settings; a tuned setup or a faster
  host link could do better, and NVMe was not tested.
- Closed loop, uniform synthetic sessions (see Step 4b's limits). In an open system, offload's queue inside the
  engine grows as the gateway's would once arrivals exceed what the GPU can serve, about 3.5 conversations per
  minute here.
- Routing across copies of the model, the other half of the 8-GPU Step 4 plan, is not tested.
