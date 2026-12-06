# Step 4b results: past the cache limit, cap the engine or gate the conversations?

Plan and predictions, written before the run: [docs/step4b_cliff_plan.md](../../docs/step4b_cliff_plan.md)
(committed 2026-12-04 16:47:06 UTC; the check's first GPU sample is at 16:47:23). Every number below comes from
[summary.csv](summary.csv), [minutes.csv](minutes.csv) and the output of
`python bench/step4b_analyze.py --root results/step4b`. Raw data: archive sha256 `4d222a7a...b88abbff`,
matching the instance's copy.

**Setup:**
- Qwen3-32B in 4-bit (`RedHatAI/Qwen3-32B-quantized.w4a16`) on one NVIDIA L40S 48 GB (AWS g6e.8xlarge,
  us-west-2a), the Step 4a instance, 2026-12-04 16:47 to 23:44 UTC.
- vLLM v0.34.0 and SGLang v0.5.23, prefix cache on, FP8 KV cache, default settings otherwise.
- The Step 4a agent sessions, unchanged: a 3,000-token shared prefix, 12 turns each adding a 150-token reply
  and a 1,500-token tool result, a 2 s mean pause. The measured turns averaged 13.0k-13.5k prompt tokens in
  every cell.
- Three arms per engine. `fp8kv`: no limit, as in Step 4a. `fp8kv-cap`: the engine runs at most K requests
  at once (`--max-num-seqs 10`, `--max-running-requests 9`). `fp8kv-gateway`: the load generator lets at
  most K conversations be active; a new one waits, first come first served, until an active one has
  finished all 12 turns. K = KV tokens / 16,000, fixed before the run: 10 on vLLM, 9 on SGLang.
- 16 and 32 concurrent sessions, closed loop, both past the FP8 limit in Step 4a. 30-minute runs measured
  from minute 3 (27 minutes). One run per cell, 12 runs, 7,834 measured turns. With one run per cell,
  differences under ~25% are read as no difference (Step 4a's two 30-minute repeats were 11% apart).

## Results

| Engine | Arm | Sessions | Turns/min | Goodput* | TTFT p50 | TTFT p90 | TTFT p99 | Cached | Thrashing minutes | Admission wait p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|
| vLLM | no limit | 16 | 27.9 | 8.0 | 4.0 s | 19.1 s | 30.4 s | 0.74 | 5 of 27 | - |
| vLLM | engine cap 10 | 16 | 30.3 | 0.0 | 8.1 s | 23.5 s | 45.1 s | 0.79 | 3 | - |
| vLLM | gateway 10 | 16 | **40.4** | **23.5** | **1.8 s** | **3.8 s** | 5.5 s | 0.88 | **0** | 1.7 / 2.2 min |
| vLLM | no limit | 32 | 11.9 | 0.0 | 88 s | 120 s | 129 s | 0.24 | 26 | - |
| vLLM | engine cap 10 | 32 | 11.4 | 0.0 | 122 s | 145 s | 155 s | 0.24 | 26 | - |
| vLLM | gateway 10 | 32 | **37.8** | **24.2** | **1.5 s** | **3.8 s** | 10.0 s | 0.87 | **0** | 6.2 / 6.8 min |
| SGLang | no limit | 16 | 20.7 | 0.8 | 19.4 s | 55.5 s | 87.0 s | 0.64 | 12 | - |
| SGLang | engine cap 9 | 16 | 19.9 | 0.0 | 27.1 s | 55.8 s | 73.9 s | 0.66 | 5 | - |
| SGLang | gateway 9 | 16 | **37.8** | **16.6** | **2.2 s** | **4.3 s** | 6.5 s | 0.89 | **0** | 2.2 / 2.6 min |
| SGLang | no limit | 32 | 10.1 | 0.0 | 140 s | 181 s | 229 s | 0.24 | 21 | - |
| SGLang | engine cap 9 | 32 | 10.9 | 0.0 | 148 s | 187 s | 205 s | 0.26 | 26 | - |
| SGLang | gateway 9 | 32 | **34.3** | **16.0** | **2.1 s** | **4.3 s** | 20.2 s | 0.87 | **0** | 6.7 / 7.9 min |

\*Goodput: turns per minute whose first token came within 2 s. Time to first token (TTFT) is measured from
when the turn is sent; for the gateway it does not include the admission wait, which is shown separately
(a conversation waits once, before its first turn). "Cached": fraction of prompt tokens served from the
prefix cache. A thrashing minute is a measured minute whose started turns had a cached fraction below 0.5.

**Energy (GPU joules per output token, gross):** no limit 4.7 / 11.6 (vLLM, 16 / 32 sessions) and 6.4 / 13.4
(SGLang); engine cap 4.2 / 11.9 and 6.6 / 12.3; gateway 3.0 / 3.2 and 3.2 / 3.5. Mean power was 300-345 W in
every run; the gateway spends it on decode instead of re-reading evicted histories.

**vLLM preemptions** in the measured window: 0-2 in every run, so in no arm did the engine run out of room
for the requests it was running.

### Minute by minute

Turns started / cached fraction in each of the 27 measured minutes:

```
vLLM, 16, no limit:   13/.30 11/.30 19/.67 22/.62 12/.48 53/.86 42/.86 26/.63 11/.36 22/.74 24/.58 12/.37 33/.83 47/.85
                      31/.77 17/.50 13/.55 45/.79 16/.69 47/.86 44/.85 30/.79 45/.85 22/.66 23/.65 33/.79 38/.84
vLLM, 16, cap 10:     22/.68 34/.86 34/.83 44/.86 38/.84 29/.63  9/.47 27/.86 33/.82 47/.86 41/.85 23/.67 13/.32  9/.54
                      37/.86 43/.87 43/.86 40/.85 20/.50 10/.58 41/.87 45/.87 42/.87 30/.76 14/.26 12/.70 39/.88
vLLM, 32, gateway 10: 21/.81 14/.51 19/.83 33/.84 38/.89 43/.87 44/.87 40/.89 38/.87 39/.88 40/.89 46/.86 38/.88 39/.89
                      44/.86 39/.88 39/.89 41/.86 39/.88 40/.89 40/.86 40/.88 40/.89 48/.86 37/.88 40/.89 39/.86
```

Without a gateway, at 16 sessions the cache still swings between hitting (45-53 turns, 0.85 cached) and
thrashing (11-13 turns, 0.30), as in Step 4a. With the cap the swings remain. With the gateway, even at 32
sessions, every minute after the first three serves 33-48 turns with 0.84-0.89 cached; the lowest minute
(14 turns, 0.51 cached) is the second one, while the gateway's first admissions replaced the synthetic
mid-conversation starts.

### Conversation time, waiting included

The gateway moves waiting from inside a conversation to before it. Over a whole conversation, the waiting
user still finishes sooner. In a closed loop, Little's law gives the mean time a slot spends on one
conversation (waiting plus 12 turns) as sessions / conversations finished per minute, with conversations
per minute = turns per minute / 12:

| Engine | Sessions | No limit | Engine cap | Gateway (of which waiting, median) |
|---|---|---|---|---|
| vLLM | 16 | 6.9 min | 6.3 min | 4.8 min (1.7) |
| vLLM | 32 | 32.3 min | 33.6 min | 10.2 min (6.2) |
| SGLang | 16 | 9.3 min | 9.7 min | 5.1 min (2.2) |
| SGLang | 32 | 37.8 min | 35.1 min | 11.2 min (6.7) |

At 32 sessions, a conversation took about 32-38 minutes without a gateway, each of its 12 turns waiting a median of
1.5-2.3 minutes for a first token. With the gateway it took 10-11 minutes: about 6-7 minutes in line, then 12 turns
with a median first token under 2.2 s.

### KV cache room at start-up (tokens)

| Engine | No limit / gateway | Engine cap |
|---|---|---|
| vLLM | 173,056 | 184,320 |
| SGLang | 153,751 | 154,111 |

The logs confirm the caps (`max_num_seqs` 10, `max_running_requests` 9; SGLang's default is 2,402). With the
cap, vLLM reserved less memory for activations and gave the KV cache 6.5% more room. It did not help.

## Predictions vs results

| # | Prediction | Result | Verdict |
|---|---|---|---|
| 1 | Engine cap ≤ 1.25x the turns/min of no limit, 16 and 32 sessions, both engines | 1.09x, 0.96x (vLLM); 0.96x, 1.08x (SGLang) | **held** |
| 2 | Gateway ≥ 1.4x no limit and ≥ 30 turns/min, 16 and 32 sessions, both engines | 1.45x, 3.18x (vLLM); 1.83x, 3.38x (SGLang); 34.3-40.4 turns/min | **held** (vLLM at 16 by a small margin) |
| 3 | Gateway: 32 sessions within 15% of 16, each engine | 0.94 (vLLM), 0.91 (SGLang) | **held** |
| 4 | Gateway: ≤ 2 of 27 minutes thrashing, each engine and load | 0 in all four | **held** |
| 5 | Gateway: p90 time to first token ≤ 4 s, both loads | vLLM 3.8 s, 3.8 s; SGLang 4.3 s, 4.3 s | **partly wrong**: SGLang missed |
| 6 | Median admission wait 1-4 min at 16 sessions, 4-12 min at 32 | 1.7, 2.2 min; 6.2, 6.7 min | **held** |

Five of six held. On prediction 2, vLLM at 16 sessions cleared 1.4x by 0.05: its no-limit run this time
served 27.9 turns/min, against 21.9 and 24.4 in Step 4a's two 30-minute runs of the same cell (the run caught
more good phases: 5 thrashing minutes, against 10-14). Against those, the gateway's 40.4 is 1.66-1.84x.

**Why prediction 5 missed on SGLang.** The bound came from Step 4a at 8 sessions with FP8 KV, where SGLang's p90
was 3.1-3.2 s (vLLM 2.3-2.6 s). With 9 active conversations its p90 was 4.3 s at both loads: one more
conversation than in Step 4a, in a cache that is 11% smaller than vLLM's. The 4.3 s is the same at 16 and 32
sessions, so it is set by K, not by the load. SGLang's median,
2.1-2.2 s, is close to vLLM's 1.5-1.8 s.

## What this shows

- **Past the cache limit, the problem is how many histories compete for the cache, not how many requests run.**
  A cap on running requests left turns per minute within 10% of no limit at both loads, on both engines, and
  made the median wait for a first token longer (vLLM at 16: 4.0 s to 8.1 s). Preemptions were near zero
  either way.
- **Limiting active conversations to what the cache holds keeps the fast phase.** With K set from the KV room
  (KV tokens / 16k), both engines served 34-40 turns per minute at 16 and 32 sessions, about their best
  Step 4a rate at 8 sessions, with 0.87-0.89 of prompt tokens cached and no thrashing minute. Doubling the
  sessions from 16 to 32 cost 6-9% of throughput, against 57-51% without the gateway.
- **The cost is a wait before the conversation starts, and it is smaller than the wait it removes.** Median
  admission waits were 1.7-2.2 minutes at 16 sessions and 6.2-6.7 at 32. Without the gateway, at 32 sessions
  every turn waited 1.5-2.3 minutes (median) for its first token, so a conversation took 32-38 minutes; with the
  gateway, 10-11.
- **Energy per token fell 3.5-4x at 32 sessions** (11.6-13.4 J to 3.2-3.5 J), because the GPU stopped
  re-reading evicted histories.

## Errors and engine quirks

- 40 of 7,874 turns failed (0.5%), all "no text chunks received (usage said 150 tokens)": the stream reported
  150 output tokens but delivered no text. Spread across arms (0-8 per run); left out of turns per minute.
- vLLM echoed the prompt in 59 streams; the client strips the echo, as in Step 4a.
- 72 turns were still in flight at the end of the window (censored), all in the no-limit and cap runs at 32
  sessions, where a turn took minutes. They are not counted, which slightly flatters those arms' latencies.
- 8 measured minutes had no turns started at all, all at 32 sessions without the gateway (5 in SGLang's
  no-limit run). They are not counted as thrashing minutes, which slightly flatters those arms on that measure.

## Deviations from the plan

None in the runs: 12 cells, one each, shuffled as planned, K as fixed in the plan. The gateway check (vLLM,
6 sessions, K=3, 4 minutes) passed: at most 3 sessions active, waits recorded; data in [gatecheck/](gatecheck/).
The analysis adds the conversation-time table (Little's law), which the plan did not name.

## Limits

- One run per cell; the gateway's margins (1.45-3.38x) are larger than the ~25% noise floor except vLLM at
  16 sessions against this run's no-limit baseline.
- One GPU, one 4-bit model, FP8 KV only; K from a simple rule, not tuned.
- Closed loop: users who wait never leave, and arrivals cannot exceed service. In an open system the queue
  at the gateway grows without bound once arrivals exceed what K conversations can serve, about 3
  conversations per minute here.
- Uniform synthetic sessions, all the same length. A real gateway would need to admit by expected size, and
  conversations whose length is unknown make K harder to choose.
- The gateway was in the load generator, not a separate proxy. A real one adds a hop and has to know when a
  conversation ends.
