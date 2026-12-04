# Step 4b: past the cache limit: cap the engine, or gate the conversations?

**Why this step:** Step 4a ([results](../results/step4a/README.md)) found that on one L40S, agent traffic
runs fast while the active conversations' histories fit in the GPU's KV cache, then falls off once they
don't. With an FP8 KV cache, vLLM at 16 sessions cycled every ~8 minutes between 3-4 minutes of cache hits
(45-50 turns/min) and 4-5 minutes of thrashing (6-12 turns/min); at 32 sessions both engines served 10-12
turns/min, a third of their 8-session rate. This step tests two ways an operator could keep the fast phase:

1. **Engine cap:** limit how many requests the engine runs at once (vLLM `--max-num-seqs`, SGLang
   `--max-running-requests`). This is the setting people usually reach for when a server is overloaded.
2. **Gateway:** limit how many *conversations* are active at once, in front of the engine. A conversation
   that wants to start waits (first come, first served) until an active one finishes all its turns. Once
   admitted, it is never paused by the gateway.

**What Step 4a already says about the cause.** vLLM's preemption counter rose by 0-4 per run in every Step 4a
run, thrashing or not, so the engine was not running out of room for the requests it was running. What did
not fit was the set of all sessions' histories: 16 sessions x ~13k tokens = ~208k tokens against a 173k-token
cache. Between two turns of a session, the other sessions' turns evict its history, and its next turn has to
prefill it again. An engine cap changes how many turns run at once, not how many histories compete for the
cache, so I expect it to help little. A gateway bounds the histories that compete. Its cost is that some
conversations wait before they start; that wait is measured and reported, not hidden.

## Fixed setup (same as Step 4a)

- AWS g6e.8xlarge, 1x L40S 48 GB, us-west-2a; the same instance as Step 4a.
- Qwen3-32B in 4-bit (`RedHatAI/Qwen3-32B-quantized.w4a16`), context length 32,768.
- vLLM v0.34.0 and SGLang v0.5.23, the Step 4a images. Prefix cache on, **FP8 KV cache** (`--kv-cache-dtype
  fp8` / `fp8_e4m3`), the configuration with the most room in Step 4a. Default settings otherwise.
- Workload: the Step 4a agent sessions, unchanged (12 turns, 3,000-token shared prefix, 1,500-token tool
  results, 150 output tokens, 2 s mean pause, closed loop, mean measured context ~13k tokens).

## Arms (per engine)

| Name | Engine | Client |
|---|---|---|
| `fp8kv` | Step 4a's `cache-fp8kv` | no limit (Step 4a) |
| `fp8kv-cap` | + cap of K running requests (`--max-num-seqs K` / `--max-running-requests K`) | no limit |
| `fp8kv-gateway` | Step 4a's `cache-fp8kv` | at most K active conversations (`agentload.py --max-active K`) |

**K** is the same for both limits: the KV tokens the engine logs at start-up divided by 16,000, rounded
down: **vLLM 173,056 -> 10, SGLang 153,751 -> 9.** 16k is the mean measured context (~13k) plus room for a
turn's growth and the spread between sessions. Ten random sessions sum to ~130k tokens on average, and
~170k is about two standard deviations above that. K is fixed by this rule before any run. It is not tuned.

**Loads:** 16 and 32 sessions, both past the FP8 limit in Step 4a.

**Runs:** 30 minutes each, measured from minute 3 (27 measured minutes), because the Step 4a thrash cycle
lasts ~8 minutes and 7-minute windows gave a 2.8x spread between repeats. 2 engines x 3 arms x 2 loads =
12 runs, one each; arm order is shuffled, loads shuffled within each server start, and a fresh server for
every arm. The same seed is used at a given load for every arm and engine, so the conversations are identical.

**Noise floor:** two 30-minute runs of vLLM `fp8kv` at 16 sessions in Step 4a gave 21.9 and 24.4 turns/min
(11% apart). With one run per cell, I read differences under ~25% as no difference.

## Metrics

As in Step 4a: turns per minute (turns completed inside the window), goodput (turns/min with first token
within 2 s), time to first token (p50, p90, p99), cached fraction of prompt tokens, vLLM preemptions, GPU
power. New:

- **Admission wait** (gateway): per conversation, from wanting to start to being admitted. Reported as
  p50/p90 over conversations admitted in the window. It is *not* inside time to first token; both are shown.
- **Thrashing minutes:** minutes of the window in which the turns that started had a cached fraction below 0.5.
- Slots still waiting at the gateway at the end are reported separately from censored turns (turns in flight).

No GSM8K run: neither limit changes the model, the KV format or the decoding settings; Step 4a's FP8 KV check
stands.

## Checks before the sweep

1. Both engine argument sets start, and the logs show the cap (`max_num_seqs=10`, `max_running_requests=9`)
   and the same KV capacity as Step 4a.
2. A 4-minute gateway run (vLLM, 6 sessions, K=3) to confirm that at most K sessions run, that waits are
   recorded, and that the queue is first come, first served (Python 3.12 `asyncio.Semaphore`).

## Predictions (written before any of this runs)

1. **The engine cap doesn't fix it:** at 16 and 32 sessions, on both engines, `fp8kv-cap` serves no more than
   1.25x the turns per minute of `fp8kv`.
2. **The gateway does:** at 16 and 32 sessions, on both engines, `fp8kv-gateway` serves at least 1.4x the turns
   per minute of `fp8kv`, and at least 30 turns/min (Step 4a served 36-37 at 8 sessions).
3. **Flat past the limit:** with the gateway, turns per minute at 32 sessions are within 15% of those at 16, on
   each engine.
4. **No thrashing:** with the gateway, no more than 2 of the 27 measured minutes are thrashing minutes, on each
   engine and load. (`fp8kv` at 16 on vLLM had 10-14 in Step 4a's extra runs.)
5. **Fast turns once admitted:** with the gateway, p90 time to first token is at most 4 s at both loads (Step 4a
   at 8 sessions: 2.3-3.2 s).
6. **The cost is the wait:** median admission wait is 1-4 minutes at 16 sessions and 4-12 minutes at 32. (At
   ~36 turns/min, ~3 conversations of 12 turns finish per minute; at 32 sessions ~22 wait in line.)

## Budget

12 runs x 30 min + 6 server starts + checks: about 7 h on the running g6e.8xlarge at $4.53/h, roughly $32.

## Limits known in advance

- One run per cell; differences under ~25% are not read as real.
- One GPU, one model, FP8 KV only. The BF16 cache would have a lower K (5 and 4).
- K comes from a simple rule and was not tuned. A better K, or a gateway that admits by size, could do better.
- The gateway trades latency at the start of a conversation for speed during it. Whether that is acceptable
  depends on the product; the admission wait is reported so the trade is visible.
- Closed loop: users who wait do not leave. In an open system, the queue at the gateway would grow without
  bound if arrivals exceed what K conversations can serve.
- Synthetic sessions, default engine settings, FCFS scheduling (SGLang's `schedule_policy` is `fcfs` here).
