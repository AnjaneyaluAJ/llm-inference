# Step 4a results: agent-style traffic on one L40S, prefix cache and FP8 KV cache

Plan and predictions, written before the run: [docs/step4a_agent_1gpu_plan.md](../../docs/step4a_agent_1gpu_plan.md)
(committed 2026-12-03 09:36 UTC; the smoke test's first GPU sample is at 09:39:50).
Every number below comes from [summary.csv](summary.csv) and the output of
`python bench/step4a_analyze.py --root results/step4a`.

**Setup:**
- Qwen3-32B in 4-bit (`RedHatAI/Qwen3-32B-quantized.w4a16`, the Step 3 checkpoint) on one NVIDIA L40S 48 GB
  (AWS g6e.8xlarge, us-west-2a), 2026-12-03 09:39 to 2026-12-04 01:06 UTC. No g6e.48xlarge was available
  for the 8-GPU Step 4, so this asks its single-GPU half.
- vLLM v0.34.0 and SGLang v0.5.23, default settings, context length 32,768.
- Three configurations: prefix cache off (`nocache`), on (`cache`), and on with the KV cache stored in FP8
  (`cache-fp8kv`, default scale 1.0: the checkpoint has no KV scales).
- Agent sessions (`bench/agentload.py`): a 3,000-token shared prefix and a 500-token task, then 11 more turns
  each adding the model's 150-token reply and a 1,500-token tool result, up to about 23k tokens. A 2 s mean
  pause between turns. The measured turns averaged 12.4k-14.9k prompt tokens in every cell.
- 4, 8, 16 and 32 concurrent sessions, closed loop; 10-minute runs measured from minute 3; 2 repeats in
  shuffled order. 48 runs, 4,826 measured turns. Numbers are medians of the 2 repeats unless both are shown.
- Quality: all 1,319 GSM8K questions with BF16 and FP8 KV on each engine.

## Results

### Turns per minute

| Engine | Config | 4 sessions | 8 sessions | 16 sessions | 32 sessions |
|---|---|---|---|---|---|
| vLLM | nocache | 7.7 | 8.2 | 7.6 | 8.0 |
| vLLM | cache | 22.4 | 22.7 | 9.1 | 10.1 |
| vLLM | cache-fp8kv | 25.1 | **36.9** | 27.0 / 9.7* | 11.9 |
| SGLang | nocache | 7.1 | 8.4 | 7.4 | 8.1 |
| SGLang | cache | 22.4 | 19.4 | 9.0 | 9.8 |
| SGLang | cache-fp8kv | 24.6 | **35.9** | 20.0 | 10.0 |

\*The two repeats; see [Near the limit, the cache is unstable](#near-the-limit-the-cache-is-unstable).

### Median time to first token (seconds)

| Engine | Config | 4 sessions | 8 sessions | 16 sessions | 32 sessions |
|---|---|---|---|---|---|
| vLLM | nocache | 12.4 | 20.4 | 90 | 201 |
| vLLM | cache | **0.99** | 1.83 | 68 | 148 |
| vLLM | cache-fp8kv | 0.94 | 1.27 | 3.3 / 32* | 91 |
| SGLang | nocache | 14.2 | 37.0 | 107 | 213 |
| SGLang | cache | **0.95** | 6.65 | 91 | 164 |
| SGLang | cache-fp8kv | 0.97 | 1.73 | 22.5 | 127 |

p90 and p99 are in [summary.csv](summary.csv). At 16 and 32 sessions every configuration is overloaded and
turns wait minutes in the queue.

### Goodput: turns per minute whose first token came within 2 s

| Engine | Config | 4 sessions | 8 sessions | 16 sessions | 32 sessions |
|---|---|---|---|---|---|
| vLLM | nocache | 0.1 | 0 | 0 | 0 |
| vLLM | cache | 20.9 | 12.7 | 0 | 0 |
| vLLM | cache-fp8kv | 23.7 | **29.6** | 4.3 | 0 |
| SGLang | nocache | 0.3 | 0 | 0 | 0 |
| SGLang | cache | 20.8 | 3.4 | 0 | 0 |
| SGLang | cache-fp8kv | 22.2 | **20.7** | 0.5 | 0 |

### Fraction of prompt tokens served from the cache

| Engine | Config | 4 sessions | 8 sessions | 16 sessions | 32 sessions |
|---|---|---|---|---|---|
| vLLM | cache | 0.88 | 0.78 | 0.21 | 0.23 |
| vLLM | cache-fp8kv | 0.88 | 0.88 | 0.73 / 0.26* | 0.23 |
| SGLang | cache | 0.88 | 0.67 | 0.22 | 0.23 |
| SGLang | cache-fp8kv | 0.88 | 0.88 | 0.65 | 0.24 |

0.88 is the ceiling: each turn adds about 1.7k new tokens to a ~13k-token history. Past the limit the
fraction settles near 0.22, which is about what the 3,000-token shared prefix alone gives: it is used by
every turn, so it stays cached when the histories do not.

### GPU energy per output token (joules, gross)

| Engine | Config | 4 sessions | 8 sessions | 16 sessions | 32 sessions |
|---|---|---|---|---|---|
| vLLM | nocache | 16.7 | 16.2 | 17.6 | 16.7 |
| vLLM | cache | 4.7 | 5.3 | 14.6 | 13.3 |
| vLLM | cache-fp8kv | 4.3 | 3.2 | 9.5 | 11.7 |
| SGLang | nocache | 17.9 | 15.5 | 17.5 | 16.1 |
| SGLang | cache | 4.6 | 6.3 | 14.5 | 13.5 |
| SGLang | cache-fp8kv | 4.4 | 3.3 | 6.6 | 13.7 |

### KV cache room (tokens, from each engine's start-up log)

| Engine | BF16 KV | FP8 KV | Ratio |
|---|---|---|---|
| vLLM | 89,600 | 173,056 | 1.93x |
| SGLang | 76,875 | 153,751 | 2.00x |

### Quality: GSM8K (1,319 questions, greedy)

| Engine | BF16 KV | FP8 KV | Difference | Fixed / broke | McNemar p |
|---|---|---|---|---|---|
| vLLM | 91.13% | 90.83% | -0.30 | 32 / 36 | 0.72 |
| SGLang | 91.96% | 91.36% | -0.61 | 31 / 39 | 0.40 |

**Control:** with BF16 KV both engines are within 0.3 points of Step 3's score for this checkpoint on one GPU
(91.4% vLLM, 92.2% SGLang), inside the planned 1.4-point bar.

### Near the limit, the cache is unstable

At 16 sessions with FP8 KV the sessions need about 210k tokens against 173k of room on vLLM. The two
repeats disagree by 2.8x (27.0 against 9.7 turns per minute). Minute by minute, the cache flips between two
states: most of each history cached (about 0.8 of prompt tokens) and thrashing (about 0.2), and stays in
one for several minutes.

| Minute | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| vLLM FP8, repeat 1: turns started / cached | 16 / 0.22 | 30 / 0.72 | 20 / 0.77 | 23 / 0.60 | 12 / 0.33 | 9 / 0.30 | 35 / 0.86 | 40 / 0.80 | 44 / 0.86 | 25 / 0.71 |
| vLLM FP8, repeat 2 | 15 / 0.27 | 46 / 0.87 | 16 / 0.37 | 10 / 0.19 | 8 / 0.18 | 9 / 0.18 | 10 / 0.19 | 7 / 0.21 | 9 / 0.21 | 15 / 0.58 |

The measured window is minutes 4-10. Repeat 1 spent most of it in the good state, repeat 2 in the bad one.
SGLang with FP8 at 16 sessions oscillated the same way but more often, so its repeats agree (21.4 and
18.6). A plausible mechanism: once one long history is evicted, its next turn needs a full prefill, which
delays everyone else's turns, during which more histories age out. Two 7-minute windows cannot give a
reliable average here; that would need longer runs or more repeats.

Away from the limit the repeats agree: the median difference in turns per minute between repeats is 3.1%.

## Predictions vs results

| # | Prediction | Result | Verdict |
|---|---|---|---|
| 1 | At 4 sessions, the cache cuts median time to first token by ≥3x against no cache, both engines | 12.5x (vLLM), 14.9x (SGLang) | **held** (the bar was loose) |
| 2 | At 16 and 32 sessions, the cache serves ≤1.5x the turns/min of no cache | 1.20-1.26x | **held** |
| 3 | At 8 sessions, FP8 KV cuts median time to first token by ≥1.5x against BF16 KV, both engines | SGLang 3.84x; vLLM 1.45x (repeats 1.57x and 1.34x) | **partly wrong**: vLLM missed |
| 4 | At 4 sessions, FP8 KV within 15% of BF16 KV on median time to first token and turns/min | TTFT 0.95x / 1.02x; turns/min 1.12x / 1.10x | **held** |
| 5 | FP8 gives 1.8-2.1x the KV tokens | 1.93x, 2.00x | **held** |
| 6 | FP8 KV within 1 point on GSM8K, not significant; BF16 KV control within 1.4 points of Step 3 | -0.30 (p 0.72), -0.61 (p 0.40); control within 0.3 | **held** |
| 7 | Each load: the engines' best configurations within 25% on turns/min | 1.02x, 1.03x, 1.09x, 1.19x | **held** |

Six of seven held. Several bars were loose: prediction 1 asked for 3x and got 12-15x. The arithmetic behind
it was about right (without the cache the GPU got through about 1,700 prompt tokens/s, decode included, against an
assumed 2,000 for prefill alone), but at 4
sessions each uncached turn also queued behind the others' prefills, doubling the wait.

**Why prediction 3 missed on vLLM.** The plan expected 8 sessions (about 104k tokens) not to fit in vLLM's
89.6k BF16 room. But only active sessions compete: between turns a session's blocks are evictable, not
gone, and vLLM still served 78% of prompt tokens from the BF16 cache at 8 sessions, against SGLang's 67%
in 76.9k. So vLLM's BF16 baseline was better than assumed, and FP8's gain on median time to first token was
smaller (1.83 s to 1.27 s). FP8 still did more on what users feel at that load: turns per minute 22.7 to
36.9 (1.6x) and goodput 12.7 to 29.6 (2.3x).

## What this shows

- **On multi-turn agent traffic, the prefix cache is the difference between usable and not.** At 4
  sessions, the median wait for a first token drops from 12-14 s to under 1 s, the GPU serves about 3x the
  turns, and energy per output token falls 3.5-3.9x.
- **It stops helping abruptly.** Once the sessions' histories exceed the cache (16 sessions in BF16), the
  cache keeps only the shared prefix and throughput falls to about 1.2x no cache.
- **An FP8 KV cache moves that limit for almost nothing.** It doubles the room, which at 8 sessions turns
  22.7 turns/min into 36.9 (vLLM) and 19.4 into 35.9 (SGLang). On GSM8K it cost 0.3-0.6 points, not
  distinguishable from noise, and it was not slower when memory was not short.
- **Near the limit, expect instability rather than a gentle slope.** Planning capacity at the edge of the
  cache is risky: the same load gave 27 or 9.7 turns per minute depending on the run.
- **The engines were close.** Their best configurations were within 2-19% at every load.

## Errors and engine quirks

- **41 failed turns of 4,867 (0.8%)**, all "no text chunks": the stream ended with usage reporting 150
  output tokens but no text. 20 were on SGLang and 21 on vLLM; 32 of them came from the 4-session runs of repeat 2 (up
  to 10 in one run). The cause is not confirmed. One possibility: with end-of-sequence ignored, the model
  emitted only special tokens, which the engines strip from the text. A failed turn ends its session, as in
  Steps 2-3.
- **vLLM echoed the prompt on 22 turns.** The stream carried the decoded prompt before the output (usage
  still said 150 tokens). Found in the smoke test, where it made the next prompt exceed the context length;
  `agentload.py` now strips an exact echo and counts it. Timing is unaffected. It never happened on SGLang.
- **348 turns censored** at the end of runs (still running 60 s after the window), 346 of them at 16 and 32
  sessions, where turns queue for minutes. They are reported, not counted as completed.

## Deviations from the plan

- The client fix for the vLLM echo (above), made after the smoke test and before the sweep, committed as
  `1efc06a`.
- The plan's run was budgeted at 11-12 h. The sweep took 9 h 16 min. The instance was also idle for about
  5 hours between the smoke test and the sweep (a lost SSH connection).
- At 16 sessions with FP8 KV, both repeats are shown instead of a median, because they differ by 2.8x.

## Limits

- One GPU and one 4-bit model, so the cache limit arrives at a small number of sessions. The 8-GPU
  [Step 4](../../docs/step4_agent_kv_plan.md), with routing across replicas, is still to run.
- Synthetic sessions: random-token text, fixed lengths and pauses, greedy decoding with end-of-sequence
  ignored. Real agents vary more, and their outputs are not repetitive filler.
- GSM8K prompts are short (about 1k tokens with 8 examples), so the FP8 KV quality check does not cover
  20k-token contexts, where errors in stored keys and values could matter more.
- Two 7-minute windows per cell. Fine where the system is stable (3.1% median spread), not enough at the
  cache limit.
- Default engine settings; no tuning of memory fraction, chunked prefill or eviction policy.

## Extra runs after the results (not in the plan)

Added on 2026-12-04, after the results above, because the two repeats of vLLM with FP8 KV at 16 sessions
differ 2.8x. Two more runs of that one cell, each 30 minutes long (measured from minute 3), with new
seeds and a fresh server per run, otherwise identical. Command:
`python bench/agent_compare.py --args configs/step4a_engine_args.json --only vllm:cache-fp8kv --loads 16
--duration 1800 --reps 2 --first-rep 3 --out /data/results/step4a_extra`.
The question is descriptive: over a longer window, how much time does the cache spend in each state, and
what is the average? No prediction was registered for it, and the tables above are not changed.

### Result of the extra runs

Raw data in [extra/](extra/) (archive sha256 `696f26ab...80014960`, checksums matched).

| Run | Turns per minute | Median / p90 time to first token | Cached fraction | Failed turns | vLLM echoes stripped |
|---|---|---|---|---|---|
| Extra 1 (27 measured minutes) | 21.9 | 2.3 s / 32.4 s | 0.64 | 4 | 5 |
| Extra 2 (27 measured minutes) | 24.4 | 3.4 s / 32.1 s | 0.69 | 7 | 6 |

Minute by minute (turns started / fraction of prompt tokens cached), the cache cycles rather than settling:
about 3-4 minutes in the good state (45-50 turns started per minute, 0.81-0.88 cached), then about 4-5
minutes thrashing (6-12 turns, 0.16-0.25 cached), then back. Of the 27 measured minutes, extra 1 spent 11
in the good state (cached ≥ 0.6) and 14 thrashing (≤ 0.35); extra 2 spent 13 and 10.

```
extra 1: 16/.22 31/.86 14/.32 12/.21 8/.18 9/.22 9/.20 12/.41 48/.87 45/.87 45/.81 13/.20 6/.18 9/.20 9/.24
         19/.76 47/.86 46/.85 29/.74 16/.36 8/.21 10/.18 8/.20 10/.21 22/.76 49/.86 44/.87 36/.77 10/.26 11/.20
extra 2: 16/.24 29/.81 47/.87 30/.62 6/.19 12/.23 20/.74 31/.81 48/.87 47/.87 23/.54 9/.20 8/.19 9/.36 48/.88
         48/.87 48/.86 27/.46 3/.21 10/.19 6/.27 31/.86 50/.86 45/.81 31/.62 5/.20 8/.16 9/.25 19/.60 27/.88
```

So the 2.8x gap between the two 7-minute repeats was the phase of this cycle each window happened to
catch. Over 27 minutes the average is 22-24 turns per minute: about 2.5x BF16 KV with the cache at the same
load (9.1) and 3x no cache (7.6), but with half of all minutes spent thrashing and a p90 time to first
token above 30 s. The main tables keep the planned 7-minute results.
