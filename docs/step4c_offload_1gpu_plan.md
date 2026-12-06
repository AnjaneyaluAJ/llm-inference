# Step 4c: past the cache limit on one L40S: does CPU KV offload do what the gateway did?

**Why this step:** the 8-GPU Step 4 ([plan](step4_agent_kv_plan.md)) asks two questions: whether routing has
to send a session back to the same copy of the model, and what offloading the KV cache to CPU memory adds once
the conversations no longer fit on the GPUs. On 2026-12-06 there was still no g6e.48xlarge in us-west-2c (start
refused for insufficient capacity), so this step asks the second question on the g6e.8xlarge (1x L40S) used in
Steps 4a and 4b. Routing needs at least two copies of the model and stays with Step 4.

Step 4b ([results](../results/step4b/README.md)) found that past the cache limit the problem is how many
conversations' histories compete for the GPU's KV cache: a gateway that keeps at most K conversations active
served 34-40 turns/min at 16 and 32 sessions, against 10-28 with no limit, at the cost of a 2-7 minute wait
before a conversation starts. CPU offload attacks the same problem differently: a history evicted from the GPU
is kept in CPU memory and copied back over PCIe at its next turn instead of being prefilled again. No
conversation is turned away; the engine queues the requests it has no room to run.

## Fixed setup (same as Step 4b)

- AWS g6e.8xlarge, 1x L40S 48 GB, 32 vCPU, 248 GiB RAM, us-west-2a; the same instance as Steps 4a-4b.
- Qwen3-32B in 4-bit (`RedHatAI/Qwen3-32B-quantized.w4a16`), context length 32,768.
- vLLM v0.34.0 and SGLang v0.5.23, the same images. Prefix cache on, FP8 KV cache. Default settings otherwise.
- Workload: the Step 4a/4b agent sessions, unchanged (12 turns, 3,000-token shared prefix, 1,500-token tool
  results, 150 output tokens, 2 s mean pause, closed loop, mean measured context ~13k tokens).

## Arms (per engine)

| Name | Engine | Client |
|---|---|---|
| `fp8kv` | Step 4b's `fp8kv` | no limit |
| `fp8kv-cpu` | + CPU KV offload, 100 GiB | no limit |
| `fp8kv-gateway` | Step 4b's `fp8kv` | at most K active conversations (K = 10 vLLM, 9 SGLang, as in 4b) |

**Offload options** (confirmed in the images on 2026-12-06):
- vLLM: `--kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both",
  "kv_connector_extra_config":{"cpu_bytes_to_use":107374182400}}'` (the native CPU offloading connector).
- SGLang: `--enable-hierarchical-cache --hicache-size 100` (HiCache, host pool of 100 GB). Other HiCache
  options at their defaults.
- Size: 100 GiB holds about 800k tokens in FP8 (128 KiB per token). 32 sessions need about 32 x 13k = 420k
  tokens on average, at most 32 x 23k = 740k, so the CPU tier holds every session's history. The Step 4 plan's
  150 GiB per replica does not fit beside the rest in 248 GiB with room to spare.

The no-limit and gateway arms repeat Step 4b's cells on a new day. They are the same-day baseline for the
offload arm, and their difference from Step 4b shows the run-to-run noise.

**Loads:** 16 and 32 sessions. **Runs:** 30 minutes each, measured from minute 3, as in Step 4b. 2 engines x 3
arms x 2 loads = 12 runs, one each; arm order shuffled, loads shuffled within each server start, a fresh server
for every arm, and the same seeds as each other at a given load (new seeds vs Step 4b: repeat number 2).
Differences under ~25% are read as no difference.

## Metrics

As in Step 4b: turns per minute, goodput (first token within 2 s), time to first token p50/p90/p99, cached
fraction of prompt tokens as the engine reports it in usage, thrashing minutes (cached fraction below 0.5),
admission wait (gateway), minutes per conversation (Little's law), vLLM preemptions, GPU energy per output
token. New: the engines' offload counters from `/metrics` where they exist (scraped at the start and end of
the window), and host memory used.

Whether an engine counts a prompt loaded back from the CPU tier as cached in usage is checked before the
sweep (below). If it does not, the cached fraction and thrashing minutes of the offload arm are reported as
GPU-only, and time to first token is the measure of whether the history came back.

## Checks before the sweep

1. Both engines start with FP8 KV and offload, and their logs show the CPU pool. If an engine's offload
   cannot start with an FP8 KV cache, its offload arm is dropped and reported, not replaced with BF16.
2. **Offload correctness and speed** (`bench/offload_check.py`, 10 prompts of 16k tokens): each sent cold, then
   again after 14 other 16k prompts (224k tokens, more than either engine's GPU KV room) have pushed it out of
   GPU memory, then once more. Records time to first token, the cached tokens reported in usage, and the first
   64 greedy tokens of each, compared with the cold run. Exact equality is not guaranteed (batching changes the
   arithmetic slightly), so equality is reported as an observation; a large mismatch stops the sweep.
3. A 90-second smoke run at 8 sessions with offload, on each engine.

No GSM8K run: GSM8K prompts are about 1k tokens and would never leave the GPU, so they cannot test the CPU
tier; check 2 does.

## Predictions (written before any of this runs)

Arithmetic: on this GPU, without a cache, prefill ran at about 1,700 tokens/s (Step 4a), so re-reading a 13k
history costs about 8 s. Copying it back from CPU memory is 13k x 128 KiB = 1.7 GB, about 0.1-0.4 s at 5-25
GB/s over PCIe Gen4. So an evicted history should come back about 20x faster than it is recomputed. But the
GPU can still run only as many long requests at once as fit in its KV room (about 173k tokens, 10-13
histories), so at 32 sessions most requests wait inside the engine; the wait moves from before the
conversation (gateway) to before each turn.

1. **Offload recovers the throughput:** at 16 and 32 sessions, on both engines, `fp8kv-cpu` serves at least
   1.4x the turns per minute of `fp8kv`.
2. **About as much as the gateway:** at 16 and 32 sessions, on both engines, `fp8kv-cpu` serves at least 0.75x
   the turns per minute of `fp8kv-gateway`.
3. **The wait moves into each turn:** at 16 and 32 sessions, on both engines, `fp8kv-cpu`'s median time to first
   token is at least 3x `fp8kv-gateway`'s (whose median excludes the admission wait).
4. **A history comes back much faster than it is recomputed:** in the offload check, median time to first token
   after eviction is at most 0.25x the cold time to first token, on both engines.
5. **Energy:** at 32 sessions, `fp8kv-cpu` uses at most half the GPU energy per output token of `fp8kv`.
6. **Repeat of Step 4b:** `fp8kv` and `fp8kv-gateway` at 32 sessions are within 25% of Step 4b's turns per
   minute on each engine. (Not predicted at 16, where the no-limit arm cycles between hitting and thrashing.)

## Budget

12 runs x 30 min + 6 server starts (SGLang takes ~6 min) + checks (~45 min): about 7.5 h on the running
g6e.8xlarge at $4.53/h, roughly $35.

## Limits known in advance

- One run per cell; one GPU and one 4-bit model; FP8 KV only; offload to CPU memory only (no NVMe).
- Default offload settings (vLLM's block size and eviction, SGLang's write policy and IO backend); a
  tuned setup could do better.
- Closed loop, synthetic sessions of identical shape (see Step 4b's limits).
- Routing across copies of the model, the other half of Step 4, is not tested.
