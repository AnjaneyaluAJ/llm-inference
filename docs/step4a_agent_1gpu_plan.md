# Step 4a: agent-style traffic on one L40S: prefix caching and an FP8 KV cache

**Why this step:** the 8-GPU Step 4 ([plan](step4_agent_kv_plan.md)) is waiting for g6e.48xlarge capacity,
which AWS had in no zone of us-east-1 or us-west-2 on 2026-12-03. A g6e.8xlarge (1x L40S) was available.
This step asks the single-GPU half of the Step 4 question, using only GPU memory:

- how much the GPU prefix cache saves on multi-turn agent traffic;
- where it stops helping, once the sessions' histories no longer fit on the GPU;
- whether storing the KV cache in FP8 (half the bytes per token) moves that point, and what it costs in
  speed and answers.

Routing does not apply to a single server; it stays in Step 4.

## Fixed setup

- **Hardware:** AWS g6e.8xlarge, 1x L40S 48 GB (46,068 MiB visible), 32 vCPU, 248 GiB RAM, us-west-2a.
- **Model:** Qwen3-32B in 4-bit, `RedHatAI/Qwen3-32B-quantized.w4a16` (19.5 GB in memory), the checkpoint
  that worked in Step 3 and the only 32B format that fits one GPU with useful room for context.
  Context length 32,768.
- **Engines:** vLLM v0.34.0 and SGLang v0.5.23, the same images as Steps 1-3. Default settings except the
  context length and the options below. TensorRT-LLM could not start this checkpoint in Step 3.
- **KV cache per token:** 64 layers x 8 KV heads x 128 x 2 (K and V) = 131,072 values: 256 KiB in BF16,
  128 KiB in FP8.

## Workload

The Step 4 agent sessions, unchanged (`bench/agentload.py`), with one server:
- turn 1: a 3,000-token shared prefix plus a 500-token task;
- turns 2-12: the previous prompt, plus the model's output, plus a 1,500-token tool result (about 23k
  tokens by turn 12);
- 150 output tokens per turn, greedy, end-of-sequence ignored; an exponential 2 s pause between turns;
- closed loop, each slot starting at a random turn with a synthetic history, so the mix of context lengths
  is near steady state from the start. The mean context of a measured turn is about 13k tokens.

**Load:** 4, 8, 16 and 32 concurrent sessions. 10-minute runs, measured from minute 3.

## Configurations (per engine)

| Name | Prefix cache | KV cache dtype | vLLM | SGLang |
|---|---|---|---|---|
| `nocache` | off | BF16 | `--no-enable-prefix-caching` | `--disable-radix-cache` |
| `cache` | on (default) | BF16 | (default) | (default) |
| `cache-fp8kv` | on | FP8 (e4m3) | `--kv-cache-dtype fp8` | `--kv-cache-dtype fp8_e4m3` |

Plus `--enable-prompt-tokens-details` (vLLM) and `--enable-cache-report` (SGLang), so the client can see
how many prompt tokens came from the cache.

**FP8 KV scales:** the checkpoint ships no calibrated KV-cache scales, so both engines store K and V in FP8
with their default scale of 1.0. Values beyond FP8's range (±448) would be clipped. This is what a user
gets by adding the one flag; calibrated scales could do better, and are out of scope.

**Scale:** 2 engines x 3 configurations x 4 loads x 2 repeats = 48 runs of 10 minutes. Engine and
configuration order is shuffled per repeat, loads shuffled within each server start.

## Where the cache should run out

Step 3 measured INT4 on one GPU at 89,600 tokens of KV room on vLLM and about 76,900 on SGLang (at an
8,192 context). Assuming the same here, and FP8 at twice that:

| | vLLM | SGLang | Sessions that fit (13k each) |
|---|---|---|---|
| BF16 KV | ~90k | ~77k | ~6-7 / ~6 |
| FP8 KV | ~180k | ~154k | ~13-14 / ~12 |

So 4 sessions fit in both, 8 only in FP8, 16 roughly at FP8's limit, and 32 in neither. Two cautions:
8 sessions need about 104k tokens, only about 15% above the BF16 estimate, so prediction 3 is a close call;
and Step 3's capacities were measured at an 8,192 context, so they may shift a little at 32,768. The
engines' logged capacities at start-up replace these estimates in the results; the predictions below stay
as written.

The shared 3,000-token prefix is used by every turn, so it stays cached even when the sessions' histories
do not fit. Even past the limit, the cache should save about a quarter of each turn's prefill.

## Metrics

Time to first token per turn (p50, p90, p99), turns per minute (turns completed inside the measured
window), goodput (turns per minute with a first
token within 2 s), output tokens/s, the fraction of prompt tokens served from the cache (client-reported,
and the engines' own counters from `/metrics`), and GPU energy per output token (power logged every
second, gross). At high load without the cache, a turn can wait minutes in the queue; turns still
running 60 s after the window ends are cancelled and reported as censored, not dropped silently.

## Checks before the sweep (smoke test)

1. Every configuration starts on both engines; the KV capacity each logs is recorded.
2. One 90-second agent run at 8 sessions per configuration, to confirm the cache is used (non-zero
   cached tokens with the cache on, zero with it off).
3. **Quality:** all 1,319 GSM8K questions, greedy, on `cache` and `cache-fp8kv` for both engines, compared
   question by question (paired McNemar test). GSM8K prompts are short, so this tests FP8 KV on short
   contexts only.
4. A timing check from the smoke runs, to confirm the budget below.

## Predictions (written before any of this runs)

Arithmetic: on one L40S this model decodes at about 37 tokens/s for one user (Step 3: 96-99% of the
19.5 GB / 746.7 GB/s limit). Prefill is compute-bound; I assume about 2,000 tokens/s. A measured turn
then needs about 6-7 s of prefill with no cache, and under 1 s when only the newest ~1.7k tokens are new.

1. **The cache works at low load:** at 4 sessions, `cache` cuts the median time to first token by at least
   3x against `nocache`, on both engines.
2. **It runs out:** at 16 and 32 sessions, `cache` serves no more than 1.5x the turns per minute of
   `nocache`, on both engines.
3. **FP8 KV moves the limit:** at 8 sessions, `cache-fp8kv` has at least 1.5x lower median time to first
   token than `cache`, on both engines.
4. **FP8 KV costs little when memory is not short:** at 4 sessions, `cache-fp8kv`'s median time to first
   token and turns per minute are within 15% of `cache`'s.
5. **Capacity:** each engine logs 1.8-2.1x the KV tokens with FP8 as with BF16.
6. **Answers:** FP8 KV is within 1 point of BF16 KV on GSM8K on each engine, and the difference is not
   significant (McNemar p > 0.05).
   *Control:* with BF16 KV, each engine scores within 1.4 points (the 95% interval of one run) of Step 3's
   result for this checkpoint on one GPU: 91.4% on vLLM, 92.2% on SGLang. That run used an 8,192 context;
   this one uses 32,768.
7. **Engines:** at each load, the two engines' best configurations are within 25% of each other on turns
   per minute.

## Budget

g6e.8xlarge on-demand at $4.53/h. Setup and smoke test about 2 h, sweep 48 x 10 min plus 12 server starts,
about 9-10 h. In all about 11-12 h, roughly $50-55.

## Limits known in advance

- One GPU, one 4-bit model: the KV room is small, so the limits arrive at low session counts. Step 4 on
  8 GPUs is the larger-scale version.
- Synthetic sessions: random-token content with fixed lengths and pauses.
- GSM8K has short prompts, so it says little about FP8 KV over 20k-token contexts.
- Default engine settings; no tuning of memory fraction, chunked prefill or scheduling.

## Smoke test findings (2026-12-03, before the sweep; predictions above unchanged)

- All six (engine, configuration) servers started. FP8 KV ran on both engines; both logged that no KV scales
  were provided and that they default to 1.0.
- KV capacity at start-up: vLLM 89,600 tokens (BF16) and 173,056 (FP8); SGLang 76,875 and 153,751.
- GSM8K (1,319 questions): vLLM 91.13% (BF16 KV) and 90.83% (FP8 KV); SGLang 91.96% and 91.36%. The BF16 KV
  control is within 0.3 points of Step 3 on both engines.
- **A vLLM streaming quirk, fixed in the client:** on some turns vLLM v0.34.0 streamed the decoded prompt
  before the output text (usage still reported 150 output tokens). The client appended it to the
  conversation, so the next prompt doubled and was rejected for exceeding 32,768 tokens. It reproduced on
  replay (session s5.0, turn 10, both vLLM configurations). `agentload.py` now strips an exact echo of the
  decoded prompt, counts it per run (`echoed_prompt_turns`), and records any other oversized output as an
  error. Timing is unaffected: the echo arrives with the first output token.
- SGLang returned one turn with no text chunks (usage said 150 tokens), the same engine behaviour as in
  Step 2. As before, it is counted as a failed turn, which ends that session.
