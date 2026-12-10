# Ergo on one 8x H100 machine vs Amazon Bedrock

**Question:** Amazon released Ergo-1.0 (2026-12-01), a 1.1T-parameter mixture-of-experts model (55B active) with
open weights. Can it be self-hosted on one 8x H100 80GB machine, and how does that compare with calling it on
Amazon Bedrock on speed, cost and answers? Alongside, check the specific claims Amazon makes that can be
tested from outside.

## Fixed setup

- **Machine:** AWS p5.48xlarge, spot, us-east-2b: 8x H100 80GB SXM with NVLink, 192 vCPUs, 2 TB RAM, 27 TB
  local NVMe. The only machine available; the recipes below are written for H200 or Blackwell.
- **Model:** `Amazon-FMR/Ergo`, the MXFP4 checkpoint, 626.1 GB of weights (583 GiB). Its config: 64 layers,
  64 query heads and 8 KV heads of 128, 48 local attention layers with a 512-token window and 16 global
  layers (every 4th), 256 routed experts (8 per token) and 1 shared, 1M-token context.
- **Engine:** vLLM, Docker image `vllm/vllm-openai:amazon-fmr-ergo` (no released vLLM supports Ergo yet; the
  digest is recorded). vLLM's recipe runs this checkpoint on H200 with the Marlin MoE kernel; H100 is not
  listed. SGLang's MXFP4 and MXFP8 kernels need Blackwell or newer (its documentation), so SGLang only gets a
  start attempt (prediction 4).
- **Bedrock:** `us.amazon.ergo-1.0` (US geo inference profile, served from us-east-2), Converse API with
  streaming. US prices: $1.10 per million input tokens, $3.30 per million output, $0.033 per million cached
  input.
- **Same requests on both sides:** the same prompts, the model card's sampling (temperature 1.0, top_p 0.99),
  the same max_tokens. Bedrock's `reasoning_effort` is left at its default except in prediction 12.

## Phase 1: does it fit?

Weights split 8 ways (tensor parallel 8 with expert parallel) are about 74 GiB per GPU, of 79.6 GiB. A
token of KV cache in the 16 global layers is 16 x 2 x 8 x 128 x 2 bytes = 64 KiB in BF16 (32 KiB in FP8),
plus a fixed 512-token window per request in the 48 local layers. vLLM is started in this order, each step
adding one change only if the previous one fails, and every outcome is recorded (error, memory per GPU, KV
tokens, max context):

1. The recipe's flags without the speculative-decoding draft model (`--enable-expert-parallel
   --tensor-parallel-size 8 --moe-backend marlin --reasoning-parser ergo --tool-call-parser ergo`),
   `--max-model-len 131072`, default memory settings.
2. `--gpu-memory-utilization 0.97`.
3. `--kv-cache-dtype fp8`.
4. `--enforce-eager` (no CUDA graphs) and a smaller `--max-num-batched-tokens`.
5. `--cpu-offload-gb` (part of the weights in host memory), smallest value that starts.

The first configuration that starts is used for everything after. If it needs step 5, phases 2-3 run anyway
and the post reports what offload costs.

## Phase 2: speed and cost

- **Requests:** synthetic prompts of random vocabulary (as in `bench/loadgen`), two shapes: 1k tokens in and
  32k tokens in, each with `max_tokens` 1,024. Ergo always reasons, so output length is whatever it produces
  up to the cap; time to first token counts reasoning tokens as output.
- **Concurrency:** 1, 8 and 32 streams, closed loop, 5 minutes each after 1 minute of warm-up, on both sides
  (32 only where the KV room and Bedrock's quotas allow; if not, that is reported).
- **Metrics:** time to first token p50/p90, output tokens per second per stream (after the first token) and
  in total, requests failed or throttled.
- **Cost per million output tokens, self-hosted:** the spot price per hour actually paid (from the AWS spot
  price history for the run's hours) divided by output tokens per hour at each concurrency.

## Phase 3: same answers?

- **GSM8K**, all 1,319 test questions, zero-shot, the final number extracted from the answer after the
  reasoning. One pass on each side.
- **HumanEval**, 164 problems, 3 samples each, pass@1 averaged; generated code runs in a container with no
  network.
- **Output length:** median completion tokens per answer on each side.
- `max_tokens` 16,384 for GSM8K, 32,768 for HumanEval.

## Phase 4: Amazon's claims we can test (Bedrock unless stated)

- **Speed:** "over 400 output tokens per second on Amazon Bedrock" (model card): one stream, short prompts.
- **Reasoning effort:** the model card says "fixed reasoning effort", while Bedrock accepts
  `reasoning_effort` low to max: 100 GSM8K questions at `low` and at `max`, output tokens and accuracy.
- **Long context:** the 1M-token window, with no published accuracy: a needle (a random 8-digit code in one
  random sentence) in random text of 32k, 128k, 512k and 900k tokens, 10 prompts each, asking for the code.
  On the self-hosted side, the same at whatever lengths fit.
- **KV cache size:** SGLang's documentation says a 1M-token sequence takes about 32 GiB of FP8 KV cache: compare
  with vLLM's logged KV memory divided by its KV tokens.

## Predictions (written before any of this runs)

1. **Default memory settings fail:** step 1 does not start, because vLLM's default budget (0.9 x 79.6 GiB =
   71.6 GiB per GPU) is below the weights.
2. **It fits, just:** a configuration without CPU offload (steps 2-4) starts, with KV room for between 50k and
   600k tokens in all. 128k-token requests can be served one at a time.
3. **KV per token:** vLLM's logged KV memory divided by its KV token count is within 20% of 64 KiB per token
   for BF16 (32 KiB for FP8), so the 48 windowed layers add almost nothing per token.
4. **SGLang cannot start the MXFP4 checkpoint on H100** (it refuses or errors on the MoE kernel).
5. **Bedrock's speed claim holds:** the median output speed of one Bedrock stream is at least 400 tokens/s.
6. **One self-hosted stream is much slower:** 40-120 output tokens/s on the H100 machine (no speculative
   decoding, MXFP4 weights unpacked by the Marlin kernel on the fly).
7. **Batching:** at 32 streams (or the largest that fits), self-hosted total output is at least 5x one
   stream's.
8. **Cost:** self-hosted cost per million output tokens is above Bedrock's $3.30 at every concurrency tested.
9. **GSM8K:** both sides score at least 90%, and within 2 points of each other.
10. **HumanEval:** pass@1 within 3 points of each other.
11. **Output length:** median completion tokens per answer within 20% of each other on both sets.
12. **Reasoning effort is fixed:** on Bedrock, `max` and `low` differ by less than 20% in median output tokens
    on the same 100 questions.
13. **Long context on Bedrock:** at least 9 of 10 needles found at 32k and 128k, at least 7 of 10 at 900k.
14. **SGLang's KV figure:** 1M tokens of FP8 KV in vLLM's accounting is 28-36 GiB.

## Budget

- **GPU:** fit tests ~1 h, phase 2 ~1.5 h, phase 3 ~1.5 h, long context ~0.5 h: about 5 h of p5.48xlarge
  spot, price recorded.
- **Bedrock:** about $60-100 (phase 2 ~$30, phase 3 ~$25, reasoning-effort test ~$2, long context ~$15), after a
  20-request pilot per test to measure output length. `max_tokens` is set on every request.

## Limits known in advance

- One machine, one engine (vLLM, from a pre-release image), one checkpoint (MXFP4). H100 is not a tested
  configuration in either engine's recipe; a H200 or Blackwell machine would do better.
- Bedrock's hardware, precision and batching are not visible; it is compared as a service.
- Synthetic prompts for speed; GSM8K and HumanEval are small, older sets that say little about Ergo's
  agentic coding claims, which need Amazon's harnesses and held-out tasks and are not tested.
- Spot capacity: the machine can be reclaimed; the weights are on local NVMe and would need to be downloaded
  again.

---

## Amendment 1 (2026-12-10, after phase 1, before phases 2-4): no Bedrock

Bedrock cannot be used (account restriction). GPU time is available without a tight limit. Phases 2-4 above
are replaced by the GPU-only phases below; Bedrock appears only through Amazon's published figures (400
output tokens/s, $3.30 per million output tokens in the US), which are quoted, not measured. Predictions 5, 8
(as written), 9-11 (as comparisons), 12 and 13 are dropped. Working title: "A 1.1T model on one machine:
self-hosting Amazon Ergo on 8x H100".

**Phase 1 result (already measured, recorded here before anything else runs):** steps 1-4 all failed with
CUDA out of memory. Six further changes, none in the plan, made it start without CPU offload (step 4f:
eager mode, 164,349 KV tokens, 7.5 output tokens/s for one stream; step 4g: CUDA graphs for batch sizes 1-32,
139,036 KV tokens, 73 tokens/s). Step 4g is the configuration for everything below:
`--kv-cache-memory 590558003 --kv-cache-dtype fp8 --max-num-batched-tokens 512 --max-num-seqs 32
--compilation-config '{"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32]}' --kernel-config
'{"enable_flashinfer_autotune": false, "moe_backend": "marlin"}' --max-model-len 131072`, plus the base flags.
Scored so far: prediction 1 held; 2 held only with the unplanned changes; 3 held (about 34 KiB per token in
FP8 across the machine); 6 held with CUDA graphs, missed by 5x in eager mode.

### Phase A: speed (`bench/loadgen.py`, /v1/completions, random tokens, EOS ignored, as in Steps 1-3)

- 1k tokens in, 1,024 out: concurrency 1, 8 and 32.
- 32k tokens in, 1,024 out: concurrency 1, 2 and 4 (139k KV tokens hold at most four such requests).
- Each cell runs at least 5 minutes after warm-up requests. Time to first token, output tokens/s per stream
  and in total, GPU power.

### Phase B: speculative decoding

The recipe pairs Ergo with a 3.24B BF16 draft model (`Amazon-FMR/Ergo-dspark`, 8 speculative tokens). Start
it on top of step 4g (shrinking the KV cache or `--max-model-len` if needed, recorded), then compare one and
eight streams with and without it on real text: GSM8K questions through the chat API.

### Phase C: answers (`bench/ergo_eval.py`, chat API, the model card's temperature 1.0 and top_p 0.99)

- GSM8K, all 1,319 test questions, zero-shot, the final number taken from the answer after the reasoning,
  `max_tokens` 16,384.
- HumanEval, 164 problems x 3 samples, pass@1 averaged; code runs in a container with no network,
  `max_tokens` 32,768.
- Reasoning and answer tokens per response.

### Phase D: Amazon's claims, on the self-hosted model

- **Reasoning effort:** whether the chat template accepts an effort setting; if it does, 100 GSM8K questions
  at the lowest and highest values.
- **Long context:** a needle (a random 8-digit code in one sentence) in random text at 32k, 64k and 120k
  tokens, 10 prompts each.
- **SGLang on H100:** one start of `lmsysorg/sglang:ergo` with the MXFP4 checkpoint.

### Phase E: cost

Cost per million output tokens = the p5.48xlarge price per hour / output tokens per hour at each phase A and
B cell, at the on-demand price and at the spot price paid, quoted against Bedrock's published $3.30.

### Phase F: agent sessions (Part 4's workload, `bench/agentload.py`)

The Step 4a-4c sessions (12 turns, 3k shared prefix, 1.5k tool results, 150 output tokens, 2 s pause) at 4, 8
and 16 sessions, 15-minute runs measured from minute 3, prefix cache on.

### Predictions for the amended phases (written before any of them runs)

- **E1:** one stream, 1k in: 60-90 output tokens/s (informed by the 73 tokens/s smoke test above).
- **E2:** 32 streams, 1k in: total output at least 5x one stream's.
- **E3:** one 32k-token prompt: time to first token at most 30 s (prefill in 512-token chunks).
- **E4:** four 32k-token streams: total output at least 2.5x one 32k stream's.
- **E5:** the draft model does not fit beside step 4g's KV cache unchanged; it starts only with a smaller KV
  cache or context.
- **E6:** if it starts, one stream on GSM8K is at least 1.5x faster with it.
- **E7:** GSM8K accuracy at least 92%.
- **E8:** HumanEval pass@1 at least 85%.
- **E9:** median reasoning tokens per GSM8K answer between 200 and 1,500.
- **E10:** if an effort setting is accepted, the lowest and highest differ by less than 20% in median output
  tokens ("fixed reasoning effort", model card).
- **E11:** needles found 10/10 at 32k and 64k, at least 9/10 at 120k.
- **E12:** SGLang does not start the MXFP4 checkpoint on H100 (prediction 4 above).
- **E13:** at every load measured, the cost per million output tokens is above Bedrock's published $3.30 at
  the on-demand price.
- **E14:** prefix caching works with Ergo's mixed attention: at 4 sessions, at least 0.8 of prompt tokens are
  cached.
- **E15:** the cache limit is reached between 8 and 16 sessions (139k KV tokens, about 10 sessions of 13k):
  turns per minute at 16 sessions are no higher than at 8.

**Budget:** phase A ~1.5 h, B ~1 h, C ~3 h, D ~1 h, F ~1.5 h: about 8 hours of the p5.48xlarge.

## Amendment 2 (2026-12-10, before phase D runs): reasoning switch

The open chat template has no reasoning-effort setting, so E10 is answered by reading it: no effort setting
is exposed. It does have `enable_thinking`: when false, the template closes the reasoning block before the
model writes (`<ctrl2>` right after the assistant header). The model card says Ergo "always reasons". Test:
the first 200 GSM8K questions with `chat_template_kwargs: {"enable_thinking": false}`, against the same 200
from the full phase C run.

- **E16:** with thinking off, the model writes no reasoning (median reasoning tokens 0), its median output
  is at least 5x shorter, and its accuracy on those 200 questions is at least 5 points lower.

## Amendment 3 (2026-12-10, after Part 5 was published, before any of these runs): harder accuracy tests

GSM8K and HumanEval came out at 97-98%, too easy and too old to say much. Amazon's own published scores are
agentic coding benchmarks (DeepSWE, Terminal-Bench) that need harnesses and many long sessions at once, which
one 139k-token KV cache cannot run. The model card also says: "We focused this release on coding and agentic
work, so expect lower relative scores on general knowledge and scientific reasoning benchmarks." This phase
(G) tests reasoning and knowledge on harder, newer sets, with thinking on and off, on the step 4g server
unchanged, with the model card's sampling (temperature 1.0, top_p 0.99). Script: `bench/ergo_eval.py`.

- **AIME 2025** (`MathArena/aime_2025`, I and II, 30 problems), 4 samples each, `max_tokens` 32,768,
  8 streams; scored on the integer in the last `\boxed{}`; avg@4. Thinking on, then off.
- **MMLU-Pro** (`TIGER-Lab/MMLU-Pro` test), a fixed random 1,000 of 12,032 questions (pandas sample, seed 0),
  10 options, zero-shot, `max_tokens` 16,384, 32 streams; scored on the letter after the last "answer is".
  Thinking on, then off. Accuracy also per category.
- **GPQA Diamond** (`Idavidrein/gpqa`, 198 questions), 4 samples each with the options shuffled per sample,
  `max_tokens` 32,768, 16 streams, thinking on. Only if a Hugging Face login is provided (gated dataset).
- Every request is kept; a response with no parsable answer counts as wrong and is reported.

### Predictions for phase G (written before any of it runs)

- **G1:** AIME 2025 avg@4 with thinking: 60-90%.
- **G2:** AIME with thinking off: at least 25 points below thinking on.
- **G3:** AIME median reasoning tokens with thinking: at least 10x GSM8K's 225 (at least 2,250).
- **G4:** at most 5% of AIME responses with thinking are cut off at 32,768 tokens.
- **G5:** MMLU-Pro with thinking: 75-88%.
- **G6:** MMLU-Pro with thinking off: 3-12 points below thinking on.
- **G7:** on MMLU-Pro, thinking helps the calculation-heavy categories (math, physics, chemistry, engineering)
  at least twice as much, in points, as the rest combined.
- **G8:** GPQA Diamond avg@4 with thinking: 65-82%.

**Budget:** about 2.5 hours of the p5.48xlarge.

## Amendment 4 (2026-12-11, after phase G, before any model run of it): reproduce Terminal-Bench 4.1

No published AIME, MMLU-Pro or GPQA score exists for Ergo to check phase G against (Amazon's model card,
Artificial Analysis and Vals AI report none; aggregator pages contradict each other). Of the Artificial
Analysis Intelligence Index v5.0.2 (Ergo: 38), 60% of the weight is private held-out sets, so the index
cannot be reproduced. Its Terminal-Bench 4.1 component is public: Artificial Analysis reports Ergo at
**49.0%** (66 tasks, 3 repeats, mini-swe-agent, at most 500 steps, temperature 0.6 for reasoning models,
maximum output allowed). Amazon's card gives 46.2 and Vals AI 42.9 on Terminal-Bench 4.0. Phase H runs
4.1 once, on the step 4g server unchanged, to see whether self-hosted MXFP4 on H100 reproduces it.

- **Tasks:** `terminal-bench/terminal-bench@4.1.0` from the Harbor hub (66 tasks), Harbor 0.28.0
  (PyPI, in `/data/tbenv`), local Docker. The oracle solutions passed 2 of 2 tasks as a harness check
  (no model involved).
- **Agent:** Harbor's `mini-swe-agent` adapter, mini-swe-agent defaults except: step limit 500,
  temperature 0.6 (Artificial Analysis's settings), no output-token cap beyond the server's 131,072-token
  context. Model reached at `http://172.17.0.1:8000/v1` from the task containers.
- **One pass**, 4 trials at a time (the 139k-token KV cache holds about four long agent contexts).
  Task timeouts as the tasks set them (8 h agent timeout each).
- **3 tasks need an H100 of their own** (fp8-rmsnorm-gemm, jax-speedrun-gpu, math-eval-grader). All 8 GPUs
  serve the model, so they are not run. The headline score counts them as failures (of 66); a second score
  is over the 63 that run.
- **Before the run:** one smoke trial to check the agent reaches the model. If it fails for a harness
  reason (not the model's work), the fix is recorded and the trial isn't scored.
- **Budget:** 24 hours. Trials still running at 24 h are stopped and counted as failures, reported apart.
- Every trial's trajectory, verifier output and the server's metrics before and after are kept.

### Predictions for phase H (written before any model run)

- **H1:** score over all 66 tasks (GPU tasks as failures): 30-50%.
- **H2:** score over the 63 runnable tasks within 12 points of Artificial Analysis's 49.0 (37-61%).
- **H3:** at least 10% of trials end because the conversation exceeds the 131,072-token context.
- **H4:** median agent time per trial at least 30 minutes (Artificial Analysis: 6.9 minutes per index task
  at 339 tokens/s on Amazon's API).
- **H5:** the 63 tasks finish within 24 hours at 4 trials at a time.
- **H6:** vLLM preempts requests for lack of KV cache at least once during the run.
