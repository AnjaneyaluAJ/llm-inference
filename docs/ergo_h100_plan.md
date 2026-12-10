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
