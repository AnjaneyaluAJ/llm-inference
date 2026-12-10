# Part 5 results: Amazon Ergo-1.0 (1.1T, MXFP4) on one 8x H100 machine

Plan and predictions, written before the runs: [docs/ergo_h100_plan.md](../../docs/ergo_h100_plan.md).
The original plan was committed 2026-12-10 08:27:22 UTC, and the first GPU sample of the fit tests was taken at 08:27:44.
Amendment 1 (no Bedrock, phases A-F, predictions E1-E15) was committed at 09:13:24, and phase A started at 09:14:22.
Amendment 2 (E16) was committed at 09:15:30, and phase D started at 10:06.
Every number below comes from the raw files in this folder through `python bench/ergo_analyze.py results/ergo`
([summary.json](summary.json)). The charts come from `python bench/charts_ergo.py results/ergo results/ergo/charts`.
The scripts that ran on the machine are in [scripts/](scripts/).

**Setup:**
- **Model:** `Amazon-FMR/Ergo`, the MXFP4 checkpoint (626.1 GB). It has 1.1T parameters, of which 55B are active per token. It has 64 layers: 48 are local, with a 512-token window, and 16 are global. There are 256 routed experts, 8 of them active per token.
- **Machine:** AWS p5.48xlarge, spot, us-east-2b. It has 8x H100 80GB SXM, 192 vCPUs, 2 TB RAM and local NVMe.
- **Engine:** vLLM, pre-release image `vllm/vllm-openai:amazon-fmr-ergo` (`sha256:ce9a16ef...36b40b`).
  - Tensor parallel 8 with expert parallel, Marlin MoE kernel, Ergo reasoning and tool parsers.
  - Serving configuration (fit step 4g): `--kv-cache-memory 590558003 --kv-cache-dtype fp8 --max-num-batched-tokens 512
  --max-num-seqs 32 --max-model-len 131072`, CUDA graphs for batch sizes 1-32, FlashInfer autotune off.
- **Sampling:** the model card's settings, temperature 1.0 and top_p 0.99, on every chat request.
- **No Bedrock:** the user isn't allowed to use it (amendment 1). Every Bedrock comparison is against Amazon's published figures, not measurements.

![Memory per GPU](charts/01_memory.png)

## 1. Does it fit? Yes, with 2 GiB per GPU to spare

| Step | Change from the step before | Outcome |
|---|---|---|
| 1 | recipe flags, default memory settings | out of memory during profiling (tried to allocate 2 GiB, 0.56 GiB free) |
| 2 | `--gpu-memory-utilization 0.97` | same |
| 3 | `--kv-cache-dtype fp8` | same |
| 4 | `--enforce-eager`, `--max-num-batched-tokens 2048` | out of memory gathering logits (1 GiB) |
| 4b | `--max-num-seqs 32` | same |
| 4c | `--max-num-batched-tokens 512` | "No available memory for the cache blocks" |
| 4d | `--gpu-memory-utilization 1.0` | same |
| 4e | FlashInfer autotune off | same |
| 4f | `--kv-cache-memory` set explicitly (0.65 GiB per GPU) | **started**: 164k KV tokens, eager mode, 7.5 tokens/s for one stream |
| 4g | KV 0.55 GiB per GPU, CUDA graphs for batch sizes 1-32 | **started**: **139,036 KV tokens**, 76 tokens/s for one stream. Used for everything below. |

- **Memory per GPU:** the weights take 73.61 GiB of each GPU. With step 4g's server up, nvidia-smi showed 79,527 of 81,559 MiB in use on every GPU.
- **Context:** the KV cache holds one 128k-token request (vLLM reports a maximum concurrency of 1.06x at 131,072 tokens).
- **KV per token:** 590,558,003 B × 8 GPUs / 139,036 tokens = **33.2 KiB per token** in FP8. The 16 global layers alone would take 32 KiB, so the 48 windowed layers add almost nothing. 1M tokens would take **31.6 GiB**, which matches SGLang's figure of "about 32 GiB".

**Speculative decoding** (phase B): Amazon's recipe pairs Ergo with a 3.24B BF16 draft model, `Amazon-FMR/Ergo-dspark`, set to 8 draft tokens. I tried three times and it never started:

| Attempt | Settings | Outcome |
|---|---|---|
| spec1 | step 4g plus the recipe's `--speculative-config` and `--draft-kv-pool` | out of memory allocating the draft's logits cache: 76.7 GiB allocated, 236 MiB free |
| spec2 | KV 0.25 GiB, 8 sequences, 32k context, graphs for batch sizes 1-8 | got further, then out of memory in a compiler autotuning block (512 MiB requested, 206 MiB free) |
| spec3 | spec2, with inductor `max_autotune` and coordinate-descent tuning off | same as spec2 |

Loading the draft model added about 3 GiB per GPU before the KV cache was allocated. That leaves no room on an 80 GB H100 next to the MXFP4 weights. Amazon's recipe is written for 8x H200 (141 GB each).

## 2. Speed and cost (phase A: random-token prompts, 1,024 output tokens, EOS ignored)

![Speed](charts/02_speed.png)

| Prompt | Streams | Requests ok | Total output tok/s | Per stream tok/s | First token p50 / p90 | $/M out on demand | spot ~$12/h |
|---|---|---|---|---|---|---|---|
| 1k | 1 | 24/24 | 74 | 76 | 0.3 / 1.2 s | 206.5 | 45.0 |
| 1k | 8 | 120/120 | 387 | 51 | 1.0 / 2.5 s | 39.5 | 8.6 |
| 1k | 32 | 320/320 | **930** | 30 | 1.4 / 6.9 s | **16.4** | **3.6** |
| 32k | 1 | 10/10 | 47 | 75 | 7.9 / 14.2 s | 322.9 | 70.4 |
| 32k | 2 | 16/16 | 69 | 49 | 8.7 / 12.5 s | 220.1 | 48.0 |
| 32k | 4 | 24/24 | 90 | 28 | 8.9 / 25.2 s | 169.3 | 36.9 |

- **How the columns are computed:** per-stream speed is 1,000 / median time per output token. Total speed is output tokens / wall time, so it includes time to first token.
- **Long prompts:** a 32k-token prompt takes about 8 s to prefill in 512-token chunks.
- **Prices** (p5.48xlarge, us-east-2):
  - $55.04/h on demand ([DoiT](https://www.doit.com/compute/spot/us-east-2/p5.48xlarge), [Vantage](https://instances.vantage.sh/aws/ec2/p5.48xlarge));
  - $34.61/h as an EC2 Capacity Block ([AWS](https://aws.amazon.com/ec2/capacityblocks/pricing));
  - spot at about $12/h (DoiT snapshot). Spot prices move, and the price this run actually paid wasn't recorded (see Deviations).
- **Bedrock, as published:** $3.30 per million output tokens, and "over 400 output tokens per second" (model card).

![Cost](charts/03_cost.png)

**Real text instead of random tokens** (phase C, 32 streams):
- GSM8K produced 503,810 output tokens in 542 s, an average of **929 tokens/s** across all streams. That works out to $16.5 per million output tokens on demand.
- HumanEval averaged 760 tokens/s, or $20.1 per million on demand.
- Running all of GSM8K once took $8.29 of on-demand machine time. The same input and output tokens at Bedrock's list prices would cost about $1.85.

## 3. Answers (phase C) and Amazon's claims (phase D)

| Test | n | Score | Median output tokens | Median reasoning tokens | Errors / cut off at max_tokens |
|---|---|---|---|---|---|
| GSM8K, all test questions, zero-shot | 1,319 | **97.2%** | 306 | 225 | 0 / 0 |
| HumanEval, 164 x 3 samples, pass@1 | 492 | **98.2%** | 580 | 411 | 0 / 0 |
| GSM8K first 200, thinking on (from the run above) | 200 | 97.5% | 300 | 220 | 0 / 0 |
| GSM8K first 200, `enable_thinking: false` | 200 | 93.5% | 82 | 0 | 0 / 0 |
| Needle, ~33k-token prompt | 10 | 10/10 | 121 | 111 | 0 / 0 (median 9.8 s per request) |
| Needle, ~66k-token prompt | 10 | 10/10 | 122 | 112 | 0 / 0 (18.0 s) |
| Needle, ~124k-token prompt | 10 | 10/10 | 144 | 134 | 0 / 0 (32.6 s) |

- **GSM8K and HumanEval** are old, public sets and may be in the training data. Near-perfect scores say the deployment works (MXFP4 weights on Marlin, the parsers, the chat template). They say little about how good Ergo is.
- **The "fixed reasoning effort" claim:**
  - The chat template has no effort setting, only an `enable_thinking` switch (amendment 2).
  - With thinking off, the model writes no reasoning. Its answers are 3.6x shorter and 4 points less accurate on the same 200 questions.
  - There was one sample per question, so the 4-point gap is 8 questions.
- **Needle test:** each prompt hides a random 8-digit code in one sentence inside random text. Prompt sizes were measured with the tokenizer. Longer contexts than 128k weren't possible with this KV cache.
- **SGLang:** `lmsysorg/sglang:ergo` (`sha256:9ee14efc...b4ac28`) with the MXFP4 checkpoint stops 20 s after starting with `ValueError: Ergo with --quantization mxfp4 requires a Blackwell GPU.`

## 4. Agent sessions (phase F: Part 4's workload)

- **Workload:** the agent sessions from Steps 4a-4c. Each has a 3,000-token shared prefix, 12 turns, a 150-token reply and a 1,500-token tool result per turn, and a 2 s pause between turns.
- **Runs:** 15-minute runs, measured from minute 3, with the prefix cache on.

![Agent sessions](charts/04_agents.png)

| Sessions | Turns/min | incl. reasoning-only turns | First token p50 / p90 | Prompt tokens cached |
|---|---|---|---|---|
| 4 | 41.6 | 45.2 (44 turns) | 0.61 / 1.58 s | 85.8% |
| 8 | **63.6** | 70.8 (87 turns) | 0.76 / 2.10 s | 84.7% |
| 16 | 27.7 | 30.8 (38 turns) | **11.73 / 19.81 s** | **27.5%** |

- **Cache fraction:** the share of prompt tokens served from vLLM's prefix cache. It's computed from the `prefix_cache_hits` and `prefix_cache_queries` counters, read before and after each run.
- **Prefix caching works with Ergo's mixed attention** (local windows plus global layers): 85% of prompt tokens are cached at 4 and 8 sessions.
- **16 sessions don't fit:** 16 sessions of about 11k tokens each need more than the 139k-token cache holds. The cache thrashes, throughput falls 56% from 8 sessions, and the median first token takes 11.7 s. That's the Part 4b cliff, reached on this machine at a much smaller number of sessions.
- **"Reasoning-only" turns:**
  - 5-11% of turns spent all 150 allowed output tokens on reasoning and returned no visible text.
  - The client counts those turns as failed, so they're not in the turns/min column. The column next to it includes them.
  - The 150-token cap comes from the Step 4 workload, which was written for a model that doesn't reason. It's a limitation of this test, not of the engine.

## Predictions

Original plan (Bedrock predictions 5 and 9-13 were not tested, see amendment 1):

| # | Prediction | Result | |
|---|---|---|---|
| 1 | Default memory settings fail | Step 1 ran out of memory during profiling | held |
| 2 | A configuration without CPU offload starts, with 50k-600k KV tokens; 128k requests one at a time | 139,036 tokens, 1.06x at 128k. Needed changes the plan didn't list: an explicit KV size, 32 sequences, 512-token chunks, autotune off | held, with unplanned changes |
| 3 | KV per token within 20% of 32 KiB (FP8) | 33.2 KiB | held |
| 4 | SGLang can't start MXFP4 on H100 | "requires a Blackwell GPU" | held |
| 6 | One self-hosted stream at 40-120 tokens/s | 76 | held |
| 7 | 32 streams give at least 5x one stream's total | 12.6x | held |
| 8 | Self-hosted cost above $3.30 per million output tokens at every concurrency | 16.4-323 on demand (against the list price, not a measured Bedrock bill) | held |
| 14 | 1M FP8 tokens take 28-36 GiB | 31.6 GiB | held |

Amendments 1 and 2:

| # | Prediction | Result | |
|---|---|---|---|
| E1 | One stream, 1k prompt: 60-90 tokens/s | 76 | held |
| E2 | 32 streams give at least 5x one stream's total | 12.6x | held |
| E3 | One 32k prompt: first token in at most 30 s | 7.9 s | held |
| E4 | Four 32k streams give at least 2.5x one 32k stream's total | 1.9x | **missed** |
| E5 | The draft model doesn't fit beside step 4g unchanged | It didn't fit with the KV cache cut to 0.25 GiB, 8 sequences and 32k context either | held |
| E6 | The draft model makes one stream at least 1.5x faster | never started | not tested |
| E7 | GSM8K at least 92% | 97.2% | held |
| E8 | HumanEval pass@1 at least 85% | 98.2% | held |
| E9 | Median reasoning tokens on GSM8K between 200 and 1,500 | 225 | held |
| E10 | Effort settings differ by less than 20% | the template has no effort setting (amendment 2) | answered by reading the template |
| E11 | Needles 10/10 at 32k and 64k, at least 9/10 at 120k | 10/10 at all three | held |
| E12 | SGLang doesn't start | it doesn't | held |
| E13 | On-demand cost above $3.30 at every load | lowest 16.4 | held |
| E14 | At least 0.8 of prompt tokens cached at 4 sessions | 0.858 | held |
| E15 | Turns/min at 16 sessions no higher than at 8 | 27.7 vs 63.6 | held |
| E16 | Thinking off: 0 reasoning tokens, at least 5x shorter output, at least 5 points lower accuracy | 0 reasoning tokens, 3.6x shorter, 4.0 points lower | **missed** on the length and accuracy thresholds |

## Deviations from the plan

- **Phase B** has no baseline runs. The draft model never started, so there was no speed-up to measure, and the 1- and 8-stream GSM8K runs without it weren't needed.
- **Phase E:** the spot price actually paid isn't recorded. The local AWS credentials had expired and the instance has no IAM role, so the spot price history couldn't be read. Costs use the public prices listed in section 2.
- **Phase F:** the turns where all output went into reasoning are reported separately (section 4). The 150-token reply cap was kept so the workload matches Steps 4a-4c.
- **Needle prompt sizes:** the nominal 32k, 64k and 120k lengths measured 33k, 66k and 124k tokens with the tokenizer.
- **Amazon's other claims:** the agentic coding and tool-use claims, and context beyond 128k, weren't tested.

## Limits

- One machine, one engine (a pre-release image) and one checkpoint. H100 isn't a configuration that Amazon's or vLLM's recipe lists.
- One run per cell. Speed comes from random-token prompts.
- GSM8K and HumanEval are small, old sets.
- Each GSM8K question was asked once with thinking on and once with it off, so E16's accuracy gap is within noise.
