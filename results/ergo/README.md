# Part 5 results: Amazon Ergo-1.0 (1.1T, MXFP4) on one 8x H100 machine

Plan and predictions, written before the runs: [docs/ergo_h100_plan.md](../../docs/ergo_h100_plan.md).
The original plan was committed 2026-12-10 08:27:22 UTC, and the first GPU sample of the fit tests was taken at 08:27:44.
Amendment 1 (no Bedrock, phases A-F, predictions E1-E15) was committed at 09:13:24, and phase A started at 09:14:22.
Amendment 2 (E16) was committed at 09:15:30, and phase D started at 10:06.
Amendment 3 (phase G, predictions G1-G8) was committed at 16:01:16, and phase G started at 16:01:42.
Amendment 4 (phase H, predictions H1-H6) was committed at 19:04:52 (00:34:52 IST on 12-11), before the first model trial, and phase H started at 19:25:05.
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

## 5. Hard reasoning, thinking on and off (phase G)

- **Tests:**
  - AIME 2025: 30 problems, each asked 4 times, answer in `\boxed{}`, up to 32,768 output tokens, 8 streams.
  - MMLU-Pro: 1,000 questions drawn with seed 0 from the 12,032-question test set, 10 options, up to 16,384 output tokens, 32 streams.
  - GPQA Diamond: not run. The dataset is gated and no Hugging Face token was available (G8 not tested).
- **Thinking off:** the chat template's `enable_thinking: false` switch (amendment 2).
- **Scoring:** the parsers fixed in amendment 3. A response that hits the token cap, or that the parser can't read, counts as wrong.

![Thinking on vs off](charts/05_reasoning.png)

| Test | Thinking | n | Correct | Correct when not cut off | Median output tokens | Median reasoning | Cut off | No answer | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| AIME 2025 | on | 120 | **90.8%** | 100.0% | 7,270 | 6,930 | 11 | 11 | 57 min |
| AIME 2025 | off | 120 | 44.2% | 45.3% | 506 | 0 | 3 | 9 | 18 min |
| MMLU-Pro | on | 1,000 | **86.1%** | 89.7% | 650 | 530 | 40 | 40 | 48 min |
| MMLU-Pro | off | 1,000 | 79.0% | 79.4% | 112 | 0 | 11 | 26 | 13 min |

- **AIME with thinking: every finished answer was right.**
  - 109 of 109 responses that ended on their own had the right answer. All 11 wrong ones hit the 32k cap, after 10-12 minutes each.
  - The cut-offs came from 4 problems (9, 14, 15 and 28). 26 of the 30 problems were right on all 4 samples, and pass@4 was 93.3%.
  - So 32k tokens is too small a budget for this model on the hardest problems. A larger cap would likely score higher, but that wasn't tested.
- **AIME without thinking:** 44.2%, with only 6 problems right on all 4 samples, but pass@4 was 90.0%. The model often finds the answer without reasoning. It just doesn't do so reliably.
- **MMLU-Pro:** thinking adds 7.1 points.
  - On the same 1,000 questions, 106 were right only with thinking and 35 only without it.
  - With thinking, 40 responses (4%) hit the 16k cap. 14 of those were engineering questions.
  - Without thinking, 15 responses that finished had no answer in the format the parser expects ("The answer is (X)"). For example, one ended "**(H)** is the best answer" and another said none of the options was correct.
    - Taking the last "(X)" in the response as the answer, which is looser than the plan's parser, gives 80.1% instead of 79.0%.
    - That's a secondary number only. The table uses the plan's parser.
- **Cost of thinking:** about 6x more output tokens on MMLU-Pro (650 vs 112 median) and about 14x on AIME (7,270 vs 506). At the $55.04/h on-demand rate, the 1,000 MMLU-Pro questions took 48 minutes (~$44) with thinking and 13 minutes (~$12) without.

MMLU-Pro by category (per-category counts are small: each one's margin of error is roughly ±7-15 points):

| Category | n | Thinking on | Thinking off | Gain (points) |
|---|---|---|---|---|
| other | 63 | 84.1% | 68.3% | +15.9 |
| business | 57 | 94.7% | 78.9% | +15.8 |
| computer science | 34 | 100.0% | 85.3% | +14.7 |
| chemistry | 100 | 86.0% | 74.0% | +12.0 |
| history | 35 | 85.7% | 74.3% | +11.4 |
| philosophy | 53 | 86.8% | 77.4% | +9.4 |
| math | 125 | 91.2% | 82.4% | +8.8 |
| psychology | 70 | 91.4% | 87.1% | +4.3 |
| economics | 71 | 87.3% | 83.1% | +4.2 |
| engineering | 73 | 76.7% | 72.6% | +4.1 |
| health | 56 | 89.3% | 85.7% | +3.6 |
| biology | 59 | 86.4% | 83.1% | +3.4 |
| law | 86 | 68.6% | 66.3% | +2.3 |
| physics | 118 | 86.4% | 86.4% | +0.0 |

- **STEM vs the rest (G7):**
  - Math, physics, chemistry and engineering (416 questions) gain 6.2 points: 86.1% vs 79.8%.
  - The other ten categories (584 questions) gain 7.7: 86.1% vs 78.4%.
  - Thinking didn't help the quantitative categories more. Physics gained nothing, and engineering lost the most answers to the 16k cap.
- **Amazon's warning holds in part:** the model card says to "expect lower relative scores on general knowledge and scientific reasoning". Law (68.6%) and engineering (76.7%) are the weakest categories. Physics and chemistry are at the overall average.

## 6. Terminal-Bench 4.1: trying to reproduce Artificial Analysis (phase H)

No published AIME, MMLU-Pro or GPQA score exists for Ergo to compare phase G with. Of Artificial Analysis's
Intelligence Index (Ergo: 38), 60% of the weight is private held-out sets, so the index can't be reproduced.
Its Terminal-Bench 4.1 component is public: Artificial Analysis reports Ergo at **49.0%**. Amazon's model card gives 46.2 and Vals AI 42.9, both on Terminal-Bench 4.0.
- **Sources** (read 2026-12-11; not measured here): [Artificial Analysis model page](https://artificialanalysis.ai/models/amazon-ergo) and [methodology](https://artificialanalysis.ai/methodology/intelligence-benchmarking), and [Vals AI](https://www.vals.ai/models/amazon_ergo-1.0).
- **Aggregator figures:** some aggregator sites list Ergo MMLU-Pro and GPQA scores. They contradict each other, and neither Amazon nor these two evaluators publish them, so they aren't used here.

- **Setup, as Artificial Analysis describes theirs:** Terminal-Bench 4.1.0 (66 tasks) from the Harbor hub, Harbor 0.28.0 with local Docker, mini-swe-agent with at most 500 steps and temperature 0.6, and no output cap beyond the server's 131,072-token context. The step 4g server was unchanged, with 4 tasks at a time.
- **Not like theirs:**
  - one pass, not three
  - 3 tasks need an H100 of their own and weren't run, because all 8 GPUs serve the model
  - Amazon's API serves a 1M-token context, against 131k here
- **Stopped early (user decision):** after 13 hours, 30 tasks had finished, at 2.3 tasks per hour. Finishing all 63 would have taken about 27 hours. The run was stopped at 30 finished tasks. The 4 tasks still running were stopped and aren't scored.
  - Tasks ran in alphabetical order, so the 30 are the tasks from "atrx" to "lake". They're not a random sample.
- **Analysis:** `python bench/ergo_tb_analyze.py results/ergo/phaseH` reads the full Harbor job archive [phaseH/tb41_pass1.tar.gz](phaseH/tb41_pass1.tar.gz), which has every trajectory and verifier log, and writes [phaseH/summary.json](phaseH/summary.json).

![Terminal-Bench](charts/06_terminal_bench.png)

**Result: 3 of 30 passed (10.0%).** One of the 30 never started (a harness gap, below), so it's 3 of 29 (10.3%) where the model actually worked. Artificial Analysis's figure is 49.0%.

| How the trial ended | Trials | Passed |
|---|---|---|
| Context full (the next prompt was over 131,072 tokens) | 19 | 1 |
| Context nearly full (116k-131k tokens used, no room left for a complete reply; mini-swe-agent calls this a format error) | 7 | 1 |
| The agent submitted | 3 | 1 |
| Harness: the task needs a "skills" feature mini-swe-agent lacks | 1 | 0 |

- **The context window decides the score here.**
  - 26 of the 29 tasks the model worked on ended because the conversation filled the 131k-token window. That happened after a median of 37 steps.
  - Two of the three passes (cargo-flight-dispatch and embedding-drift-monitor) had already finished the work when the window filled.
- **Ergo fills the window with its own words.**
  - The median task generated 78,532 output tokens, including reasoning. Most of each task's conversation was the model's own output.
  - Artificial Analysis measured 141k output tokens per index task. That's more than this machine's whole context, so a run here can't produce that much output.
  - mini-swe-agent keeps the whole conversation and never summarizes it, as Artificial Analysis runs it. So on this server a long task is cut off, where Amazon's 1M-token API lets it continue.
- **Why it's slow: re-reading, not memory pauses.**
  - The server read 87.0 million prompt tokens to write 2.48 million output tokens. Only 3.5% of prompt tokens came from the prefix cache.
  - Four conversations of about 100k tokens don't fit in a 139k-token cache. So most steps re-read their whole conversation from scratch.
  - vLLM paused requests for lack of cache space only 12 times.
  - The median task took 94 minutes of agent time. Artificial Analysis gives 6.9 minutes per index task on Amazon's API.
- **What this does and doesn't say:**
  - This run doesn't measure Ergo's quality. It measures Ergo on a 131k-token, single-machine deployment.
  - To test whether self-hosting matches Amazon's 49%, you'd need a server with a longer context. On H100 that means more memory for the KV cache, so more GPUs or a smaller model footprint.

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

Amendment 3 (phase G):

| # | Prediction | Result | |
|---|---|---|---|
| G1 | AIME 2025 with thinking: 60-90% | 90.8% | **missed** (above the range) |
| G2 | AIME without thinking at least 25 points lower | 44.2%, 46.7 points lower | held |
| G3 | AIME median reasoning at least 2,250 tokens | 6,930 | held |
| G4 | At most 5% of AIME responses with thinking cut off at 32k | 9.2% (11 of 120) | **missed** |
| G5 | MMLU-Pro with thinking: 75-88% | 86.1% | held |
| G6 | MMLU-Pro without thinking 3-12 points lower | 7.1 points lower | held |
| G7 | Math, physics, chemistry and engineering gain at least 2x as much from thinking as the rest | 6.2 vs 7.7 points (0.8x) | **missed** |
| G8 | GPQA Diamond with thinking: 65-82% | not run (gated dataset, no token) | not tested |

Amendment 4 (phase H, stopped after 30 of 63 tasks):

| # | Prediction | Result | |
|---|---|---|---|
| H1 | Score over all 66 tasks (GPU tasks as failures): 30-50% | not computable for 66; 10.0% on the 30 scored | **missed** on the tasks that ran |
| H2 | Score on runnable tasks within 12 points of Artificial Analysis's 49.0 | 10.3% of the 29 the model worked on, 38.7 points below | **missed** |
| H3 | At least 10% of trials end because the conversation exceeds 131,072 tokens | 19 of 29 over the limit (66%), 26 of 29 (90%) counting those cut off just short of it | held |
| H4 | Median agent time per trial at least 30 minutes | 94 minutes | held |
| H5 | The 63 tasks finish within 24 hours | stopped at 30 after 13 h; at 2.3 tasks/h, 63 would take about 27 h | not tested (would have missed) |
| H6 | vLLM preempts requests for lack of KV cache at least once | 12 preemptions | held (the real cost was re-reading prompts: 3.5% cache hits) |

## Deviations from the plan

- **Phase B** has no baseline runs. The draft model never started, so there was no speed-up to measure, and the 1- and 8-stream GSM8K runs without it weren't needed.
- **Phase E:** the spot price actually paid isn't recorded. The local AWS credentials had expired and the instance has no IAM role, so the spot price history couldn't be read. Costs use the public prices listed in section 2.
- **Phase F:** the turns where all output went into reasoning are reported separately (section 4). The 150-token reply cap was kept so the workload matches Steps 4a-4c.
- **Needle prompt sizes:** the nominal 32k, 64k and 120k lengths measured 33k, 66k and 124k tokens with the tokenizer.
- **Phase G:** GPQA Diamond wasn't run, because the dataset is gated and no Hugging Face token was available. The lenient MMLU-Pro re-parse and the per-question paired counts weren't in the plan and are reported as secondary.
- **Phase H:**
  - The run was stopped after 30 of 63 tasks had finished. That was the user's decision, about 7 hours in at 15 tasks, after the context limit was seen to dominate. The 4 trials stopped mid-run aren't scored.
  - The 3 GPU tasks weren't run.
  - The task "cumulative-layout-shift" needs a feature mini-swe-agent doesn't have. It counts as a failure in the 30 and is excluded from the 29.
- **Amazon's other claims:** the agentic coding and tool-use claims, and context beyond 128k, weren't tested.

## Limits

- One machine, one engine (a pre-release image) and one checkpoint. H100 isn't a configuration that Amazon's or vLLM's recipe lists.
- One run per cell. Speed comes from random-token prompts.
- GSM8K and HumanEval are small, old sets.
- Each GSM8K question was asked once with thinking on and once with it off, so E16's accuracy gap is within noise.
- Phase G: MMLU-Pro is a 1,000-question sample (about ±2 points on the overall score), and each question was asked once. AIME has 30 problems, so one problem is worth 3.3 points.
- Phase H: one pass of the first 30 tasks in alphabetical order, so roughly ±11 points at 95% confidence, and not a random sample of the 66.
- Phase H: the agent ran with Artificial Analysis's settings. A context-managing agent, one that summarizes or trims history, would likely do much better on this server. That wasn't tested.
- Phase G: sampling at temperature 1.0 with fixed output caps (32k for AIME, 16k for MMLU-Pro). Higher caps would recover some of the cut-off answers.
