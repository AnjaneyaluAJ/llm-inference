# LLM inference

Measuring what it takes to serve a language model fast and cheaply. The follow-up to
[llm-pretraining](https://github.com/AnjaneyaluAJ/llm-pretraining), which trained models from scratch.

Each step is one self-contained experiment with its methods, raw results and limitations published
here, and a prediction written down before the measurements.

| Step | Question | Hardware | Status |
|---|---|---|---|
| 1 | vLLM vs SGLang vs TensorRT-LLM: which serves fastest, and does it depend on the traffic? | 1x L40S (g6e.4xlarge) | [done](results/step1/README.md), with an [AIPerf cross-check](results/toolcmp/README.md) |
| 2 | A 32B model on 8 GPUs: tensor vs data parallel, three engines, two benchmark tools | 8x L40S (g6e.48xlarge) | [done](results/step2/README.md) |
| 3 | Quantization (BF16, FP8, INT4) of the 32B model: speed, cost and answer quality, and one GPU per copy vs two | 8x L40S (g6e.48xlarge) | [done](results/step3/README.md) |
| 4a | Agent-style multi-turn traffic on one GPU: prefix caching and an FP8 KV cache (Qwen3-32B INT4) | 1x L40S (g6e.8xlarge) | [done](results/step4a/README.md) |
| 4b | Past the cache limit: an engine cap on running requests vs a gateway that limits active conversations | 1x L40S (g6e.8xlarge) | [done](results/step4b/README.md) |
| 4c | Past the cache limit: CPU KV offload vs the gateway (Qwen3-32B INT4) | 1x L40S (g6e.8xlarge) | [done](results/step4c/README.md) |
| 4 | Agent traffic on 8 GPUs: prefix caching and routing across replicas | 8x L40S (g6e.48xlarge) | planned, waiting for capacity |
| 5 | Amazon Ergo-1.0 (1.1T MoE, MXFP4) on one machine: does it fit, speed, cost vs Bedrock's prices, answers, hard reasoning with thinking on and off (AIME 2025, MMLU-Pro), Terminal-Bench 4.1 vs Artificial Analysis, Amazon's claims | 8x H100 (p5.48xlarge) | [done](results/ergo/README.md) |

Plans with the predictions, written before each run: [step 1](docs/step1_engines_plan.md),
[step 2](docs/step2_parallel_plan.md), [step 3](docs/step3_quant_plan.md),
[step 4a](docs/step4a_agent_1gpu_plan.md), [step 4b](docs/step4b_cliff_plan.md), [step 4c](docs/step4c_offload_1gpu_plan.md), [step 4](docs/step4_agent_kv_plan.md), [Ergo](docs/ergo_h100_plan.md).

## Layout

- `bench/`: load generator and analysis scripts
- `infra/`: instance launch and setup scripts
- `results/`: raw results, charts and write-ups, one folder per step
- `docs/`: plans and pre-registered predictions
