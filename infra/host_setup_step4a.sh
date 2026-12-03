# Step 4a host setup: g6e.8xlarge (1x L40S), Deep Learning Base AMI (Ubuntu 24.04) with Docker + NVIDIA runtime.
# Run as ubuntu: bash host_setup_step4a.sh 2>&1 | tee /data/logs/setup.log
set -x
sudo mkdir -p /data && sudo chown ubuntu:ubuntu /data
mkdir -p /data/logs /data/results /data/hf
python3 -m venv /data/venv && /data/venv/bin/pip -q install -U "huggingface_hub[hf_xet]" aiohttp transformers pandas pyarrow
HF_HOME=/data/hf /data/venv/bin/hf download RedHatAI/Qwen3-32B-quantized.w4a16 &
HF_HOME=/data/hf /data/venv/bin/hf download openai/gsm8k --repo-type dataset --include "main/*" --local-dir /data/hf/gsm8k &
docker pull vllm/vllm-openai:v0.34.0 &
docker pull lmsysorg/sglang:v0.5.23 &
wait
nvidia-smi
docker images --digests | grep -E "vllm|sglang"
du -sh /data/hf
echo SETUP_DONE
