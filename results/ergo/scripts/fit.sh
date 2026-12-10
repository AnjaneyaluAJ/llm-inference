# usage: fit.sh <step-name> <extra vllm args...>
N=$1; shift
D=/data/results/ergo/fit/$N; mkdir -p $D
docker rm -f ergo >/dev/null 2>&1
docker images --digests --format '{{.Repository}}:{{.Tag}} {{.Digest}}' | grep ergo > $D/image.txt
nvidia-smi --query-gpu=timestamp,index,power.draw,memory.used,utilization.gpu --format=csv -l 5 > $D/gpu.csv 2>&1 &
SMI=$!
SNAP=$(ls -d /data/hf/hub/models--Amazon-FMR--Ergo/snapshots/*)
echo "args: $*" > $D/args.txt
docker run -d --name ergo --gpus all --ipc=host --shm-size 32g -p 8000:8000 \
  -v /data/hf:/root/.cache/huggingface -e HF_HUB_OFFLINE=1 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e NCCL_CUMEM_ENABLE=1 \
  vllm/vllm-openai:amazon-fmr-ergo Amazon-FMR/Ergo --port 8000 --enable-expert-parallel --tensor-parallel-size 8 \
  --moe-backend marlin --reasoning-parser ergo --tool-call-parser ergo --enable-auto-tool-choice --max-model-len 131072 "$@" >/dev/null
T0=$(date +%s)
while true; do
  sleep 10
  if curl -sf localhost:8000/health >/dev/null; then echo "READY $(( $(date +%s)-T0 ))s" > $D/status.txt; break; fi
  if [ "$(docker inspect -f '{{.State.Running}}' ergo)" != "true" ]; then echo "EXITED $(( $(date +%s)-T0 ))s" > $D/status.txt; break; fi
  if [ $(( $(date +%s)-T0 )) -gt 3600 ]; then echo "TIMEOUT" > $D/status.txt; break; fi
done
docker logs ergo > $D/server.log 2>&1
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv > $D/mem_end.csv
kill $SMI
cat $D/status.txt
