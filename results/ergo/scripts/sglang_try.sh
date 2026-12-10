# Phase D: does SGLang start the MXFP4 checkpoint on H100 (E12)?
D=/data/results/ergo/phaseD/sglang; mkdir -p $D
docker rm -f ergo >/dev/null 2>&1
docker images | grep -q "lmsysorg/sglang *ergo" || docker pull lmsysorg/sglang:ergo > $D/pull.log 2>&1
docker images --digests --format '{{.Repository}}:{{.Tag}} {{.Digest}}' | grep sglang > $D/image.txt
CMD="python3 -m sglang.launch_server --model-path Amazon-FMR/Ergo --host 0.0.0.0 --port 30000 --tp 8 --ep 8 --context-length 131072 --mem-fraction-static 0.95"
echo "$CMD" > $D/args.txt
docker run -d --name sgl --gpus all --ipc=host --shm-size 32g -p 30000:30000 -v /data/hf:/root/.cache/huggingface -e HF_HUB_OFFLINE=1 lmsysorg/sglang:ergo $CMD > /dev/null
T0=$(date +%s)
while true; do
  sleep 10
  if curl -sf localhost:30000/health >/dev/null; then echo "READY $(( $(date +%s)-T0 ))s" > $D/status.txt; break; fi
  if [ "$(docker inspect -f '{{.State.Running}}' sgl)" != "true" ]; then echo "EXITED $(( $(date +%s)-T0 ))s" > $D/status.txt; break; fi
  if [ $(( $(date +%s)-T0 )) -gt 3600 ]; then echo TIMEOUT > $D/status.txt; break; fi
done
docker logs sgl > $D/server.log 2>&1
