#!/bin/bash
# Phase H (docs/ergo_h100_plan.md, amendment 4): Terminal-Bench 4.1, one pass, 63 CPU tasks, 4 at a time.
set -u
O=/data/results/ergo/phaseH; mkdir -p $O
log(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a $O/phaseH.log; }
export OPENAI_API_KEY=EMPTY OPENAI_BASE_URL=http://172.17.0.1:8000/v1
curl -s localhost:8000/metrics > $O/metrics_start.txt
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv -l 30 > $O/gpu.csv 2>&1 &
GP=$!
cp /data/mswea_aa.yaml $O/
log "START harbor $(/data/tbenv/bin/harbor --version) tb 4.1.0"
timeout -s INT -k 600 86400 /data/tbenv/bin/harbor run -p /data/tb41/terminal-bench -a mini-swe-agent -m openai/Amazon-FMR/Ergo \
  --ak config_file=/data/mswea_aa.yaml -n 4 --env docker -o /data/tbjobs --job-name tb41_pass1 -y -q \
  -x fp8-rmsnorm-gemm -x jax-speedrun-gpu -x math-eval-grader > $O/harbor.log 2>&1
log "rc=$?"
curl -s localhost:8000/metrics > $O/metrics_end.txt
kill $GP
log PHASE_H_DONE
