# Phase G (docs/ergo_h100_plan.md amendment 3): harder accuracy tests on the step 4g server
D=/data/results/ergo/phaseG; mkdir -p $D; cd /data/repo
export HF_HOME=/data/hf HF_HUB_OFFLINE=1
L=$D/phaseG.log
bash /data/fit.sh step4g_G --kv-cache-memory 590558003 --kv-cache-dtype fp8 --max-num-batched-tokens 512 --max-num-seqs 32 \
  --compilation-config '{"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32]}' \
  --kernel-config '{"enable_flashinfer_autotune": false, "moe_backend": "marlin"}' >> $L 2>&1
grep -q READY /data/results/ergo/fit/step4g_G/status.txt || { echo SERVER_FAILED >> $L; exit 1; }
nvidia-smi --query-gpu=timestamp,index,power.draw,memory.used,utilization.gpu --format=csv -l 5 > $D/gpu.csv &
SMI=$!
run() { echo "[$(date -u +%T)] $*" >> $L; /data/venv/bin/python bench/ergo_eval.py "$@" >> $L 2>&1; echo "[$(date -u +%T)] rc=$?" >> $L; }
run aime --n 2 --samples 1 --concurrency 2 --out /tmp/sanity_aime.jsonl
run mmlupro --n 5 --concurrency 5 --out /tmp/sanity_mmlu.jsonl
grep -q '"errors": 0' /tmp/sanity_aime.summary.json && grep -q '"errors": 0' /tmp/sanity_mmlu.summary.json || { echo SANITY_FAILED >> $L; kill $SMI; exit 1; }
run aime --samples 4 --concurrency 8 --out $D/aime_think.jsonl
run aime --samples 4 --concurrency 32 --chat-kwargs '{"enable_thinking": false}' --out $D/aime_nothink.jsonl
run mmlupro --n 1000 --seed 0 --concurrency 32 --out $D/mmlupro_think.jsonl
run mmlupro --n 1000 --seed 0 --concurrency 32 --chat-kwargs '{"enable_thinking": false}' --out $D/mmlupro_nothink.jsonl
if [ -f /data/hf/gpqa/gpqa_diamond.csv ]; then run gpqa --samples 4 --seed 0 --concurrency 16 --out $D/gpqa_think.jsonl; else echo "GPQA_SKIPPED (no data)" >> $L; fi
curl -s localhost:8000/metrics > $D/metrics_end.txt
kill $SMI
echo PHASE_G_DONE >> $L
