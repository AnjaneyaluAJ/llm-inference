# Phases C, D (needle, enable_thinking) and F on the step 4g server, after phase A.
cd /data/repo; export HF_HOME=/data/hf HF_HUB_OFFLINE=1; PY=/data/venv/bin/python
until grep -q PHASE_A_DONE /data/results/ergo/phaseA/phaseA.log; do sleep 20; done
L=/data/results/ergo/phaseCDF.log; C=/data/results/ergo/phaseC; Dd=/data/results/ergo/phaseD; F=/data/results/ergo/phaseF
mkdir -p $C $Dd $F
nvidia-smi --query-gpu=timestamp,index,power.draw,memory.used,utilization.gpu --format=csv -l 1 > /data/results/ergo/gpu_CDF.csv &
SMI=$!
step() { echo "[$(date -u +%H:%M:%S)] $*" >> $L; "$@" >> $L 2>&1; echo "[$(date -u +%H:%M:%S)] rc=$?" >> $L; }
# sanity (not part of the results)
step $PY bench/ergo_eval.py gsm8k --n 2 --out /tmp/sanity_gsm.jsonl
step $PY bench/ergo_eval.py humaneval --n 1 --samples 1 --out /tmp/sanity_he.jsonl
grep -q '"errors": 0' /tmp/sanity_gsm.summary.json && grep -q '"errors": 0' /tmp/sanity_he.summary.json || { echo SANITY_FAILED >> $L; kill $SMI; exit 1; }
# phase C
step $PY bench/ergo_eval.py gsm8k --out $C/gsm8k.jsonl
step $PY bench/ergo_eval.py humaneval --samples 3 --out $C/humaneval.jsonl
# phase D
step $PY bench/ergo_eval.py gsm8k --n 200 --chat-kwargs '{"enable_thinking": false}' --out $Dd/gsm8k_nothink.jsonl
for len in 32000 64000 120000; do
  step $PY bench/ergo_eval.py needle --n 10 --len $len --seed $len --concurrency 1 --out $Dd/needle_$len.jsonl
done
# phase F: agent sessions, 15-minute runs measured from minute 3
for s in 4 8 16; do
  step $PY bench/agentload.py --replicas http://localhost:8000 --model Amazon-FMR/Ergo --tokenizer Amazon-FMR/Ergo \
    --sessions $s --routing sticky --duration 900 --warmup 180 --seed $((500+s)) --out $F/s$s
done
kill $SMI
echo PHASE_CDF_DONE >> $L
