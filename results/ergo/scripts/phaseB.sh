# usage: phaseB.sh <label>   (spec | base) ; GSM8K chat, 1 stream x 40 questions, 8 streams x 200 questions
L=$1; D=/data/results/ergo/phaseB; mkdir -p $D; cd /data/repo
export HF_HOME=/data/hf HF_HUB_OFFLINE=1
curl -s localhost:8000/metrics > $D/${L}.metrics_start.txt
/data/venv/bin/python bench/ergo_eval.py gsm8k --n 40 --concurrency 1 --max-tokens 16384 --out $D/${L}_c1.jsonl >> $D/phaseB.log 2>&1; echo "[$(date -u +%T)] ${L}_c1 rc=$?" >> $D/phaseB.log
/data/venv/bin/python bench/ergo_eval.py gsm8k --n 200 --concurrency 8 --max-tokens 16384 --out $D/${L}_c8.jsonl >> $D/phaseB.log 2>&1; echo "[$(date -u +%T)] ${L}_c8 rc=$?" >> $D/phaseB.log
curl -s localhost:8000/metrics > $D/${L}.metrics_end.txt
echo "PHASE_B_${L}_DONE" >> $D/phaseB.log
