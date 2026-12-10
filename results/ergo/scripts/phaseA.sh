# Phase A: speed on step 4g config (docs/ergo_h100_plan.md amendment 1)
D=/data/results/ergo/phaseA; mkdir -p $D; cd /data/repo
export HF_HOME=/data/hf HF_HUB_OFFLINE=1
cp /data/results/ergo/fit/step4g/args.txt $D/server_args.txt
nvidia-smi --query-gpu=timestamp,index,power.draw,memory.used,utilization.gpu --format=csv -l 1 > $D/gpu.csv &
SMI=$!
run() { # name prompt conc nreq seed
  echo "[$(date -u +%H:%M:%S)] start $1" >> $D/phaseA.log
  /data/venv/bin/python bench/loadgen.py --model Amazon-FMR/Ergo --tokenizer Amazon-FMR/Ergo --prompt-len $2 \
    --output-len 1024 --concurrency $3 --num-requests $4 --warmup $3 --seed $5 --out $D/$1 >> $D/phaseA.log 2>&1
  echo "[$(date -u +%H:%M:%S)] end $1" >> $D/phaseA.log
}
run p1k_c1 1000 1 24 101
run p1k_c8 1000 8 120 102
run p1k_c32 1000 32 320 103
run p32k_c1 32000 1 10 104
run p32k_c2 32000 2 16 105
run p32k_c4 32000 4 24 106
kill $SMI
echo PHASE_A_DONE >> $D/phaseA.log
