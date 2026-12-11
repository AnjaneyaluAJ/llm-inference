#!/bin/bash
# User decision 2026-12-11 ~02:35 UTC: stop phase H once 30 tasks have finished (partial run, a deviation from amendment 4).
J=/data/tbjobs/tb41_pass1; L=/data/results/ergo/phaseH/phaseH.log
while true; do
  n=$(python3 -c "import json,glob;print(sum(1 for f in glob.glob(\"$J/*/result.json\") if json.load(open(f)).get(\"finished_at\")))" 2>/dev/null || echo 0)
  if [ "$n" -ge 30 ]; then
    echo "[$(date -u +%H:%M:%S)] STOP_AT_30 finished=$n, sending SIGINT to harbor (user decision)" >> $L
    pkill -INT -f "bin/harbor run -p /data/tb41" ; break
  fi
  grep -q PHASE_H_DONE $L && break
  sleep 60
done
