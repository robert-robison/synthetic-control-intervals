#!/bin/bash
# Run the jobs in a queue file, keeping at most N running at once.
#
#   scripts/runqueue.sh logs/sweep_light.txt logs/sweep_light_N
#
# Pops jobs from the top of the queue file and re-reads the cap file every
# minute, so both the order and the concurrency can be edited while it runs.
# Exits when the queue is empty and its last job has finished.
cd "$(dirname "$0")/.."
queue=$1; capfile=$2
while true; do
  n=$(cat "$capfile" 2>/dev/null || echo 2)
  running=$(jobs -rp | wc -l)
  if [ "$running" -lt "$n" ]; then
    line=$(head -n 1 "$queue")
    if [ -z "$line" ]; then
      [ "$running" -eq 0 ] && { echo "QUEUE_DONE $(date)"; exit 0; }
    else
      sed -i '1d' "$queue"
      echo "$(date '+%F %T') start: ${line:0:150}"
      bash -c "$line" &
      sleep 15   # stagger starts
      continue
    fi
  fi
  sleep 60
done
