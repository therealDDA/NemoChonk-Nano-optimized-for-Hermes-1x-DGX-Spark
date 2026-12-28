#!/usr/bin/env bash
# memguard.sh PID MIN_GIB: kills only that spark.cu process if free memory drops under MIN_GIB, so the Spark does not freeze.
P=$1; MIN=${2:-10}; R=${SPARKCU_HOME:-$HOME/sparkcu}; BIN=$R/src/build/spark-cu; LOG=$R/logs/memguard.log; low=999999
sleep 1
while [ -d /proc/$P ]; do
  a=$(awk '/^MemAvailable/{print int($2/1024)}' /proc/meminfo)
  [ "$a" -lt $((low-256)) ] && { low=$a; echo "$(date -u '+%F %T') low avail=${a}MB" >> "$LOG"; }
  [ "$a" -lt $((MIN*1024)) ] && [ "$(readlink /proc/$P/exe)" = "$BIN" ] && { kill -9 $P; echo "$(date -u '+%F %T') KILLED avail=${a}MB" >> "$LOG"; }
  sleep 0.25
done
