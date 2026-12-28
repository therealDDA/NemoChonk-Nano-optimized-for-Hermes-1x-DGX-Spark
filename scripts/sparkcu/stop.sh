#!/usr/bin/env bash
# Stop the spark.cu server started by start.sh (its own pid only).
R=${SPARKCU_HOME:-$HOME/sparkcu}; P=$(cat "$R/server.pid" 2>/dev/null)
[ -n "$P" ] && [ "$(readlink /proc/$P/exe 2>/dev/null)" = "$R/src/build/spark-cu" ] || { echo "not running"; exit 0; }
kill $P; for i in $(seq 20); do [ -d /proc/$P ] || { echo stopped; exit 0; }; sleep 1; done; kill -9 $P; echo killed
