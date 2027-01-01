#!/usr/bin/env bash
# Serve NemoChonk-Nano (Obliterated v4) on spark.cu + EAGLE-3 on one DGX Spark, tuned for Hermes (32 slots).
# The GPU must be free (stop vLLM first: ./scripts/stop.sh).
# Env overrides:
#   MODEL_DIR  HOST=0.0.0.0  PORT=8888  NAME=nemochonk-nano
#   KV=5242880 (5.24M FP8 KV tokens: 20x 256K chats; raise to 6291456 for 6x 1M chats)
#   MAXBATCH=32  BATCH_MTP=32  PROFILE=v10-crown|v10-lossless
#   CHUNK=16384  GUARD_MIN=10 (GiB)  THINK_GUARD=1 (default: on; set 0 for --no-think-guard)  EXTRA="more engine flags"
# There is no login on the port. Keep it on a network you trust.
set -uo pipefail
R=${SPARKCU_HOME:-$HOME/sparkcu}; BIN=$R/src/build/spark-cu; HERE=$(cd "$(dirname "$0")" && pwd)
MODEL_DIR=${MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Obliterated}; HOST=${HOST:-0.0.0.0}; PORT=${PORT:-8888}
[ -x "$BIN" ] || { echo "no engine at $BIN, run ./scripts/sparkcu/install.sh"; exit 1; }
[ -f "$MODEL_DIR/params.json" ] || { echo "no model at $MODEL_DIR"; exit 1; }
[ "$(readlink "/proc/$(cat "$R/server.pid" 2>/dev/null)/exe" 2>/dev/null)" = "$BIN" ] && { echo "already running, use stop.sh first"; exit 1; }
a=$(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$a" -ge 85 ] || { echo "only $a GiB available, need 85+. Is another model running?"; exit 1; }
LOG=$R/logs/server_$(date -u +%Y%m%d_%H%M%S).log; ln -sfn "$LOG" "$R/logs/server_latest.log"
TG_FLAG=()
[ "${THINK_GUARD:-1}" = "0" ] && TG_FLAG=(--no-think-guard)
# --w1-bitplane-inplace keeps one copy of the expert weights and saves about 21 GiB.
SPARK_PREFILL_CHUNK=${CHUNK:-16384} setsid nohup choom -n 900 -- "$BIN" --model "$MODEL_DIR" --serve --host "$HOST" --port "$PORT" \
  --served-model-name "${NAME:-nemochonk-nano}" --max-batch "${MAXBATCH:-32}" --max-seq 1048576 --kv-tokens "${KV:-5242880}" \
  --preset "${PROFILE:-v10-crown}" --mtp 4 --batch-mtp "${BATCH_MTP:-32}" --eagle3-mtp "$R/models/eagle3_v10_crown.safetensors" \
  --w1-bitplane-inplace --no-global-sam "${TG_FLAG[@]}" ${EXTRA:-} > "$LOG" 2>&1 < /dev/null &
P=$!; echo $P > "$R/server.pid"; sleep 1
setsid nohup "$HERE/memguard.sh" "$P" "${GUARD_MIN:-10}" > /dev/null 2>&1 < /dev/null &
for i in $(seq 1 600); do
  curl -sf -m 2 "http://127.0.0.1:$PORT/v1/models" > /dev/null && { echo "ready on :$PORT after $i s"; exit 0; }
  [ -d /proc/$P ] || { echo "it died, end of $LOG:"; tail -20 "$LOG"; exit 1; }; sleep 1
done; echo "not ready after 10 min, see $LOG"; exit 1
