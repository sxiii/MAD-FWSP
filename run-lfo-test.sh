#!/usr/bin/env bash
# LFO-58B smoke test with full fault diagnostics.
# Logs go to ~/ai-models/MAD-FWSP/logs/ (persistent disk), NOT /tmp (tmpfs, wiped on reboot).
# Run from an SSH session so a MODE1 GPU reset killing the desktop doesn't lose the run.
set -u
ENGINE_DIR="$HOME/ai-models/MAD-FWSP/vendor/MAD-Engine"
LOG_DIR="$HOME/ai-models/MAD-FWSP/logs"
LOG="$LOG_DIR/ktrace22.log"
mkdir -p "$LOG_DIR"

# MAD_SYNC=1 (per-dispatch serialized submission) is the fault-attribution mode; it changes
# semantics (host writes land after the recorded dispatches ran), so it is opt-in: `./run-lfo-test.sh sync`
SYNC_ARG="${1:-}"
SYNC_ENV=""
if [ "$SYNC_ARG" = "sync" ]; then SYNC_ENV="MAD_SYNC=1"; fi

cd "$ENGINE_DIR"
HC_PLAIN=1 MAD_KTRACE=1 MAD_VERIFY=1 $SYNC_ENV ./target/release/amd-engine-server \
  --model "$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf" \
  --host 0.0.0.0 --port 18091 --ctx 16384 2>&1 | tee "$LOG" &
SERVER_PID=$!

echo "server pid $SERVER_PID, log: $LOG"
echo "waiting for the server to load the model..."
for i in $(seq 1 120); do
  if curl -s -o /dev/null http://127.0.0.1:18091/health 2>/dev/null; then break; fi
  sleep 1
done

echo "sending test request..."
curl -s http://127.0.0.1:18091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in exactly one word."}],"max_tokens":16,"temperature":0}'
echo
echo "done; log tail:"
tail -5 "$LOG"