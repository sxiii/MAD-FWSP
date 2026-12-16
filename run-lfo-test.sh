#!/usr/bin/env bash
# LFO-58B coherence smoke test: 5-prompt loop with full fault diagnostics.
# Logs go to ~/ai-models/MAD-FWSP/logs/ (persistent disk), NOT /tmp (tmpfs, wiped on reboot).
# Run from an SSH session so a MODE1 GPU reset killing the desktop doesn't lose the run.
set -u
ENGINE_DIR="$HOME/ai-models/MAD-FWSP/vendor/MAD-Engine"
LOG_DIR="$HOME/ai-models/MAD-FWSP/logs"
LOG="$LOG_DIR/lfo-test25.log"
mkdir -p "$LOG_DIR"

# MAD_SYNC=1 (per-dispatch serialized submission) is the fault-attribution mode; it changes
# semantics (host writes land after the recorded dispatches ran), so it is opt-in: `./run-lfo-test.sh sync`
SYNC_ARG="${1:-}"
SYNC_ENV=""
if [ "$SYNC_ARG" = "sync" ]; then SYNC_ENV="MAD_SYNC=1"; fi

# Verbose kernel trace is OFF by default (it drowns the answers); opt-in: `KTRACE=1 ./run-lfo-test.sh`
KTRACE_ENV=""
if [ "${KTRACE:-0}" = "1" ]; then KTRACE_ENV="MAD_KTRACE=1"; fi

# Stop a stale TEST server on port 18091 only. NEVER touch port 18090 (production Qwen4).
OLD_PID=$(ss -ltnp 2>/dev/null | grep ':18091 ' | grep -oP 'pid=\K[0-9]+' | head -1)
if [ -n "$OLD_PID" ]; then
  echo "killing stale test server on :18091 (pid $OLD_PID); production :18090 is NOT touched"
  kill "$OLD_PID" 2>/dev/null
  sleep 2
fi

cd "$ENGINE_DIR"
# PLEGG=1 — serve from the FWSP sidecar mirror instead of the bundled table (GGUF stays pristine)
NGRAM_ARG=""
if [ "${PLEGG:-0}" = "1" ]; then
  NGRAM_ARG="--ngram $HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg"
  echo "PLEGG mode: host table = LFO-58B-MAD.plegg (owned mirror)"
fi
HC_PLAIN=1 MAD_VERIFY=1 $KTRACE_ENV $SYNC_ENV ./target/release/amd-engine-server \
  --model "$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf" $NGRAM_ARG \
  --preload --host 0.0.0.0 --port 18091 --ctx 16384 2>&1 | tee "$LOG" &
SERVER_PID=$!

echo "server pid $SERVER_PID, log: $LOG"
echo "waiting for the server to load the model..."
# Wait for the model to actually be loaded: /health answers 200 already while the
# model is still lazy-loading ("loaded": false) — a request then races the load and
# comes back as an error JSON (this was the 'PARSE ERROR: choices' on prompt #1).
for i in $(seq 1 180); do
  if curl -s http://127.0.0.1:18091/health 2>/dev/null | grep -q '"loaded":true'; then break; fi
  sleep 1
done
if ! curl -s http://127.0.0.1:18091/health 2>/dev/null | grep -q '"loaded":true'; then
  echo "SERVER NOT LOADED after 180s; see $LOG"; exit 1
fi

# 5-prompt coherence battery: EN one-word, RU arithmetic, creative, explanatory,
# longer RU instruction-following. Reasoning model -> generous max_tokens.
ask() { # <label> <max_tokens> <json-escaped content>
  local label="$1" maxtok="$2" content="$3"
  echo
  echo "=== [$label] ==="
  local t0 t1
  t0=$(date +%s.%N)
  local resp
  resp=$(curl -s http://127.0.0.1:18091/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$content\"}],\"max_tokens\":$maxtok,\"temperature\":0}")
  t1=$(date +%s.%N)
  echo "$resp" | python3 -c '
import json,sys
raw = sys.stdin.read()
try:
    r = json.loads(raw)
    m = r["choices"][0]["message"]
    rc = (m.get("reasoning_content") or "").strip()
    c = (m.get("content") or "").strip()
    u = r.get("usage", {}); t = r.get("timings", {})
    if rc: print("--- reasoning:", rc[:600])
    print("--- answer:", c[:600] if c else "(empty — hit length limit during reasoning?)")
    print("--- finish:", r["choices"][0].get("finish_reason"),
          "| tokens:", u.get("completion_tokens"),
          "| tok/s:", round(t.get("predicted_per_second", 0), 1),
          "| prefill tok/s:", round(t.get("prompt_per_second", 0), 1))
except Exception as e:
    print("PARSE ERROR:", e)
    print("--- raw response:", raw[:400] if raw else "(empty)")
'
  echo "--- wall: $(echo "$t1 $t0" | awk '{printf "%.1fs", $1-$2}')"
}

ask "en-one-word" 64 "Say hello in exactly one word."
ask "ru-arithmetic" 128 "Сколько будет 17 умножить на 23? Ответь только числом."
ask "en-creative" 256 "Write a short haiku about the sea."
ask "en-explain" 256 "Explain in two sentences why the sky is blue."
ask "ru-instruction" 256 "Перечисли три крупнейших океана Земли в порядке уменьшения площади. Ответь коротким списком."

echo
echo "done. Server still running (pid group above) — Ctrl-C or kill when finished."
echo "log: $LOG"
echo "log tail:"
tail -5 "$LOG"