#!/usr/bin/env bash
# LFO-58B oracle parity: GPU decode vs the MAD-Engine CPU reference oracle
# (vendor crates/engine/tests/e2e.rs::greedy_vs_reference — teacher-forced oracle,
# per-step argmax / KL / logits rel-L2; acceptance: rel-L2 < 0.5%, no wrong argmax).
# The oracle is the engine's own reference crate (Act::F32, F16 KV like the GPU cache) —
# same role as the planned candle oracle, but battle-tested against production Qwen4.
# Logs: logs/parityN.log (persistent disk). GPU required (~13.5 GB VRAM free).
set -u
ENGINE_DIR="$HOME/ai-models/MAD-FWSP/vendor/MAD-Engine"
LOG_DIR="$HOME/ai-models/MAD-FWSP/logs"
N=${PARITY_N:-64}
# bump the number for a fresh log
LOG="$LOG_DIR/parity1.log"
mkdir -p "$LOG_DIR"

# Stop a stale TEST server on port 18091 only. NEVER touch port 18090 (production Qwen4).
OLD_PID=$(ss -ltnp 2>/dev/null | grep ':18091 ' | grep -oP 'pid=\K[0-9]+' | head -1)
if [ -n "$OLD_PID" ]; then
  echo "killing stale test server on :18091 (pid $OLD_PID); production :18090 is NOT touched"
  kill "$OLD_PID" 2>/dev/null
  sleep 2
fi

cd "$ENGINE_DIR"
export AMD_ENGINE_MODEL="$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf"
export HC_PLAIN=1          # same unfused HC path as the server runs
export E2E_N="$N"
echo "parity: E2E_N=$N, model=$AMD_ENGINE_MODEL, log=$LOG"
cargo test -p engine --release --test e2e greedy_vs_reference -- --ignored --nocapture 2>&1 | tee "$LOG"