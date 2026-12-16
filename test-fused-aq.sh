#!/usr/bin/env bash
# test-fused-aq.sh — проверка fused AQ8-кернелов HC-миксера (без HC_PLAIN).
#
# Сравнивает greedy-вывод (temperature 0) двух запусков одного и того же
# сервера: (1) HC_PLAIN=1 — unfused-путь (эталон, проверен ранее),
# (2) без HC_PLAIN — новый fused-путь с AQ8-кернелами.
# Критерий: идентичный текст + скорость fused не хуже plain.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
SRV_BIN="$HERE/vendor/MAD-Engine/target/release/amd-engine-server"
M="${M:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf}"
PLEGG="${PLEGG:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg}"
PORT="${PORT:-18093}"
D="$HERE/logs/fused-aq-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$D"

VRAM_USED=$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | head -1)
VRAM_TOTAL=$(cat /sys/class/drm/card*/device/mem_info_vram_total 2>/dev/null | head -1)
if [[ -n "${VRAM_USED:-}" && -n "${VRAM_TOTAL:-}" ]]; then
    FREE=$(( VRAM_TOTAL - VRAM_USED ))
    echo "VRAM свободно: $((FREE/1024/1024)) MiB"
    if (( FREE < 15*1024*1024*1024 )); then
        echo "FAIL: нужно ≥15 GiB свободно — останови прод (:18090) и повтори"
        exit 1
    fi
fi

BODY='{"messages":[{"role":"user","content":"Напиши одно предложение о зиме."},{"role":"assistant","content":"Хорошо"},{"role":"user","content":"А теперь о лете."}],"max_tokens":48,"temperature":0}'

run_once() { # $1 = метка, $2.. = env-префиксы
    local tag="$1"; shift
    echo; echo "########## прогон: $tag ($*) ##########"
    env "$@" RUST_BACKTRACE=1 "$SRV_BIN" \
        --model "$M" --ngram "$PLEGG" --fwsp dry-run \
        --fwsp-journal "$D/fwsp-$tag.jsonl" \
        --port "$PORT" --ctx 65536 \
        >"$D/server-$tag.log" 2>&1 &
    local srv=$!
    local up=0
    for i in $(seq 1 90); do
        if ! kill -0 "$srv" 2>/dev/null; then
            echo "сервер упал на ${i}-й секунде; tail:"; tail -20 "$D/server-$tag.log"; return 1
        fi
        curl -s -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" && { up=1; break; }
        sleep 1
    done
    (( up )) || { echo "нет ответа /health за 90 с"; kill "$srv" 2>/dev/null; return 1; }
    local code
    code=$(curl -s -m 600 -w '%{http_code}' -o "$D/chat-$tag.json" \
        "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$BODY")
    echo "== chat $tag: HTTP $code"
    kill "$srv" 2>/dev/null; wait "$srv" 2>/dev/null; sleep 3
    [[ "$code" == "200" ]]
}

run_once plain HC_PLAIN=1 || { echo "PLAIN-прогон провалился"; exit 1; }
run_once fused || { echo "FUSED-прогон провалился — см. $D/server-fused.log"; exit 1; }

echo
echo "== Сравнение текста =="
python3 - "$D" << 'EOF'
import json, sys
d = sys.argv[1]
def body(tag):
    with open(f"{d}/chat-{tag}.json") as f: return json.load(f)
a, b = body("plain"), body("fused")
ta = a["choices"][0]["message"].get("content","") + a["choices"][0]["message"].get("reasoning_content","")
tb = b["choices"][0]["message"].get("content","") + b["choices"][0]["message"].get("reasoning_content","")
print("plain text:", repr(ta[:200]))
print("fused text:", repr(tb[:200]))
print("TEXT IDENTICAL" if ta == tb else "TEXT DIFFERS (не обязательно баг: другой порядок сумм, но при greedy должно совпадать)")
for tag, r in (("plain", a), ("fused", b)):
    t = r["timings"]
    print(f"{tag}: {t['predicted_per_second']:.1f} tok/s, ttft {t['ttft_ms']:.1f} ms, round median {t['round_ms']['median']:.2f} ms")
EOF
echo
echo "Логи: $D"