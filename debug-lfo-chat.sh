#!/usr/bin/env bash
# debug-lfo-chat.sh — диагностика: почему первый chat роняет engine-поток.
#
# Запуско́ть вручную (нужна свободная карта!):
#   ~/ai-models/MAD-FWSP/debug-lfo-chat.sh
#
# Два прогона: (1) обычный конфиг, (2) --spec 0 (без MTP-drafts — блок
# 2026-12-04 предупреждал при старте). Полный backtrace + MAD_VERIFY=1.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
SRV_BIN="$HERE/vendor/MAD-Engine/target/release/amd-engine-server"
M="${M:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf}"
PLEGG="${PLEGG:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg}"
PORT="${PORT:-18093}"
D="$HERE/logs/debug-chat-$(date +%Y%m%d-%H%M%S)"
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

chat_probe() { # $1 = метка прогона
    local tag="$1"
    local body="$D/chat-$tag.json"
    local code
    code=$(curl -s -m 600 -w '%{http_code}' -o "$body" "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"Скажи одно слово: привет"}],"max_tokens":16,"temperature":0}')
    echo "== chat $tag: HTTP $code"
    echo "-- тело: $(head -c 800 "$body")"
    echo "$code"
}

run_once() { # $1 = метка, остальные = доп. флаги сервера
    local tag="$1"; shift
    echo; echo "########## прогон: $tag ($*) ##########"
    HC_PLAIN=1 RUST_BACKTRACE=full MAD_VERIFY=1 "$SRV_BIN" \
        --model "$M" --ngram "$PLEGG" --fwsp dry-run \
        --fwsp-journal "$D/fwsp-$tag.jsonl" \
        --port "$PORT" --ctx 65536 "$@" \
        >"$D/server-$tag.log" 2>&1 &
    local srv=$!
    # опрашиваем /health до 90 с вместо фиксированного sleep (холодный кэш = медленный старт)
    local up=0
    for i in $(seq 1 90); do
        if ! kill -0 "$srv" 2>/dev/null; then
            echo "сервер упал на ${i}-й секунде; tail server-$tag.log:"; tail -20 "$D/server-$tag.log"
            return 1
        fi
        if curl -s -m 2 -o /dev/null "http://127.0.0.1:$PORT/health"; then up=1; break; fi
        sleep 1
    done
    if (( ! up )); then
        echo "сервер не отвечает на /health за 90 с; tail server-$tag.log:"; tail -20 "$D/server-$tag.log"
        kill "$srv" 2>/dev/null; wait "$srv" 2>/dev/null; sleep 3
        return 1
    fi
    echo "-- сервер готов за ${i} с"
    local code
    code=$(chat_probe "$tag") || true
    echo "-- /fwsp/status: $(curl -s -m 10 "http://127.0.0.1:$PORT/fwsp/status" | head -c 300)"
    echo "-- health: $(curl -s -m 10 "http://127.0.0.1:$PORT/health")"
    kill "$srv" 2>/dev/null; wait "$srv" 2>/dev/null
    sleep 3
    echo "-- server-$tag.log (хвост 40):"; tail -40 "$D/server-$tag.log"
    [[ "$code" == "200" ]]
}

run_once normal || true
run_once spec0 --spec 0 || true

echo
echo "Все логи: $D"
echo "Пришли мне: cat $D/chat-normal.json $D/chat-spec0.json и хвосты server-*.log"