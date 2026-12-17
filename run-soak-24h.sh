#!/usr/bin/env bash
# run-soak-24h.sh — soak сервера с периодическими FWSP-ходами.
#
# По умолчанию 6 часов (релизный гейт v1.0); 24h — опциональный ночной
# прогон на поимку медленных утечек: DURATION_MIN=1440 ./run-soak-24h.sh
#
# Запускается ВРУЧНУЮ в tmux/screen (не из агентной сессии):
#   tmux new -s soak -d ./run-soak-24h.sh
#
# Что делает:
#   * поднимает vendored сервер с --fwsp dry-run на тестовом порту (прод НЕ трогает);
#   * каждые N минут: health + /fwsp/status в лог;
#   * каждые CHAT_EVERY минут: короткий chat-completion (GPU-стабильность),
#     генерирует токены хода → fwsp ple-turn (dry-run) → план в лог;
#   * раз в час: RSS сервера + свободная VRAM-метка в лог;
#   * в конце: итоговая сводка (число ходов, ошибки, health).
#
# Kill-switch: FWSP_AUTO_APPLY=0 — на случай, если кто-то передаст --apply.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
SRV_BIN="$HERE/vendor/MAD-Engine/target/release/amd-engine-server"
M="${M:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf}"
PLEGG="${PLEGG:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg}"
PORT="${PORT:-18093}"
DURATION_MIN="${DURATION_MIN:-360}"           # 6h (ночной прогон: DURATION_MIN=1440)
FWSP_EVERY_MIN="${FWSP_EVERY_MIN:-15}"        # период FWSP-хода
CHAT_EVERY_MIN="${CHAT_EVERY_MIN:-30}"        # период chat-генерации
LOGDIR="${LOGDIR:-$HERE/logs/soak-$(date +%Y%m%d-%H%M%S)}"
URL="http://127.0.0.1:$PORT"

mkdir -p "$LOGDIR"
JOURNAL="$LOGDIR/fwsp-soak.fwsp.jsonl"
LOG="$LOGDIR/soak.log"

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

fail() { log "FAIL: $*"; exit 1; }

[[ -x "$SRV_BIN" ]] || fail "нет $SRV_BIN — соберите: cargo build --release -p server (в vendor/MAD-Engine)"
[[ -f "$M" ]] || fail "нет модели $M"
[[ -f "$PLEGG" ]] || fail "нет plegg $PLEGG"
# жёсткая защита продакшена
if ss -ltn 2>/dev/null | grep -q ":18090 " && [[ "$PORT" == "18090" ]]; then
    fail "порт 18090 — продакшен Qwen4, soak на нём запрещён"
fi

log "soak старт: duration=${DURATION_MIN}m fwsp_every=${FWSP_EVERY_MIN}m chat_every=${CHAT_EVERY_MIN}m port=$PORT"
log "logdir=$LOGDIR"

# Предполёт: должна быть свободна VRAM под загрузку модели (~13.5 GB) —
# иначе первая же chat-итерация уронит движок и soak пройдёт зря.
VRAM_USED=$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | head -1)
VRAM_TOTAL=$(cat /sys/class/drm/card*/device/mem_info_vram_total 2>/dev/null | head -1)
if [[ -n "${VRAM_USED:-}" && -n "${VRAM_TOTAL:-}" ]]; then
    FREE=$(( VRAM_TOTAL - VRAM_USED ))
    log "VRAM: занято $((VRAM_USED/1024/1024)) MiB из $((VRAM_TOTAL/1024/1024)) MiB, свободно $((FREE/1024/1024)) MiB"
    if (( FREE < 15*1024*1024*1024 )); then
        fail "свободно только $((FREE/1024/1024)) MiB VRAM — нужно ≥15360 MiB. Освободите карту (прод-сервер на :18090?) и повторите"
    fi
fi

# 2026-12-17: fused AQ4/AQ8 HC-кернелы готовы (vendor e9fc15c) и быстрее
# unfused-пути (152.5 vs 141.4 tok/s, текст идентичен — test-fused-aq.sh).
# HC_PLAIN больше не выставляется.
RUST_BACKTRACE=1 "$SRV_BIN" --model "$M" --ngram "$PLEGG" \
    --fwsp dry-run --fwsp-journal "$JOURNAL" \
    --port "$PORT" --ctx 65536 \
    >"$LOGDIR/server.log" 2>&1 &
SRV=$!
trap 'log "стоп: kill $SRV"; kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null' EXIT

# Старт: select_plegg при запуске читает весь plegg-сайдкар (~12.8 GB) в RAM,
# GGUF маппится — на холодном page cache это десятки секунд. Фиксированный
# sleep 10 + немедленный chat убил стартующий сервер 2026-12-17 (HTTP 000:
# connection refused, порт ещё не забинден). Поллинг 'listening on' в
# server.log — до 240 с, с мгновенным FAIL если процесс умер.
log "ожидание: сервер слушает (до 240 с; plegg 12.8 GB читается в RAM при старте)..."
T0=$(date +%s)
UP=0
for i in $(seq 1 240); do
    kill -0 "$SRV" 2>/dev/null || { tail -30 "$LOGDIR/server.log" >>"$LOG"; fail "сервер умер при старте (секунда $i)"; }
    if grep -q "listening on" "$LOGDIR/server.log" 2>/dev/null; then UP=1; break; fi
    sleep 1
done
(( UP == 1 )) || { tail -30 "$LOGDIR/server.log" >>"$LOG"; fail "сервер не начал слушать за 240 с"; }
log "сервер PID=$SRV поднялся и слушает за $(( $(date +%s) - T0 )) с"

# DIAG: chat-запрос с полным разбором ответа — если путь Broken, узнаем
# в первую минуту, а не через 30 минут FAIL-ов. До 3 попыток (первый chat
# тянет за собой ленивую загрузку модели; 500 тоже ретраим).
log "diag: пробный chat-запрос (полный разбор)..."
DIAG_BODY="$LOGDIR/diag-chat.json"
CODE=000
for attempt in 1 2 3; do
    # при отказе соединения curl сам печатает 000 через -w — без хвостового
    # echo (иначе код выглядел как '000000'); || true лишь гасит rc
    CODE=$(curl -s -m 600 -w '%{http_code}' -o "$DIAG_BODY" "$URL/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"Скажи одно слово: привет"}],"max_tokens":16,"temperature":0}' \
        2>>"$LOG" || true)
    [[ -z "$CODE" ]] && CODE=000
    [[ "$CODE" == "200" ]] && break
    log "diag: попытка $attempt — HTTP $CODE"
    if (( attempt < 3 )); then
        kill -0 "$SRV" 2>/dev/null || { tail -30 "$LOGDIR/server.log" >>"$LOG"; fail "сервер умер во время diag"; }
        sleep 15
    fi
done
log "diag: HTTP $CODE"
if [[ "$CODE" != "200" ]]; then
    log "diag: Тело ответа:"; head -c 2000 "$DIAG_BODY" >>"$LOG" 2>/dev/null || true
    log "diag: хвост server.log:"; tail -30 "$LOGDIR/server.log" >>"$LOG"
    fail "пробный chat-запрос упал (HTTP $CODE) — см. $LOGDIR/diag-chat.json"
fi
TOK=$(grep -o '"completion_tokens":[0-9]*' "$DIAG_BODY" | head -1 || true)
log "diag: ok ($TOK) — сервер и модель живы, старт soak-цикла"
NEXT_CHAT=$(( $(date +%s) + CHAT_EVERY_MIN * 60 ))

FWSP_N=0; CHAT_N=0; ERR_N=0; HEALTH_FAIL_STREAK=0
END=$(( $(date +%s) + DURATION_MIN * 60 ))
NEXT_FWSP=$(date +%s); NEXT_CHAT=$(( $(date +%s) + 60 )); NEXT_HR=$(( $(date +%s) + 3600 ))

while [[ $(date +%s) -lt $END ]]; do
    sleep 30
    NOW=$(date +%s)

    # watchdog: если сервер умер — сразу стоп с хвостом лога (не молчать часами)
    if ! kill -0 "$SRV" 2>/dev/null; then
        tail -30 "$LOGDIR/server.log" >>"$LOG"
        fail "сервер умер — см. $LOGDIR/server.log"
    fi

    # health каждый цикл (дёшево); 20 подряд отказов = сервер в отказе, стоп
    HC=$(curl -s -m 10 -w '%{http_code}' -o "$LOGDIR/.health-last" "$URL/health" 2>>"$LOG" || echo "000")
    if [[ "$HC" == "200" ]]; then
        HEALTH_FAIL_STREAK=0
    else
        HEALTH_FAIL_STREAK=$((HEALTH_FAIL_STREAK + 1))
        ERR_N=$((ERR_N + 1))
        log "health FAIL #$HEALTH_FAIL_STREAK подряд (HTTP $HC, всего $ERR_N)"
        if (( HEALTH_FAIL_STREAK >= 20 )); then
            tail -30 "$LOGDIR/server.log" >>"$LOG"
            fail "health отказывает 20 циклов подряд — сервер в отказе, см. $LOGDIR/server.log"
        fi
    fi

    if [[ $NOW -ge $NEXT_FWSP ]]; then
        NEXT_FWSP=$((NOW + FWSP_EVERY_MIN * 60))
        FWSP_N=$((FWSP_N + 1))
        TOKENS="10,255,30,10,255,30,10,255,30,10,255,30,10,255,30"  # детерминированный паттерн
        if "$HERE/target/release/fwsp" ple-turn "$PLEGG" --tokens "$TOKENS" \
            >>"$LOGDIR/fwsp-turns.log" 2>>"$LOG"; then
            log "fwsp-ход #$FWSP_N: ok (dry-run)"
        else
            ERR_N=$((ERR_N + 1)); log "fwsp-ход #$FWSP_N: FAIL"
        fi
        curl -sf -m 10 "$URL/fwsp/status" >>"$LOGDIR/fwsp-status.jsonl" 2>>"$LOG" \
            || { ERR_N=$((ERR_N + 1)); log "fwsp/status FAIL"; }
    fi

    if [[ $NOW -ge $NEXT_CHAT ]]; then
        NEXT_CHAT=$((NOW + CHAT_EVERY_MIN * 60))
        CHAT_N=$((CHAT_N + 1))
        R="$LOGDIR/chat-$CHAT_N.json"
        CODE=$(curl -s -m 300 -w '%{http_code}' -o "$R" "$URL/v1/chat/completions" \
            -H 'Content-Type: application/json' \
            -d '{"messages":[{"role":"user","content":"Скажи одно слово: привет"}],"max_tokens":16,"temperature":0}' \
            2>>"$LOG" || echo "000")
        if [[ "$CODE" == "200" ]]; then
            TOK=$(grep -o '"completion_tokens":[0-9]*' "$R" | head -1 || true)
            log "chat #$CHAT_N: ok ($TOK)"
        else
            ERR_N=$((ERR_N + 1))
            log "chat #$CHAT_N: FAIL HTTP $CODE; тело: $(head -c 500 "$R" 2>/dev/null)"
        fi
    fi

    if [[ $NOW -ge $NEXT_HR ]]; then
        NEXT_HR=$((NOW + 3600))
        RSS=$(ps -o rss= -p "$SRV" 2>/dev/null || echo 0)
        log "час: RSS=${RSS} KiB, fwsp=$FWSP_N chat=$CHAT_N err=$ERR_N"
    fi
done

log "soak финиш: fwsp=$FWSP_N chat=$CHAT_N err=$ERR_N; логи в $LOGDIR"
[[ $ERR_N -eq 0 ]] && log "ИТОГ: PASS (0 ошибок)" || log "ИТОГ: FAIL ($ERR_N ошибок)"