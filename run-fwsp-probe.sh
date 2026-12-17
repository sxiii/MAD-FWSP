#!/usr/bin/env bash
# run-fwsp-probe.sh — диагностический зонд «доходит ли nudge до logits».
#
# Зачем: демо показало, что даже engine-accurate адресация + live reload
# (HTTP 200, patched) не меняют greedy-вывод. Гипотезы: (а) возмущение
# слишком слабое для argmax; (б) вклад PLE структурно не влияет. Зонд
# отвечает лестницей интенсивности: один и тот же loop-кейс, план
# ple-turn --loop --blend 1.0 с --scale ∈ {1, 4, 16, 64}, каждый шаг
# отдельно apply → ple-reload (тело ответа в лог!) → генерация → diff →
# revert. Первый scale, при котором текст изменился, = порог эффекта;
# ни один — структурная проблема (копать gather/gate).
#
# Требования: свободная VRAM ≥15 GiB (прод-сервер :18090 должен быть
# остановлен ВЛАДЕЛЬЦЕМ — скрипт его не трогает), порт 18093 свободен.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
FWSP="$HERE/target/release/fwsp"
SRV_BIN="$HERE/vendor/MAD-Engine/target/release/amd-engine-server"
URL="http://127.0.0.1:18093"
M="${M:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf}"
PLEGG="${PLEGG:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg}"
PORT="${PORT:-18093}"
URL="http://127.0.0.1:$PORT"
SCALES="${SCALES:-1 4 16 64}"
MAX_TOKENS="${MAX_TOKENS:-256}"
PROMPT="${PROMPT:-Repeat after me: the cat sits on the mat. The cat sits on the mat. The cat sits on the mat.}"

VRAM_USED="$(awk '{printf "%.0f", $1/1073741824}' /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | head -1)"
if [[ -n "$VRAM_USED" && "$VRAM_USED" -gt 9 ]]; then
    echo "probe: VRAM занята ${VRAM_USED} GiB — остановите прод-сервер (вручную!) и повторите" >&2
    exit 1
fi

D="$HERE/logs/fwsp-probe-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$D"
SRV_PID=""
cleanup() { [[ -n "$SRV_PID" ]] && kill "$SRV_PID" 2>/dev/null || true; }
trap cleanup EXIT

log() { echo "$@" | tee -a "$D/summary.txt"; }
log "[probe] зонд интенсивности: scales=[$SCALES], порт=$PORT"
log "[probe] logdir=$D"

log "-- копия plegg в песочницу"
cp "$PLEGG" "$D/sandbox.plegg"
SHA0="$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)"

log "-- сервер (песочный plegg, --fwsp dry-run)"
RUST_BACKTRACE=1 "$SRV_BIN" --model "$M" --ngram "$D/sandbox.plegg" \
    --fwsp dry-run --fwsp-journal "$D/fwsp.jsonl" \
    --port "$PORT" --ctx 65536 >"$D/server.log" 2>&1 &
SRV_PID=$!
for i in $(seq 1 240); do
    grep -q "listening on" "$D/server.log" 2>/dev/null && break
    kill -0 "$SRV_PID" 2>/dev/null || { log "FAIL: сервер умер при старте"; tail -5 "$D/server.log"; exit 1; }
    sleep 1
done
grep -q "listening on" "$D/server.log" || { log "FAIL: сервер не слушает за 240 с"; exit 1; }
log "[probe] сервер слушает"

gen() { # gen <outfile> — генерация loop-кейса, temp 0 (как в демо: content+reasoning)
    curl -s -m 600 -X POST "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$(python3 -c '
import json,sys
print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":int(sys.argv[2]),"temperature":0}))' "$PROMPT" "$MAX_TOKENS")" \
    >"$1"
    python3 -c 'import json,sys; m=json.load(open(sys.argv[1]))["choices"][0]["message"]; print((m.get("content") or "")+(m.get("reasoning_content") or ""))' "$1" >"$1.txt"
    local cn
    cn=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["usage"]["prompt_tokens_details"]["cached_tokens"])' "$1" 2>/dev/null || echo "?")
    log "[probe] $(basename "$1"): cached_tokens=$cn"
}

# КРИТИЧНО: движок держит состояние последовательностей (KV+чекпоинты+PLE-conv)
# и повторный одинаковый запрос проигрывает префикс из кэша (usage.cache_n>0) —
# генерация идёт по СТАРОМУ нетронутому состоянию. Каждый замер обязан быть
# на свежем движке: POST /unload освобождает состояние, следующий chat
# грузит модель заново (gather из живой таблицы — уже запатченной).
unload() { curl -s -m 180 -X POST "$URL/unload" >/dev/null; }

log "== baseline"
gen "$D/base.json"
IDS="$(curl -s -m 30 -X POST "$URL/tokenize" -H 'Content-Type: application/json' \
    -d "$(python3 -c 'import json,sys; print(json.dumps({"content": sys.argv[1] + " " + open(sys.argv[2]).read()}))' "$PROMPT" "$D/base.json.txt")" \
    | python3 -c 'import json,sys; print(",".join(map(str, json.load(sys.stdin)["tokens"])))')"
log "[probe] токенов: $(echo "$IDS" | tr ',' '\n' | wc -l)"

FIRST_DIFF=""
for S in $SCALES; do
    log "== шаг scale=$S"
    "$FWSP" ple-turn "$D/sandbox.plegg" --tokens "$IDS" --loop --blend 1.0 --scale "$S" \
        --model "$M" >"$D/plan-$S.json" 2>"$D/plan-$S.err"
    "$FWSP" ple-apply "$D/plan-$S.json" --journal "$D/fwsp.jsonl" >>"$D/summary.txt" 2>&1
    RV="$(curl -s -m 60 -X POST "$URL/admin/ple-reload" -H 'Content-Type: application/json' \
        -d "$(python3 -c 'import json,sys; p=json.load(open(sys.argv[1])); print(json.dumps({"rows":[o["row"] for o in p["ops"]]}))' "$D/plan-$S.json")")"
    log "[probe] ple-reload($S): $RV"
    case "$RV" in *'"ok":true'*) ;; *) log "FAIL: reload не прошёл — зонд бессмысленен"; exit 1;; esac
    unload                       # свежее состояние: генерация НЕ по кэшу префикса
    gen "$D/step-$S.json"
    if cmp -s "$D/base.json.txt" "$D/step-$S.json.txt"; then
        log "[probe] scale=$S: вывод ИДЕНТИЧЕН baseline"
    else
        log "[probe] scale=$S: вывод ИЗМЕНИЛСЯ"
        diff <(head -c 400 "$D/base.json.txt") <(head -c 400 "$D/step-$S.json.txt") | head -8 || true
        [[ -z "$FIRST_DIFF" ]] && FIRST_DIFF="$S"
    fi
    # откат шага: /fwsp/revert (оригинальные байты из журнала) + reload в живую
    RV2="$(curl -s -m 60 -X POST "$URL/fwsp/revert" -H 'Content-Type: application/json' -d '{}')"
    ROWS="$(python3 -c 'import json,sys; print(json.dumps({"rows": json.load(sys.stdin).get("rows", [])}))' <<< "$RV2")"
    curl -s -m 60 -X POST "$URL/admin/ple-reload" -H 'Content-Type: application/json' -d "$ROWS" >/dev/null
done

# revert через журнал → побайтовый sha
curl -s -m 60 -X POST "$URL/fwsp/revert" -H 'Content-Type: application/json' -d '{}' >"$D/revert.json"
ROWS="$(python3 -c 'import json,sys; print(json.dumps({"rows": json.load(open(sys.argv[1]))["rows"]}))' "$D/revert.json")"
curl -s -m 60 -X POST "$URL/admin/ple-reload" -H 'Content-Type: application/json' -d "$ROWS" >/dev/null
SHA_RV="$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)"
[[ "$SHA_RV" == "$SHA0" ]] && log "[probe] после revert песочница == исходная" || log "FAIL: sha не сошёлся"

if [[ -z "$FIRST_DIFF" ]]; then
    log "ИТОГ: ни один scale ($SCALES) не изменил вывод → структурная проблема (gather/gate), не интенсивность"
else
    log "ИТОГ: первый изменившийся scale = $FIRST_DIFF → эффект есть, вопрос калибровки интенсивности"
fi
log "[probe] артефакты: $D"