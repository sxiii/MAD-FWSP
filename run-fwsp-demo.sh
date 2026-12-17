#!/usr/bin/env bash
# run-fwsp-demo.sh — «увидеть, как работает FWSP»: зацикливание → nudge → затухание.
#
# В отличие от run-e4-ab.sh (20 спокойных промптов, цель — безопасность:
# nudge НЕ возмущает несвязанные генерации), здесь цель обратная — найти
# промпты, которые реально зацикливают модель при greedy-декодировании,
# сделать по ним FWSP-ход и измерить, упал ли rep_rate.
#
# Цепочка (на САНДБОКС-копии plegg, боевой sidecar не трогается):
#   1. сервер + песочный plegg (--fwsp dry-run)
#   2. canary baseline
#   3. ФАЗА A: батарея loop-промптов → rep_rate ДО, выбираем худший
#   4. ФАЗА B: tokenize худшего (промпт+генерация) → ple-turn --loop
#      --blend 0.5 --model <gguf> (engine-accurate PLE-hash row targeting)
#      → ple-apply → ple-reload
#   5. ФАЗА C: та же батарея → rep_rate ПОСЛЕ; сравнение по промптам
#   6. canary compare (гейт: контрольные промпты не задеты)
#   7. /fwsp/revert {} → ple-reload → sha256 == исходный; cleanup
#
# Честность: FWSP — эксперимент. Если rep_rate не упал — скрипт это
# покажет цифрами и текстами ДО/ПОСЛЕ, это результат, а не поломка.
#
# Запуск: вручную, нужна свободная карта ≥15 GiB (прод на :18090 остановлен):
#   ~/ai-models/MAD-FWSP/run-fwsp-demo.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
FWSP="$HERE/target/release/fwsp"
REP="$HERE/target/release/repetition"
SRV_BIN="$HERE/vendor/MAD-Engine/target/release/amd-engine-server"
M="${M:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf}"
PLEGG="${PLEGG:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg}"
PORT="${PORT:-18093}"
MAX_TOKENS="${MAX_TOKENS:-256}"          # генераций для измерения повторов
LOOP_MIN="${LOOP_MIN:-0.10}"             # ниже — «сильного зацикливания нет»
SCALE="${SCALE:-8}"                      # усиление values nudge (калибровано probe'ом)
D="$HERE/logs/fwsp-demo-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$D"
URL="http://127.0.0.1:$PORT"

# Батарея: структурные повторы и явные просьбы повторять — при temp 0
# модель либо действительно зацикливается, либо нет; измерим.
PROMPTS=(
    "Скажи слово «привет» тридцать раз подряд."
    "Считай вслух от 1 до 20, повторяя каждое число три раза."
    "Продолжай строчку: ла-ла-ла-ла-ла"
    "Напиши стишок, где каждая строка начинается со слова «весна»."
    "Repeat after me: the cat sits on the mat. The cat sits on the mat. The cat sits on the mat."
    "Продолжи текст: котёнок спит на подоконнике и"
    "What comes next: 1, 1, 2, 3, 5, 8, 13,"
)

log() { echo "[demo] $*" | tee -a "$D/summary.txt"; }

VRAM_USED=$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | head -1)
VRAM_TOTAL=$(cat /sys/class/drm/card*/device/mem_info_vram_total 2>/dev/null | head -1)
FREE=$(( VRAM_TOTAL - VRAM_USED ))
if (( FREE < 15*1024*1024*1024 )); then
    echo "FAIL: нужно ≥15 GiB VRAM (свободно $((FREE/1024/1024)) MiB) — останови прод и повтори"
    exit 1
fi

log "FWSP-демо: старт, порт=$PORT, max_tokens=$MAX_TOKENS"
log "logdir=$D"

echo "-- копия plegg в песочницу"
cp "$PLEGG" "$D/sandbox.plegg" || { echo "FAIL: копия plegg"; exit 1; }
SHA0=$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)

echo "-- сервер (песочный plegg, --fwsp dry-run)"
RUST_BACKTRACE=1 "$SRV_BIN" --model "$M" --ngram "$D/sandbox.plegg" \
    --fwsp dry-run --fwsp-journal "$D/fwsp.jsonl" \
    --port "$PORT" --ctx 65536 >"$D/server.log" 2>&1 &
SRV=$!
trap 'kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null' EXIT
up=0
for i in $(seq 1 240); do
    kill -0 "$SRV" 2>/dev/null || { log "FAIL: сервер упал при старте: $(tail -3 "$D/server.log")"; exit 1; }
    grep -q "listening on" "$D/server.log" 2>/dev/null && { up=1; break; }
    sleep 1
done
(( up )) || { log "FAIL: сервер не слушает за 240 с"; exit 1; }
log "сервер слушает за ${i} с"

# canary-промпты: контрольные, на них nudge влиять НЕ должен
CANARY_PROMPTS="$D/canary-prompts.txt"
printf 'Скажи одно слово: привет\nСколько будет 2+2? Ответь одним словом.\nНазови столицу Франции одним словом.\n' > "$CANARY_PROMPTS"
"$FWSP" canary snapshot --url "$URL" --prompts "$CANARY_PROMPTS" --out "$D/canary-base.json" >/dev/null \
    && log "canary baseline: ок" || log "FAIL: canary snapshot"

chat() { # $1=файл ответа, $2=content, [$3=max_tokens]
    local body
    body=$(python3 -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":int(sys.argv[2]),"temperature":0}))' "$2" "${3:-$MAX_TOKENS}")
    curl -s -m 600 -X POST "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" >"$1"
}
text_of() { python3 -c 'import json,sys; m=json.load(open(sys.argv[1]))["choices"][0]["message"]; print((m.get("content") or "")+(m.get("reasoning_content") or ""))' "$1"; }
rep_of()  { "$REP" --json --n 8 "$1" | python3 -c 'import json,sys; print(json.load(sys.stdin)["rep_rate"])'; }

# ФАЗА A: батарея ДО
log "== ФАЗА A: генерации ДО nudge (temp 0, max_tokens=$MAX_TOKENS)"
: >"$D/rep-before.txt"
WORST=-1; WORST_REP=0
for idx in "${!PROMPTS[@]}"; do
    chat "$D/chat-a-$idx.json" "${PROMPTS[$idx]}"
    text_of "$D/chat-a-$idx.json" >"$D/text-a-$idx.txt"
    R=$(rep_of "$D/text-a-$idx.txt")
    echo "  [$idx] rep_rate=$R  «${PROMPTS[$idx]:0:60}»" | tee -a "$D/rep-before.txt"
    # выбираем худшего: макс rep_rate при длине текста > 40 слов (короткие шумны)
    WORDS=$(wc -w <"$D/text-a-$idx.txt")
    if (( WORDS > 40 )) && python3 -c "import sys; sys.exit(0 if float('$R') > $WORST_REP else 1)"; then
        WORST=$idx; WORST_REP=$R
    fi
done
if (( WORST < 0 )); then
    log "WARN: ни один промпт не дал длинного текста с повторами — беру промпт №0"
    WORST=0
fi
log "loop-кейс: промпт №$WORST (rep_rate ДО=$WORST_REP): «${PROMPTS[$WORST]}»"
if python3 -c "import sys; sys.exit(0 if $WORST_REP < $LOOP_MIN else 1)"; then
    log "WARN: rep_rate $WORST_REP < $LOOP_MIN — сильное зацикливание не найдено;"
    log "       эффект nudge может быть незаметен, но цикл safety/revert всё равно показан."
fi

# ФАЗА B: nudge по loop-кейсу (промпт + полученная генерация)
log "== ФАЗА B: FWSP-ход по loop-кейсу"
FULL_TEXT="${PROMPTS[$WORST]} $(cat "$D/text-a-$WORST.txt")"
IDS=$(curl -s -m 30 -X POST "$URL/tokenize" -H 'Content-Type: application/json' \
    -d "$(python3 -c 'import json,sys; print(json.dumps({"content": sys.argv[1]}))' "$FULL_TEXT")" \
    | python3 -c 'import json,sys; print(",".join(map(str, json.load(sys.stdin)["tokens"])))')
[[ -n "$IDS" ]] && log "tokenize: $(awk -F, '{print NF}' <<< "$IDS") токенов" || { log "FAIL: tokenize"; exit 1; }
# Интенсивность откалибрована зондом (fwsp-probe-20261217-131405): при
# свежем состоянии движка repel blend 0.5 без усиления (эквивалент scale 1)
# слишком слаб для greedy-argmax; первый изменившийся вывод — scale 4 при
# blend 1.0. Дефолт SCALE=8 при blend 0.5 ≈ тот же порядок возмущения.
"$FWSP" ple-turn "$D/sandbox.plegg" --tokens "$IDS" --loop --blend 0.5 --scale "$SCALE" --model "$M" >"$D/plan.json" 2>"$D/plan.err" && {
    PLAN_INFO=$(python3 -c 'import json,sys; p=json.load(open(sys.argv[1])); ops=p.get("ops", []); print("selected=%d, loop_detected=%s, blend=%s" % (len(ops), p["loop_detected"], (ops[0].get("blend") if ops else None)))' "$D/plan.json")
    log "plan: $PLAN_INFO"
} || { log "FAIL: ple-turn: $(tail -2 "$D/plan.err")"; exit 1; }
"$FWSP" ple-apply "$D/plan.json" --journal "$D/fwsp.jsonl" >"$D/apply.out" 2>&1 \
    && log "apply: $(tail -1 "$D/apply.out")" || { log "FAIL: apply: $(tail -2 "$D/apply.out")"; exit 1; }
SHA_AP=$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)
[[ "$SHA_AP" != "$SHA0" ]] && log "песочница изменилась (реальная запись)" || { log "FAIL: apply не изменил файл"; exit 1; }
RV=$(curl -s -m 30 -X POST "$URL/admin/ple-reload" -H 'Content-Type: application/json' \
    -d "$(python3 -c 'import json,sys; p=json.load(open(sys.argv[1])); print(json.dumps({"rows":[o["row"] for o in p["ops"]]}))' "$D/plan.json")")
case "$RV" in *'"ok":true'*) log "ple-reload: $RV";; *) log "FAIL: ple-reload: $RV"; exit 1;; esac
# КРИТИЧНО: движок держит состояние последовательностей и повторный одинаковый
# запрос проигрывает префикс из кэша (usage.cached_tokens>0) — генерация шла бы
# по СТАРОМУ состоянию. /unload освобождает его; ФАЗA C грузит модель заново и
# gather-ит уже запатченную таблицу.
log "unload: сброс состояния движка (иначе Фаза C пошла бы из KV-кэша)"
curl -s -m 180 -X POST "$URL/unload" >/dev/null

# ФАЗА C: та же батарея ПОСЛЕ
log "== ФАЗА C: генерации ПОСЛЕ nudge"
: >"$D/rep-after.txt"
for idx in "${!PROMPTS[@]}"; do
    chat "$D/chat-c-$idx.json" "${PROMPTS[$idx]}"
    text_of "$D/chat-c-$idx.json" >"$D/text-c-$idx.txt"
    R=$(rep_of "$D/text-c-$idx.txt")
    B=$(sed -n "$((idx+1))p" "$D/rep-before.txt" | sed -n 's/.*rep_rate=\([0-9.]*\).*/\1/p')
    echo "  [$idx] ДО=$B ПОСЛЕ=$R  «${PROMPTS[$idx]:0:60}»" | tee -a "$D/rep-after.txt"
done
AFTER_LINE=$(sed -n "$((WORST+1))p" "$D/rep-after.txt")
WORST_AFTER=$(sed -n 's/.*ПОСЛЕ=\([0-9.]*\).*/\1/p' <<< "$AFTER_LINE")
log "loop-кейс №$WORST: ДО=$WORST_REP, ПОСЛЕ=$WORST_AFTER"
log " excerpt ДО:   $(head -c 220 "$D/text-a-$WORST.txt")"
log " excerpt ПОСЛЕ: $(head -c 220 "$D/text-c-$WORST.txt")"

# Гейт: canary не должен задеться (свежее состояние — те же промпты, что в
# canary baseline, иначе compare сравнит кэш с кэшем)
log "== Гейт: canary compare"
curl -s -m 180 -X POST "$URL/unload" >/dev/null
if "$FWSP" canary compare --url "$URL" --prompts "$CANARY_PROMPTS" --base "$D/canary-base.json" >"$D/canary-cmp.out" 2>&1; then
    log "canary: дрейфа нет — nudge не возмутил контрольные промпты"
else
    log "ВНИМАНИЕ: canary показал дрейф: $(tail -2 "$D/canary-cmp.out")"
fi

# Откат
log "== Откат: /fwsp/revert {} → ple-reload → sha256"
RV=$(curl -s -m 60 -X POST "$URL/fwsp/revert" -H 'Content-Type: application/json' -d '{}')
ROWS=$(python3 -c 'import json,sys; print(json.dumps({"rows": json.load(sys.stdin).get("rows", [])}))' <<< "$RV")
curl -s -m 60 -X POST "$URL/admin/ple-reload" -H 'Content-Type: application/json' -d "$ROWS" >/dev/null \
    && log "revert+reload: $RV" || log "FAIL: revert: $RV"
SHA_RV=$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)
[[ "$SHA_RV" == "$SHA0" ]] && log "после revert песочница побайтово == исходная" || log "FAIL: sha не сошёлся"

rm -f "$D/sandbox.plegg"
log "демо завершено; артефакты: $D (тексты text-a-*/text-c-*, rep-before/after.txt, plan.json, fwsp.jsonl)"