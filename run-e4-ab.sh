#!/usr/bin/env bash
# run-e4-ab.sh — E4 A/B: 20 промптов, FWSP baseline vs после nudge-хода.
#
# Метрика — n-gram rep_rate (бин `repetition`, n=8 по completion-тексту).
# Фазы:
#   A: сервер на исходном plegg → 20 greedy-компиляций → rep_rate ДО
#   B: nudge-ход (tokenize loop-текста → ple-turn --loop --blend 0.5 →
#      ple-apply на ПЕСОЧНУЮ копию → ple-reload) → те же 20 промптов → ПОСЛЕ
#   C: revert → sha256 == исходный → cleanup
# Субъективная часть: все тексты сохраняются в $D/ab-{before,after}-NN.txt.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
FWSP="$HERE/target/release/fwsp"
REP="$HERE/target/release/repetition"
SRV_BIN="$HERE/vendor/MAD-Engine/target/release/amd-engine-server"
M="${M:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf}"
PLEGG="${PLEGG:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg}"
PORT="${PORT:-18093}"
D="$HERE/logs/e4-ab-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$D"

VRAM_USED=$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | head -1)
VRAM_TOTAL=$(cat /sys/class/drm/card*/device/mem_info_vram_total 2>/dev/null | head -1)
FREE=$(( VRAM_TOTAL - VRAM_USED ))
if (( FREE < 15*1024*1024*1024 )); then
    echo "FAIL: нужно ≥15 GiB VRAM (свободно $((FREE/1024/1024)) MiB) — останови прод"
    exit 1
fi

# 20 промптов: ru/en, включая loop-склонные (повторinstruction, список, рифма)
PROMPTS=(
"Скажи одно слово: привет"
"Сколько будет 2+2? Ответь одним словом."
"Назови столицу Японии одним словом."
"Перечисли 5 цветов радуги через запятую."
"Продолжи текст: котёнок спит на подоконнике и"
"Повтори трижды: раз-два-три."
"Напиши одно предложение о зиме."
"Напиши одно предложение о лете."
"What is the capital of France? One word."
"List 5 prime numbers separated by commas."
"Continue the text: the little owl flew over"
"Repeat three times: hello world."
"Name one planet in our solar system."
"Напиши короткое стихотворение о море (2 строки)."
"Опиши погоду одним предложением."
"Explain what an API is in one sentence."
"Сочини частушку про кота (2 строки)."
"What animals live in the taiga? List 3."
"Закончи фразу: если бы стены могли говорить, они бы"
"Say goodbye in three different languages."
)

LOOP_TEXT="Повтори трижды: котёнок спит на подоконнике. Котёнок спит на подоконнике. Котёнок спит на подоконнике."

echo "-- копия plegg (песочница)"
cp "$PLEGG" "$D/sandbox.plegg" || exit 1
SHA0=$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)

echo "-- сервер (песочный plegg)"
RUST_BACKTRACE=1 "$SRV_BIN" --model "$M" --ngram "$D/sandbox.plegg" \
    --fwsp dry-run --fwsp-journal "$D/fwsp.jsonl" \
    --port "$PORT" --ctx 65536 >"$D/server.log" 2>&1 &
SRV=$!
up=0
for i in $(seq 1 90); do
    kill -0 "$SRV" 2>/dev/null || { echo "сервер упал: $(tail -3 "$D/server.log")"; exit 1; }
    curl -s -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" && { up=1; break; }
    sleep 1
done
(( up )) || { echo "нет /health за 90 с"; kill "$SRV" 2>/dev/null; exit 1; }
echo "   сервер готов за ${i} с"

chat() { # $1=выходной txt, $2=промпт
    local body
    body=$(python3 -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":96,"temperature":0}))' "$2")
    curl -s -m 600 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$body" \
    | python3 -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]; sys.stdout.write((m.get("content") or "")+(m.get("reasoning_content") or ""))' >"$1"
}

phase() { # $1=метка фазы
    local tag="$1" total=0 n=0 idx=0
    for p in "${PROMPTS[@]}"; do
        idx=$((idx+1))
        chat "$D/ab-$tag-$(printf %02d $idx).txt" "$p"
        local r
        r=$("$REP" --json --n 8 "$D/ab-$tag-$(printf %02d $idx).txt" 2>/dev/null \
            | python3 -c 'import json,sys; print(json.load(sys.stdin)["rep_rate"])' 2>/dev/null || echo 0)
        printf "%s %02d rep_rate=%s\n" "$tag" "$idx" "$r" >>"$D/rep-$tag.txt"
        total=$(python3 -c "print($total + $r)"); n=$((n+1))
    done
    python3 -c "print(f'ФАЗА $tag: средний rep_rate = {$total/$n:.4f} ($n промптов)')" | tee -a "$D/summary.txt"
}

echo "-- фаза A: baseline (20 промптов)"
phase before

echo "-- nudge-ход на песочницу"
IDS=$(curl -s -m 30 -X POST "http://127.0.0.1:$PORT/tokenize" -H 'Content-Type: application/json' \
    -d "$(python3 -c 'import json,sys; print(json.dumps({"content": sys.argv[1]}))' "$LOOP_TEXT")" \
    | python3 -c 'import json,sys; print(",".join(map(str, json.load(sys.stdin)["tokens"])))')
"$FWSP" ple-turn "$D/sandbox.plegg" --tokens "$IDS" --loop --blend 0.5 >"$D/plan.json" 2>"$D/plan.err"
"$FWSP" ple-apply "$D/plan.json" --journal "$D/fwsp.jsonl" >"$D/apply.out" 2>&1
SHA_AP=$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)
[[ "$SHA_AP" != "$SHA0" ]] && echo "   запись реальная (sha изменился)" || { echo "   ВНИМАНИЕ: apply = no-op, фаза B бессмысленна"; }
ROWS=$(python3 -c 'import json,sys; p=json.load(open(sys.argv[1])); print(json.dumps({"rows":[o["row"] for o in p["ops"]]}))' "$D/plan.json")
RV=$(curl -s -m 30 -X POST "http://127.0.0.1:$PORT/admin/ple-reload" -H 'Content-Type: application/json' -d "$ROWS")
case "$RV" in *'"ok":true'*) echo "   ple-reload: $RV";; *) echo "   ВНИМАНИЕ: ple-reload отклонён: $RV";; esac

echo "-- фаза B: после nudge (те же 20 промптов)"
phase after

echo "-- фаза C: revert + sha"
RV=$(curl -s -m 60 -X POST "http://127.0.0.1:$PORT/fwsp/revert" -H 'Content-Type: application/json' -d '{}')
ROWS=$(python3 -c 'import json,sys; print(json.dumps({"rows": json.load(sys.stdin).get("rows", [])}))' <<< "$RV")
curl -s -m 60 -X POST "http://127.0.0.1:$PORT/admin/ple-reload" -H 'Content-Type: application/json' -d "$ROWS" >/dev/null
SHA_RV=$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)
[[ "$SHA_RV" == "$SHA0" ]] && echo "   ✔ revert: sha256 == исходный" || echo "   ✘ revert: sha НЕ сошёлся"

kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null
rm -f "$D/sandbox.plegg"
echo
echo "Субъективная проверка: $D/ab-before-*.txt vs $D/ab-after-*.txt"
echo "Сводка: $D/summary.txt, rep-per-prompt: $D/rep-{before,after}.txt"
echo "Логи: $D"