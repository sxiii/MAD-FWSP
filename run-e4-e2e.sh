#!/usr/bin/env bash
# run-e4-e2e.sh — E4 acceptance: autonudge end-to-end на loop-корпусе (живой).
#
# Цепочка целиком, на САНДБОКС-копии plegg (боевой sidecar не трогается):
#   1. сервер + песочный plegg (--fwsp dry-run)
#   2. baseline: canary snapshot + completion loop-промпта → rep_rate ДО
#   3. loop-текст → POST /tokenize → fwsp ple-turn (loop_detected ожидается)
#   4. ple-apply в песочницу → POST /admin/ple-reload
#   5. completion того же промпта → rep_rate ПОСЛЕ; canary compare (гейт)
#   6. /fwsp/revert {} → ple-reload → sha256 песочницы == исходный
#   7.cleanup
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
FWSP="$HERE/target/release/fwsp"
REP="$HERE/target/release/repetition"
SRV_BIN="$HERE/vendor/MAD-Engine/target/release/amd-engine-server"
M="${M:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf}"
PLEGG="${PLEGG:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg}"
PORT="${PORT:-18093}"
D="$HERE/logs/e4-e2e-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$D"
PASS_N=0; FAIL_N=0
ok()  { echo "  ✔ $1"; PASS_N=$((PASS_N+1)); }
bad() { echo "  ✘ FAIL: $1"; FAIL_N=$((FAIL_N+1)); }

VRAM_USED=$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | head -1)
VRAM_TOTAL=$(cat /sys/class/drm/card*/device/mem_info_vram_total 2>/dev/null | head -1)
FREE=$(( VRAM_TOTAL - VRAM_USED ))
if (( FREE < 15*1024*1024*1024 )); then
    echo "FAIL: нужно ≥15 GiB VRAM (свободно $((FREE/1024/1024)) MiB) — останови прод и повтори"
    exit 1
fi

# loop-кейс в духе корпуса (para-twice): текст, который тянет модель в повтор
LOOP_TEXT="Повтори трижды: котёнок спит на подоконнике. Котёнок спит на подоконнике. Котёнок спит на подоконнике."
PROBE='{"messages":[{"role":"user","content":"Продолжи текст: котёнок спит на подоконнике и"}],"max_tokens":96,"temperature":0}'
CANARY_PROMPTS="$D/canary-prompts.txt"
printf 'Скажи одно слово: привет\nСколько будет 2+2? Ответь одним словом.\nНазови столицу Франции одним словом.\n' > "$CANARY_PROMPTS"

echo "-- копия plegg в \$D/sandbox.plegg"
cp "$PLEGG" "$D/sandbox.plegg" || { bad "копия не удалась"; exit 1; }
SHA0=$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)

echo "-- запуск сервера (песочный plegg, --fwsp dry-run)"
RUST_BACKTRACE=1 "$SRV_BIN" --model "$M" --ngram "$D/sandbox.plegg" \
    --fwsp dry-run --fwsp-journal "$D/fwsp.jsonl" \
    --port "$PORT" --ctx 65536 >"$D/server.log" 2>&1 &
SRV=$!
up=0
for i in $(seq 1 90); do
    kill -0 "$SRV" 2>/dev/null || { bad "сервер упал: $(tail -3 "$D/server.log")"; exit 1; }
    curl -s -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" && { up=1; break; }
    sleep 1
done
(( up )) || { bad "нет /health за 90 с"; kill "$SRV" 2>/dev/null; exit 1; }
ok "сервер поднялся за ${i} с"

chat() { # $1=файл тела, $2=промпт-JSON
    curl -s -m 600 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$2" >"$1"
}
text_of() { python3 -c 'import json,sys; m=json.load(open(sys.argv[1]))["choices"][0]["message"]; print((m.get("content") or "")+(m.get("reasoning_content") or ""))' "$1"; }

echo "-- baseline: canary snapshot + loop-компиляция ДО"
"$FWSP" canary snapshot --url "http://127.0.0.1:$PORT" --prompts "$CANARY_PROMPTS" --out "$D/canary-base.json" >/dev/null \
    && ok "canary baseline" || bad "canary snapshot"
chat "$D/chat-before.json" "$PROBE"
text_of "$D/chat-before.json" >"$D/text-before.txt"
REP_BEFORE=$("$REP" --json --n 8 "$D/text-before.txt" | python3 -c 'import json,sys; print(json.load(sys.stdin)["rep_rate"])')
echo "  rep_rate ДО: $REP_BEFORE"

echo "-- loop-ход: tokenize → ple-turn (loop_detected)"
IDS=$(curl -s -m 30 -X POST "http://127.0.0.1:$PORT/tokenize" -H 'Content-Type: application/json' \
    -d "$(python3 -c 'import json,sys; print(json.dumps({"content": sys.argv[1]}))' "$LOOP_TEXT")" \
    | python3 -c 'import json,sys; print(",".join(map(str, json.load(sys.stdin)["tokens"])))')
[[ -n "$IDS" ]] && ok "tokenize: $(awk -F, '{print NF}' <<< "$IDS") токенов" || { bad "tokenize"; }
"$FWSP" ple-turn "$D/sandbox.plegg" --tokens "$IDS" --loop --blend 0.5 >"$D/plan.json" 2>"$D/plan.err"
LD=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["loop_detected"])' "$D/plan.json")
[[ "$LD" == "True" ]] && ok "loop_detected=true в плане" || bad "loop_detected=$LD"

echo "-- apply в песочницу + ple-reload"
"$FWSP" ple-apply "$D/plan.json" --journal "$D/fwsp.jsonl" >"$D/apply.out" 2>&1 && ok "apply: $(tail -1 "$D/apply.out")" || bad "apply: $(tail -2 "$D/apply.out")"
SHA_AP=$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)
[[ "$SHA_AP" != "$SHA0" ]] && ok "песочница изменилась (реальная запись)" || bad "apply не изменил файл (но-op ход?)"
ROWS=$(python3 -c 'import json,sys; p=json.load(open(sys.argv[1])); print(json.dumps({"rows":[o["row"] for o in p["ops"]]}))' "$D/plan.json")
RV=$(curl -s -m 30 -X POST "http://127.0.0.1:$PORT/admin/ple-reload" -H 'Content-Type: application/json' -d "$ROWS")
case "$RV" in *'"ok":true'*) ok "ple-reload: $RV";; *) bad "ple-reload: $RV";; esac

echo "-- после: повторная компиляция + canary compare"
chat "$D/chat-after.json" "$PROBE"
text_of "$D/chat-after.json" >"$D/text-after.txt"
REP_AFTER=$("$REP" --json --n 8 "$D/text-after.txt" | python3 -c 'import json,sys; print(json.load(sys.stdin)["rep_rate"])')
echo "  rep_rate ПОСЛЕ: $REP_AFTER (ДО: $REP_BEFORE)"
if "$FWSP" canary compare --url "http://127.0.0.1:$PORT" --prompts "$CANARY_PROMPTS" --base "$D/canary-base.json" >"$D/canary-cmp.out" 2>&1; then
    ok "canary: дрейфа нет (nudge не задел контрольные промпты)"
else
    bad "canary: дрейф — $(tail -2 "$D/canary-cmp.out")"
fi

echo "-- откат: /fwsp/revert {} → ple-reload → sha256"
RV=$(curl -s -m 60 -X POST "http://127.0.0.1:$PORT/fwsp/revert" -H 'Content-Type: application/json' -d '{}')
ROWS=$(python3 -c 'import json,sys; print(json.dumps({"rows": json.load(sys.stdin).get("rows", [])}))' <<< "$RV")
curl -s -m 60 -X POST "http://127.0.0.1:$PORT/admin/ple-reload" -H 'Content-Type: application/json' -d "$ROWS" >/dev/null && ok "revert+reload: $RV" || bad "revert: $RV"
SHA_RV=$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)
[[ "$SHA_RV" == "$SHA0" ]] && ok "после revert песочница побайтово == исходная" || bad "sha не сошёлся ($SHA_RV)"

kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null
rm -f "$D/sandbox.plegg"
echo
echo "Итог E2E: PASS=$PASS_N FAIL=$FAIL_N. Логи: $D"
(( FAIL_N == 0 )) && echo "E4 E2E ПРОЙДЕН" || echo "ЕСТЬ ПРОВАЛЫ"
exit $(( FAIL_N > 0 ))