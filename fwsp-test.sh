#!/usr/bin/env bash
# fwsp-test.sh — ступенчатый тест FWSP перед soak.
#
# Этап A (без GPU): цикл на САНДБОКС-КОПИИ plegg:
#   ple-turn (план) → ple (dry, ничего не пишет) → ple-apply (запись)
#   → sha256 изменился → revert → sha256 == исходный (побайтово).
# Этап B (нужна карта): control plane живого сервера:
#   B1 --fwsp dry-run: /fwsp/status, tail, revert {}, чат 200
#   B2 --fwsp apply + FWSP_AUTO_APPLY=0: kill_switch=true, effective dry-run
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
FWSP="$HERE/target/release/fwsp"
SRV_BIN="$HERE/vendor/MAD-Engine/target/release/amd-engine-server"
M="${M:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf}"
PLEGG="${PLEGG:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg}"
PORT="${PORT:-18093}"
D="$HERE/logs/fwsp-test-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$D"
TOKENS="10,255,30,10,255,30,10,255,30,10,255,30"
PASS_N=0; FAIL_N=0
ok()   { echo "  ✔ $1"; PASS_N=$((PASS_N+1)); }
bad()  { echo "  ✘ FAIL: $1"; FAIL_N=$((FAIL_N+1)); }

echo "########## Этап A: офлайн-цикл на песочнице ##########"
echo "-- копия plegg в $D/sandbox.plegg (12.8 GB, ~30 c)"
cp "$PLEGG" "$D/sandbox.plegg" || { bad "копия не удалась"; exit 1; }
SHA0=$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)
echo "-- sha256 до: $SHA0"

echo "-- ple-turn: план по токенам"
"$FWSP" ple-turn "$D/sandbox.plegg" --tokens "$TOKENS" >"$D/plan.json" 2>"$D/plan.err" \
    && ok "план построен ($(grep -o 'selected=[0-9]*, ops=[0-9]*' "$D/plan.err" | head -1))" \
    || { bad "ple-turn упал: $(tail -2 "$D/plan.err")"; exit 1; }

echo "-- ple (dry-run): не должен ничего писать"
"$FWSP" ple "$D/plan.json" --journal "$D/fwsp.jsonl" >"$D/dry.out" 2>&1
if [[ -s "$D/fwsp.jsonl" ]] && grep -q '"applied"' "$D/fwsp.jsonl"; then
    bad "dry-run записал applied в журнал!"
else
    ok "dry-run без applied-записей"
fi
SHA_DRY=$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)
[[ "$SHA_DRY" == "$SHA0" ]] && ok "dry-run не тронул файл" || bad "dry-run изменил файл!"

echo "-- ple-apply: запись строк"
"$FWSP" ple-apply "$D/plan.json" --journal "$D/fwsp.jsonl" >"$D/apply.out" 2>&1 \
    && ok "apply: $(tail -1 "$D/apply.out")" \
    || bad "apply упал: $(tail -3 "$D/apply.out")"
SHA_AP=$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)
if [[ "$SHA_AP" != "$SHA0" ]]; then
    ok "файл изменился после apply (blend-ход записал строки)"
else
    N_SKIP=$(grep -c "unchanged" "$D/apply.out" || true)
    if (( N_SKIP > 0 )); then
        ok "blend-ход = no-op: $N_SKIP строк перезаquantизовались в те же коды (корректно: blend мал, журнал не засорён)"
    else
        bad "apply не изменил файл и не explained skips"
    fi
fi

echo "-- ple-turn --loop (repel): форсируем реальную запись"
"$FWSP" ple-turn "$D/sandbox.plegg" --tokens "$TOKENS" --loop --blend 0.5 >"$D/plan-loop.json" 2>"$D/plan-loop.err" \
    && ok "repel-план: $(grep -o 'loop_detected=[a-z]*, selected=[0-9]*, ops=[0-9]*' "$D/plan-loop.err" | head -1)" \
    || { bad "ple-turn --loop упал"; }
"$FWSP" ple-apply "$D/plan-loop.json" --journal "$D/fwsp.jsonl" >"$D/apply-loop.out" 2>&1
SHA_LP=$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)
if [[ "$SHA_LP" != "$SHA0" ]]; then
    ok "repel-ход изменил файл: $(tail -1 "$D/apply-loop.out")"
else
    bad "repel-ход НЕ изменил файл: $(tail -2 "$D/apply-loop.out")"
fi

echo "-- list: журнал"
"$FWSP" list "$D/fwsp.jsonl" >"$D/list.out" 2>&1
AP_N=$(grep -c "Applied" "$D/list.out" || true)
echo "   applied-записей: $AP_N"
[[ "$AP_N" -gt 0 ]] && ok "журнал содержит applied" || bad "журнал пуст после apply"

echo "-- revert: откат"
"$FWSP" revert "$D/sandbox.plegg" --journal "$D/fwsp.jsonl" >"$D/revert.out" 2>&1 \
    && ok "revert: $(cat "$D/revert.out")" \
    || bad "revert упал: $(tail -3 "$D/revert.out")"
SHA_RV=$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)
if [[ "$SHA_RV" == "$SHA0" ]]; then
    ok "после revert файл побайтово == исходный"
else
    bad "revert НЕ вернул исходные байты ($SHA_RV)"
fi
"$FWSP" audit "$D/fwsp.jsonl" >"$D/audit.out" 2>&1 \
    && ok "audit: $(head -1 "$D/audit.out")" || bad "audit: $(tail -2 "$D/audit.out")"
rm -f "$D/sandbox.plegg"   # 12.8 GB больше не нужны

echo
echo "########## Этап B: control plane живого сервера ##########"
VRAM_USED=$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | head -1)
VRAM_TOTAL=$(cat /sys/class/drm/card*/device/mem_info_vram_total 2>/dev/null | head -1)
FREE=$(( VRAM_TOTAL - VRAM_USED ))
if (( FREE < 15*1024*1024*1024 )); then
    echo "SKIP: нужно ≥15 GiB VRAM (свободно $((FREE/1024/1024)) MiB) — останови прод и запусти снова"
    echo; echo "Итог этапа A: PASS=$PASS_N FAIL=$FAIL_N. Логи: $D"
    exit $(( FAIL_N > 0 ))
fi

srv_up() { # $1=лог, $2..=env
    local log="$1"; shift
    env "$@" RUST_BACKTRACE=1 "$SRV_BIN" --model "$M" --ngram "$PLEGG" \
        --fwsp "${FWSP_MODE}" --fwsp-journal "$D/$FWSP_JOURNAL" \
        --port "$PORT" --ctx 65536 >"$log" 2>&1 &
    SRV=$!
    for i in $(seq 1 90); do
        kill -0 "$SRV" 2>/dev/null || { bad "сервер упал: $(tail -3 "$log")"; return 1; }
        curl -s -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" && return 0
        sleep 1
    done
    bad "нет /health за 90 с"; return 1
}
srv_down() { kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null; sleep 2; }

echo "-- B1: --fwsp dry-run"
FWSP_MODE=dry-run FWSP_JOURNAL=live-dry.jsonl srv_up "$D/server-b1.log" || true
if kill -0 "${SRV:-0}" 2>/dev/null; then
    ST=$(curl -s -m 5 "http://127.0.0.1:$PORT/fwsp/status")
    echo "$ST" | grep -q '"effective_mode":"dry-run"' && ok "status: effective_mode=dry-run" || bad "status: $ST"
    curl -s -m 5 "http://127.0.0.1:$PORT/fwsp/journal/tail?n=5" | grep -q '"tail"' && ok "journal/tail отвечает" || bad "journal/tail"
    RV=$(curl -s -m 5 -X POST "http://127.0.0.1:$PORT/fwsp/revert" -H 'Content-Type: application/json' -d '{}')
    echo "$RV" | grep -q '"reverted":0\|reverted' && ok "revert {}: $RV" || bad "revert {}: $RV"
    CODE=$(curl -s -m 600 -w '%{http_code}' -o "$D/chat-b1.json" "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Скажи одно слово: привет"}],"max_tokens":16,"temperature":0}')
    [[ "$CODE" == "200" ]] && ok "чат HTTP 200" || bad "чат HTTP $CODE: $(head -c 200 "$D/chat-b1.json")"
    srv_down
fi

echo "-- B2: --fwsp apply + FWSP_AUTO_APPLY=0 (kill-switch)"
FWSP_MODE=apply FWSP_JOURNAL=live-apply.jsonl srv_up "$D/server-b2.log" FWSP_AUTO_APPLY=0 || true
if kill -0 "${SRV:-0}" 2>/dev/null; then
    ST=$(curl -s -m 5 "http://127.0.0.1:$PORT/fwsp/status")
    echo "$ST" | grep -q '"kill_switch":true' && ok "kill_switch=true" || bad "kill_switch: $ST"
    echo "$ST" | grep -q '"effective_mode":"dry-run"' && ok "apply понижён до dry-run" || bad "effective_mode: $ST"
    grep -qi "kill" "$D/server-b2.log" && ok "предупреждение о kill-switch в логе" || bad "нет предупреждения в логе"
    srv_down
fi

echo
echo "Итог: PASS=$PASS_N FAIL=$FAIL_N. Логи: $D"
[[ "$FAIL_N" -eq 0 ]] && echo "ВСЕ ПРОВЕРКИ ПРОШЛИ" || echo "ЕСТЬ ПРОВАЛЫ — см. выше"
exit $(( FAIL_N > 0 ))