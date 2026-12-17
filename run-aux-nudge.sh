#!/usr/bin/env bash
# run-aux-nudge.sh — E4-оркестрация авто-nudge пайплайна.
#
#   конец хода → loopguard (внутри fwsp ple-turn) → ≤16 PLE-строк →
#   fwsp ple (dry-run по умолчанию) → [опц.] fwsp ple-apply → /admin/ple-reload
#
# Использование:
#   run-aux-nudge.sh --tokens "id,id,..." --plegg ФАЙЛ.plegg
#                    [--blend 0.02] [--journal ФАЙЛ] [--apply]
#                    [--server-url http://127.0.0.1:18091]
#                    [--semgate-server URL] [--semgate-state ФАЙЛ] [--text ФАЙЛ]
#                    [--content ТЕКСТ | --content-file ФАЙЛ]   # E4: токены
#                      через живой сервер POST /tokenize (вместо --tokens)
#                    [--gate --canary-prompts ФАЙЛ [--canary-base ФАЙЛ]]
#                      # E4: auto-revert гейт — canary snapshot до записи,
#                      # compare после reload; дрейф → /fwsp/revert + ple-reload
#
# Kill-switch'и (двойная защита):
#   * FWSP_NUDGE_APPLY=0 — скрипт никогда не вызывает ple-apply/reload;
#   * FWSP_AUTO_APPLY=0  — fwsp ple-apply пишет только журнал (dry).
#
# Семантический гейт (опц., E4b.3): --semgate-server URL + --text ФАЙЛ —
# additional триггер repel-режима при semantic_repeat (exit 2 от semgate).
#
# Примечание: токены подаются списком id (--tokens). Подключение живого
# токенизатора сервера — отдельный шаг (в PLAN), здесь контракт на входе.
#
# Адресация строк: по умолчанию engine-accurate (--model из $MODEL, дефолт
# LFO-58B-MAD.gguf; PLE-hash по контексту токенов). MODEL="" → legacy
# id-as-row (совместимость).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
FWSP="$HERE/target/release/fwsp"
SEMGATE="$HERE/target/release/semgate"

TOKENS="" PLEGG="" BLEND="0.02" JOURNAL="" APPLY=0 SERVER_URL=""
SEMGATE_SERVER="" SEMGATE_STATE="" TEXT_FILE="" LOOP_OVERRIDE=""
CONTENT_TEXT="" CONTENT_FILE="" GATE=0 CANARY_PROMPTS="" CANARY_BASE=""
# Engine-accurate PLE-адресация строк: --model <gguf> (пусто = legacy id-as-row).
MODEL="${MODEL:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf}"
MODEL_ARG=()
if [[ -n "$MODEL" && -f "$MODEL" ]]; then MODEL_ARG=(--model "$MODEL"); else MODEL=legacy; fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tokens) TOKENS="$2"; shift 2;;
    --plegg) PLEGG="$2"; shift 2;;
    --blend) BLEND="$2"; shift 2;;
    --journal) JOURNAL="$2"; shift 2;;
    --apply) APPLY=1; shift;;
    --server-url) SERVER_URL="$2"; shift 2;;
    --semgate-server) SEMGATE_SERVER="$2"; shift 2;;
    --semgate-state) SEMGATE_STATE="$2"; shift 2;;
    --text) TEXT_FILE="$2"; shift 2;;
    --content) CONTENT_TEXT="$2"; shift 2;;
    --content-file) CONTENT_FILE="$2"; shift 2;;
    --gate) GATE=1; shift;;
    --canary-prompts) CANARY_PROMPTS="$2"; shift 2;;
    --canary-base) CANARY_BASE="$2"; shift 2;;
    --loop) LOOP_OVERRIDE="--loop"; shift;;
    --no-loop) LOOP_OVERRIDE="--no-loop"; shift;;
    *) echo "неизвестный аргумент: $1" >&2; exit 2;;
  esac
done

# --- 0) живой токенизатор (E4): --content/--content-file + --server-url ---
if [[ -z "$TOKENS" ]]; then
  CONTENT="$CONTENT_TEXT"
  [[ -n "$CONTENT_FILE" ]] && CONTENT="$(cat "$CONTENT_FILE")"
  [[ -n "$CONTENT" && -n "$SERVER_URL" ]] || { echo "нужны --tokens (либо --content/--content-file + --server-url) и --plegg" >&2; exit 2; }
  TOKENS="$(printf '%s' "$CONTENT" | python3 -c 'import json,sys; print(json.dumps({"content": sys.stdin.read()}))' \
    | curl -sS -m 30 -X POST "$SERVER_URL/tokenize" -H 'Content-Type: application/json' -d @- \
    | python3 -c 'import json,sys; print(",".join(map(str, json.load(sys.stdin)["tokens"])))')"
  [[ -n "$TOKENS" ]] || { echo "tokenize не сработал ($SERVER_URL/tokenize)" >&2; exit 2; }
  echo "tokenize: $(awk -F, '{print NF}' <<< "$TOKENS") токенов через $SERVER_URL/tokenize"
fi

[[ -n "$TOKENS" && -n "$PLEGG" ]] || { echo "нужны --tokens и --plegg" >&2; exit 2; }
[[ -x "$FWSP" ]] || { echo "собери: cargo build --release -p fwsp-core" >&2; exit 2; }
JOURNAL="${JOURNAL:-$HERE/aux-nudge-journal.sqlite3}"

WORK="$(mktemp -d /tmp/aux-nudge.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
PLAN="$WORK/plan.json"

# --- 1) токен-гейт: loopguard внутри ple-turn ---
PLE_ARGS=(ple-turn "$PLEGG" --tokens "$TOKENS" --blend "$BLEND" "${MODEL_ARG[@]+"${MODEL_ARG[@]}"}")
[[ -n "$LOOP_OVERRIDE" ]] && PLE_ARGS+=("$LOOP_OVERRIDE")
"$FWSP" "${PLE_ARGS[@]}" > "$PLAN"

LOOP_DETECTED="$(python3 -c "import json,sys; print('true' if json.load(open(sys.argv[1])).get('loop_detected') else 'false')" "$PLAN")"
OPS_COUNT="$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['ops']))" "$PLAN")"
echo "loopguard: loop_detected=$LOOP_DETECTED, ops=$OPS_COUNT"

# --- 2) семантический гейт (опц.) ---
SEM_REPEAT="false"
if [[ -n "$SEMGATE_SERVER" && -n "$TEXT_FILE" ]]; then
  [[ -x "$SEMGATE" ]] || { echo "собери: cargo build --release -p semgate" >&2; exit 2; }
  STATE="${SEMGATE_STATE:-$HERE/semgate-state.json}"
  if "$SEMGATE" check "$(cat "$TEXT_FILE")" --server "$SEMGATE_SERVER" --state "$STATE" --update >/dev/null 2>&1; then
    echo "semgate: repeat не обнаружен"
  else
    rc=$?
    if [[ $rc -eq 2 ]]; then
      echo "semgate: semantic_repeat ОБНАРУЖЕН"
      SEM_REPEAT="true"
    else
      echo "semgate: ошибка (rc=$rc) — продолжаем без семантического гейта" >&2
    fi
  fi
fi

if [[ "$LOOP_DETECTED" != "true" && "$SEM_REPEAT" != "true" ]]; then
  echo "ход чист — nudge не требуется"
  exit 0
fi

# --- 3) повтор: dry-run всегда, apply только явно ---
if [[ "$SEM_REPEAT" == "true" && "$LOOP_DETECTED" != "true" ]]; then
  # семантический повтор без токен-loops — форсируем repel-план
  "$FWSP" ple-turn "$PLEGG" --tokens "$TOKENS" --blend "$BLEND" --loop "${MODEL_ARG[@]+"${MODEL_ARG[@]}"}" > "$PLAN"
fi

echo "--- dry-run (fwsp ple) ---"
"$FWSP" ple "$PLAN" --journal "$JOURNAL"

if [[ $APPLY -eq 1 ]]; then
  if [[ "${FWSP_NUDGE_APPLY:-1}" == "0" ]]; then
    echo "FWSP_NUDGE_APPLY=0 — kill-switch: apply пропущен"
    exit 0
  fi
  echo "--- apply (fwsp ple-apply) ---"
  TURN_ID="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['turn_id'])" "$PLAN")"
  # --- гейт auto-revert (E4): baseline canary ДО записи (сервер ещё на старых строках) ---
  if [[ $GATE -eq 1 ]]; then
    [[ -n "$SERVER_URL" ]] || { echo "--gate требует --server-url" >&2; exit 2; }
    [[ -f "$CANARY_PROMPTS" ]] || { echo "--gate требует --canary-prompts FILE" >&2; exit 2; }
    if [[ -z "$CANARY_BASE" ]]; then
      CANARY_BASE="$WORK/canary-base.json"
      "$FWSP" canary snapshot --url "$SERVER_URL" --prompts "$CANARY_PROMPTS" --out "$CANARY_BASE" \
        || { echo "canary snapshot не удался — прерываю (ещё ничего не записано)" >&2; exit 1; }
    fi
  fi
  "$FWSP" ple-apply "$PLAN" --journal "$JOURNAL"
  if [[ -n "$SERVER_URL" ]]; then
    echo "--- reload ($SERVER_URL/admin/ple-reload) ---"
    ROWS=$(python3 -c 'import json,sys; p=json.load(open(sys.argv[1])); print(json.dumps({"rows":[o["row"] for o in p["ops"]]}))' "$PLAN")
    RV=$(curl -sS -m 30 -X POST "$SERVER_URL/admin/ple-reload" -H 'Content-Type: application/json' -d "$ROWS") \
      || { echo "reload не выполнен (сервер не отвечает?)" >&2; exit 1; }
    case "$RV" in *'"ok":true'*) echo "reload: $RV";; *) echo "FAIL: reload отклонён: $RV" >&2; exit 1;; esac
  else
    echo "reload пропущен (нет --server-url); после apply запусти: curl -X POST <server>/admin/ple-reload"
  fi
  # --- гейт: canary compare ПОСЛЕ reload; дрейф → авто-откат хода ---
  if [[ $GATE -eq 1 ]]; then
    echo "--- auto-revert гейт: canary compare ---"
    if "$FWSP" canary compare --url "$SERVER_URL" --prompts "$CANARY_PROMPTS" --base "$CANARY_BASE"; then
      echo "гейт: дрейфа нет — ход принят"
    else
      echo "гейт: ДРЕЙФ — авто-откат хода $TURN_ID"
      RV="$(curl -sS -m 60 -X POST "$SERVER_URL/fwsp/revert" -H 'Content-Type: application/json' -d "{\"turn_id\":\"$TURN_ID\"}")" || RV='{"error":"revert failed"}'
      ROWS="$(printf '%s' "$RV" | python3 -c 'import json,sys; print(json.dumps({"rows": json.load(sys.stdin).get("rows", [])}))' 2>/dev/null || echo '{"rows":[]}')"
      curl -sS -m 60 -X POST "$SERVER_URL/admin/ple-reload" -H 'Content-Type: application/json' -d "$ROWS" >/dev/null 2>&1 \
        || echo "ple-reload после revert не выполнен" >&2
      echo "авто-откат: $RV"
      exit 1
    fi
  else
    echo "рекомендация: fwsp canary compare (baseline vs текущий сервер) — оценка после reload"
  fi
else
  echo "dry-run по умолчанию; apply: добавьте --apply (и не ставьте FWSP_NUDGE_APPLY=0)"
fi