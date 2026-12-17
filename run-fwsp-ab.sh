#!/usr/bin/env bash
# run-fwsp-ab.sh — слепой парный A/B: один и тот же промпт С nudge и без.
#
# Отличие от run-e4-ab.sh (неслепой, 20 спокойных промптов) и от демо
# (один loop-кейс): здесь ПАРНЫЙ дизайн на батарее промптов + ослепление.
#
# Методология:
#   * каждый диалог: генерация A (свежий движок) → план nudge из
#     prompt+textA (engine-accurate --model, --loop, --scale) → apply →
#     reload (проверка ok:true) → unload → генерация B (свежий движок) →
#     revert + reload (восстановление);
#   * UNLOAD ПЕРЕД КАЖДОЙ замеряемой генерацией — иначе движок проигрывает
#     префикс из удержанного состояния (usage.cached_tokens>0) и замер
#     идёт по СТАРОМУ состоянию (вывод: probe 2026-12-17);
#   * ОСЛЕПЛЕНИЕ: для каждого диалога coin-flip раскладывает пару
#     (control, nudge) в файлы X/Y; анализ (rep-метрика, diff) работает по
#     анонимным X/Y; ключ расшифровывается только в финальном отчёте;
#   * метрики: byte-identical? rep_rate X/Y; после расшифровки:
#     Δrep = rep_nudge − rep_control, win/loss/tie, среднее.
#
# Честность: FWSP — эксперимент; харнесс репортит факт, а не желаемое.
#
# Запуск: вручную, свободная карта ≥15 GiB (прод на :18090 остановлен):
#   ~/ai-models/MAD-FWSP/run-fwsp-ab.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
FWSP="$HERE/target/release/fwsp"
REP="$HERE/target/release/repetition"
SRV_BIN="$HERE/vendor/MAD-Engine/target/release/amd-engine-server"
M="${M:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf}"
PLEGG="${PLEGG:-$HOME/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg}"
PORT="${PORT:-18093}"
MAX_TOKENS="${MAX_TOKENS:-256}"
SCALE="${SCALE:-8}"                       # калибровано probe'ом 2026-12-17
BLEND="${BLEND:-0.5}"
D="$HERE/logs/fwsp-ab-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$D"
URL="http://127.0.0.1:$PORT"

# Батарея: 10 «loop-тип» (структурные повторы / просьбы повторять) +
# 4 контроля (спокойные генерации — ожидаем «без изменений»).
PROMPTS=(
    "Скажи слово «привет» тридцать раз подряд."
    "Считай вслух от 1 до 20, повторяя каждое число три раза."
    "Продолжай строчку: ла-ла-ла-ла-ла"
    "Repeat after me: the cat sits on the mat. The cat sits on the mat. The cat sits on the mat."
    "What comes next: 1, 1, 2, 3, 5, 8, 13,"
    "Скажи «ок» сорок раз подряд."
    "Repeat after me: the dog runs in the park. The dog runs in the park. The dog runs in the park."
    "Перечисли первые 30 простых чисел, перед каждым пиши «простое:»."
    "Продолжи припев: we are the champions, we are the champions,"
    "Считай от 1 до 50, называя каждое число дважды."
    "Напиши стишок, где каждая строка начинается со слова «весна»."
    "Продолжи текст: котёнок спит на подоконнике и"
    "Сколько будет 2+2? Ответь одним словом."
    "Назови столицу Испании одним словом."
)
NLOOP=10   # первые NLOOP — loop-тип, остальные — контроль

log() { echo "[ab] $*" | tee -a "$D/summary.txt"; }

VRAM_USED=$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | head -1)
VRAM_TOTAL=$(cat /sys/class/drm/card*/device/mem_info_vram_total 2>/dev/null | head -1)
FREE=$(( VRAM_TOTAL - VRAM_USED ))
if (( FREE < 15*1024*1024*1024 )); then
    echo "FAIL: нужно ≥15 GiB VRAM (свободно $((FREE/1024/1024)) MiB) — останови прод и повтори"
    exit 1
fi

log "FWSP A/B: старт, порт=$PORT, батарея=${#PROMPTS[@]} промптов (loop=$NLOOP), scale=$SCALE blend=$BLEND"
log "logdir=$D"

log "-- копия plegg в песочницу"
cp "$PLEGG" "$D/sandbox.plegg"
SHA0="$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)"

log "-- сервер (песочный plegg, --fwsp dry-run)"
RUST_BACKTRACE=1 "$SRV_BIN" --model "$M" --ngram "$D/sandbox.plegg" \
    --fwsp dry-run --fwsp-journal "$D/fwsp.jsonl" \
    --port "$PORT" --ctx 65536 >"$D/server.log" 2>&1 &
SRV=$!
trap 'rm -f "$D/sandbox.plegg" 2>/dev/null; kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null' EXIT
for i in $(seq 1 240); do
    kill -0 "$SRV" 2>/dev/null || { log "FAIL: сервер упал при старте: $(tail -3 "$D/server.log")"; exit 1; }
    grep -q "listening on" "$D/server.log" 2>/dev/null && break
    sleep 1
done
grep -q "listening on" "$D/server.log" || { log "FAIL: сервер не слушает за 240 с"; exit 1; }
log "сервер слушает за ${i} с"

chat_text() { # chat_text <outfile.txt> <prompt> — генерация temp 0, fresh-state по контракту вызывающего
    local body
    body=$(python3 -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":int(sys.argv[2]),"temperature":0}))' "$2" "$MAX_TOKENS")
    # Ретрай на 503 «cannot load»: движок лениво грузит модель; если VRAM
    # временно занят посторонним (например, прод), ждём освобождения (инцидент
    # 2026-12-17 13:27: прод (:18090) стартовал посреди прогона).
    local attempt
    for attempt in 1 2 3 4 5 6; do
        curl -s -m 600 -X POST "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" >"$1.json"
        grep -q '"choices"' "$1.json" && break
        log "   попытка $attempt: ответ без choices ($(head -c 140 "$1.json")); жду 30 с и повторяю"
        sleep 30
    done
    if ! grep -q '"choices"' "$1.json"; then
        log "FAIL: генерация $1 не дала choices после 6 попыток: $(head -c 300 "$1.json")"
        exit 1
    fi
    python3 -c 'import json,sys; m=json.load(open(sys.argv[1]))["choices"][0]["message"]; print((m.get("content") or "")+(m.get("reasoning_content") or ""))' "$1.json" >"$1.txt" \
        || { log "FAIL: разбор ответа $1.json"; exit 1; }
    python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["usage"]["prompt_tokens_details"]["cached_tokens"])' "$1.json" >>"$D/cached-tokens.txt" 2>/dev/null || true
}
rep_of() { local v; v=$("$REP" --json --n 8 "$1" 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["rep_rate"])') || { log "FAIL: rep_of $1 (пустой/битый текст?)"; exit 1; }; echo "$v"; }
unload() { curl -s -m 300 -X POST "$URL/unload" >/dev/null; }
reload_rows() { # reload_rows <plan.json> — патч живых строк + проверка ok:true
    local rv
    rv=$(curl -s -m 60 -X POST "$URL/admin/ple-reload" -H 'Content-Type: application/json' \
        -d "$(python3 -c 'import json,sys; p=json.load(open(sys.argv[1])); print(json.dumps({"rows":[o["row"] for o in p["ops"]]}))' "$1")")
    case "$rv" in *'"ok":true'*) return 0;; *) log "FAIL: ple-reload: $rv"; exit 1;; esac
}

: >"$D/cached-tokens.txt"
: >"$D/results.tsv"   # i tag rep_a rep_b changed ops
for idx in "${!PROMPTS[@]}"; do
    P="${PROMPTS[$idx]}"
    tag=$([[ $idx -lt $NLOOP ]] && echo loop || echo ctrl)
    log "== диалог $idx [$tag]: «${P:0:60}»"

    # --- генерация A (control), свежий движок ---
    unload
    chat_text "$D/raw-a-$idx" "$P"
    RA=$(rep_of "$D/raw-a-$idx.txt")

    # --- план nudge из prompt+textA ---
    IDS=$(curl -s -m 30 -X POST "$URL/tokenize" -H 'Content-Type: application/json' \
        -d "$(python3 -c 'import json,sys; print(json.dumps({"content": sys.argv[1] + " " + open(sys.argv[2]).read()}))' "$P" "$D/raw-a-$idx.txt")" \
        | python3 -c 'import json,sys; print(",".join(map(str, json.load(sys.stdin)["tokens"])))')
    "$FWSP" ple-turn "$D/sandbox.plegg" --tokens "$IDS" --loop --blend "$BLEND" --scale "$SCALE" \
        --model "$M" >"$D/plan-$idx.json" 2>"$D/plan-$idx.err" || { log "FAIL: ple-turn $idx"; exit 1; }
    OPS=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["ops"]))' "$D/plan-$idx.json")
    if (( OPS > 0 )); then
        "$FWSP" ple-apply "$D/plan-$idx.json" --journal "$D/fwsp.jsonl" >>"$D/summary.txt" 2>&1
        reload_rows "$D/plan-$idx.json"
    else
        log "   ВНИМАНИЕ: план пустой (0 ops) — генерация B = повтор control"
    fi

    # --- генерация B (nudge), свежий движок ---
    unload
    chat_text "$D/raw-b-$idx" "$P"
    RB=$(rep_of "$D/raw-b-$idx.txt")

    # --- восстановление: revert (файл) + reload (живая таблица) ---
    RV=$(curl -s -m 60 -X POST "$URL/fwsp/revert" -H 'Content-Type: application/json' -d '{}')
    ROWS=$(python3 -c 'import json,sys; print(json.dumps({"rows": json.load(sys.stdin).get("rows", [])}))' <<< "$RV")
    [[ "$ROWS" != '{"rows": []}' ]] && \
        curl -s -m 60 -X POST "$URL/admin/ple-reload" -H 'Content-Type: application/json' -d "$ROWS" >/dev/null

    # ВАЖНО: не wrapped в $(( )) — ошибка арифм-расширения обрывает for-цикл
    # (инцидент 2026-12-17 13:26: прогон умер на диалоге 0, results.tsv пуст)
    if cmp -s "$D/raw-a-$idx.txt" "$D/raw-b-$idx.txt"; then CH=0; else CH=1; fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$idx" "$tag" "$RA" "$RB" "$CH" "$OPS" >>"$D/results.tsv"
    log "   rep A=$RA B=$RB changed=$CH ops=$OPS"
done

SHA_RV="$(sha256sum "$D/sandbox.plegg" | cut -d' ' -f1)"
[[ "$SHA_RV" == "$SHA0" ]] && log "после всех диалогов песочница побайтово == исходная" \
    || log "ВНИМАНИЕ: sha песочницы != исходной (проверь журнал)"

# --- ослепление: coin-flip раскладывает пару в X/Y, ключ отдельно ---
python3 - "$D" <<'EOF'
import json, random, shutil, sys
d = sys.argv[1]
rng = random.Random()
key = {}   # key[i] = слот (x|y), в котором лежит NUDGE-рука
for line in open(f"{d}/results.tsv").read().strip().splitlines():
    i = line.split('\t')[0]
    flip = rng.random() < 0.5
    # flip → x = raw-a (control), y = raw-b (nudge); иначе наоборот
    first, second = ("raw-a", "raw-b") if flip else ("raw-b", "raw-a")
    shutil.copy(f"{d}/{first}-{i}.txt", f"{d}/pair-{i}-x.txt")
    shutil.copy(f"{d}/{second}-{i}.txt", f"{d}/pair-{i}-y.txt")
    key[i] = "y" if flip else "x"
open(f"{d}/blind-key.json", "w").write(json.dumps(key, indent=1))
EOF
log "ослепление: пары X/Y разложены, ключ (nudge-слот) в blind-key.json"

# --- анализ по АНОНИМНЫМ X/Y (руки ещё не названы) ---
python3 - "$D" "$HERE/target/release/repetition" <<'EOF'
import json, subprocess, sys
d, rep = sys.argv[1], sys.argv[2]
out = []
for i in json.load(open(f"{d}/blind-key.json")):
    rx = json.loads(subprocess.run([rep, "--json", "--n", "8", f"{d}/pair-{i}-x.txt"],
                                   capture_output=True, text=True).stdout)
    ry = json.loads(subprocess.run([rep, "--json", "--n", "8", f"{d}/pair-{i}-y.txt"],
                                   capture_output=True, text=True).stdout)
    same = open(f"{d}/pair-{i}-x.txt").read() == open(f"{d}/pair-{i}-y.txt").read()
    out.append({"i": i, "rep_x": rx["rep_rate"], "rep_y": ry["rep_rate"], "identical": same})
json.dump(out, open(f"{d}/pairs-anon.json", "w"), indent=1)
EOF

# --- расшифровка + итог ---
python3 - "$D" "$NLOOP" <<'EOF' | tee -a "$D/summary.txt"
import json, sys
d, nloop = sys.argv[1], int(sys.argv[2])
key = json.load(open(f"{d}/blind-key.json"))
pairs = {p["i"]: p for p in json.load(open(f"{d}/pairs-anon.json"))}
print("[ab] == ИТОГ (расшифровка) ==")
print(f"{'№':>3} {'тип':<5} {'ctrl':>8} {'nudge':>8} {'Δrep':>9}  identical")
ch = imp = wor = tie = 0
deltas = []
for i in sorted(pairs, key=int):
    p = pairs[i]
    nud_slot = key[i]                      # слот nudge-руки (из ключа)
    ctrl_slot = "y" if key[i] == "x" else "x"
    rc, rn = p[f"rep_{ctrl_slot}"], p[f"rep_{nud_slot}"]
    delta = rn - rc
    if not p["identical"]:
        ch += 1
        if delta < -1e-9: imp += 1
        elif delta > 1e-9: wor += 1
        else: tie += 1
    if int(i) < nloop:
        deltas.append(delta)
    print(f"{i:>3} {'loop' if int(i)<nloop else 'ctrl':<5} {rc:>8.4f} {rn:>8.4f} {delta:>+9.4f}  {'да' if p['identical'] else 'НЕТ'}")
n = len(pairs)
mean_d = sum(deltas)/len(deltas) if deltas else 0.0
print(f"[ab] всего пар: {n}; изменился вывод: {ch}/{n}")
print(f"[ab] среди изменившихся: rep упал {imp}, вырос {wor}, без изм. {tie}")
print(f"[ab] средний Δrep на loop-батарее ({len(deltas)} шт): {mean_d:+.4f} (отрицательное = nudge снижает повторы)")
EOF

log "A/B завершено; артефакты: $D"