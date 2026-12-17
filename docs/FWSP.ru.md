# FWSP — Forward Weight-Space Programming (user spec)

| 🌐 | 🇬🇧 English | 🇷🇺 Русский |
|---|---|---|
| **README** | [README.md](../README.md) | [README.ru.md](../README.ru.md) |
| **Plan** | [PLAN.md](../PLAN.md) | [PLAN.ru.md](../PLAN.ru.md) |
| **Docs** | [FWSP spec](FWSP.md) · [Architecture](ARCHITECTURE.md) · [NOTICE](../NOTICE) | [FWSP](FWSP.ru.md) 📍 · [Architecture](ARCHITECTURE.ru.md) |

FWSP — это пользовательская спека механизма **bounded packed-weight
nudging** из [LittleFluffyOwl-58B](https://huggingface.co/albertstarfield/LittleFluffyOwl-58B)
(«atomic tuning»), портированная в этот проект 1:1 на Rust
(crate [`fwsp-core`](../crates/fwsp-core)).

## Что это и чем НЕ является

- **Есть:** ограниченный, обратимый nudge выбранных строк packed-таблицы
  (PLE/n-gram) на уровне байтов диска. Только повтор-связанный bounded
  n-gram bias.
- **Нет:** fine-tuning, loss, градиенты, backprop, оптимизатор, ретрейнинг.
  Нет гарантии, что `blend` всегда overcoming квантизацию («no-change» /
  saturation — нормальны). Нет семантического верификатора истинности.
  Full cluster/expert learning осознанно не реализован.

## Математика строки (oQe / MLX affine-quant, gs=64)

Строка 80 B: `[codes 64 B][scales 8×BF16][biases 8×BF16]`; код 4-bit,
8 кодов на U32 (low nibble first).

```
value = scale * q + bias          (на группу из 64 значений)
q'    = clamp(round_even((v − bias) / scale), 0, 15)
```

Инварианты, перенесённые дословно из спеки:

- `scale == 0` → строка отклоняется (round-trip невозможен);
- обязательный pre-check `Encode(Decode(W)) == W` (round-even,
  `roundTiesToEven`); отказ round-trip → строка пропускается;
- не-конечные scales/biases → отказ;
- отрицательные scale законны; переполнение → clamp;
- переписывается **только** weight-блок (512 B); scales/biases
  оригинальные сохраняются побайтово.

Операции (crate `fwsp-core`, модуль `nudge`):

| Операция | Формула | Когда |
|---|---|---|
| `blend` | `v' = (1−β)·target + β·donor` | обычный nudge |
| `repel` | `v' = target + β·(target − donor)` | `loop_detected` (синтаксический) |
| `values` | абсолютные v' из плана | результат `aux_nudge_turn` |
| `fit` | re-fit на группу (отдельно, НЕ в auto-turn) | `Run_Turn_Fit` |

## `aux_nudge_turn` (автономный ход)

Контракт из `littlefluffyowl_aux_nudge.ads`, порт — `crates/fwsp-core/src/auxturn.rs`:

- `Max_Selected = 16` строк на ход; `Max_Sequence = 65536` токенов
  (хвост обрезается);
- позиции — равномерно распределённые `min(count, 16)`, первая = 1;
- dedup first-wins; donor = среднее латентов **остальных** валидных строк
  (нужно ≥2 валидных);
- `blend = 0.02` по умолчанию; при `loop_detected` — `repel`;
- латент 1024 float/строку (aux-эмбеддер `Qwen3-Embedding-0.6B`).

## Серверный контур (vendored MAD-Engine)

Сервер, запущенный с `--fwsp off|dry-run|apply --ngram <sidecar.plegg>`,
поднимает control-plane FWSP (ветка `mad-fwsp-aq`, локально):

```
GET  /fwsp/status          # режим, kill-switch, сводка журнала
GET  /fwsp/journal/tail?n  # последние n строк журнала
POST /fwsp/revert          # {"turn_id": "..."} или {} — откат
```

`FWSP_AUTO_APPLY=0` понижает apply до dry-run. Реверт использует тот же
fwsp-core (CORRUPT-refusal). После revert — `POST /admin/ple-reload` с
вернувшимися `rows` (тело ответа), чтобы живая таблица совпала с диском.

## Безопасность записи

1. **Journal-first**: запись в journal (JSONL, `begin → write → finish`)
   до изменения диска; краш посреди хода → журнал скажет, что не
   завершено; malformed-строки карантинятся.
2. **Dry-run по умолчанию**: `fwsp ple plan.json` ничего не пишет.
3. **Kill-switch**: `FWSP_AUTO_APPLY=0` (уровень fwsp) и
   `FWSP_NUDGE_APPLY=0` (уровень `run-aux-nudge.sh`) — apply
   отменяется, процесс завершается штатно.
4. **Revert**: `fwsp revert journal.jsonl` откатывает ходы по журналу.
5. **Canary**: `fwsp canary snapshot|compare` — контрольные промпты
   против living-сервера, дрейф виден до и после.
6. **Hot-reload**: `POST /admin/ple-reload` на движке — подхват строк
   без рестарта сервера. GGUF остаётся pristine; FWSP пишет только
   в sidecar `*.plegg`.

## CLI (бин `fwsp`)

```bash
fwsp ple plan.json                     # dry-run nudge (blend|repel|values)
fwsp ple-apply plan.json --journal j.jsonl
fwsp ple-turn --tokens 1,2,3 --plegg p.plegg   # план из токенов + loopguard
fwsp ple-turn ... --model m.gguf       # engine-accurate row targeting
fwsp aux ...                           # aux-путь (+ fit)
fwsp aux-turn ckpt --tokens ... --loop # ручной nudge-ход
fwsp revert j.jsonl                    # откат
fwsp list / audit                      # журнал
fwsp canary snapshot|compare           # дрейф
```

`ple-turn --model <gguf>` адресует строки PLE так же, как движок:
таблица plegg — это хеш-таблица n-gram-контекстов (биграм/триграм токена
и двух предыдущих), а не таблица по id токена. С `--model` `ple-turn`
читает PLE-конфиг из GGUF и бьёт по строкам, которые декодер реально
gather-ит для данной последовательности токенов (до 16 строк).
Расстановка зависит от режима: с `--loop` — регион повторённых n-gram'ов
(позиции 2-го и последующих вхождений повторяющихся окон токенов,
round-robin по heads; луп живёт в середине текста, хвост — это просто
конец); без `--loop` — tail-first по хвосту контекста. Без флага —
легаси-режим «id токена = номер строки», который nud-ит строки, не
связанные с контекстом; сохранён только для совместимости со старыми
харнессами.

Оркестратор `run-aux-nudge.sh`: `ple-turn` → план → loopguard-метка →
опциональный semgate (`GET`-гейт 0.92 на косинус эмбеддингов; exit 2 →
регенерация плана с `--loop` force) → dry-run всегда → apply только при
`--apply` и обоих kill-switch. «Ход чист» → exit 0 без записи.

## Наблюдения из живых прогонов (спека, не баги)

- blend 0.02 на реальных данных часто даёт «unchanged» — квантизация
  глотает малый сдвиг; это ожидаемое поведение спеки.
- semgate 0.92 ловит near-verbatim повторы (identical → 0.99998);
  «тот же текст + 2-символьный хвост» → ~0.89, ниже гейта.

