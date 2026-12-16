# DISCREPANCIES — сверка docs ↔ реальный чекпоинт (Этап 0)

Блокирующих расхождений **не найдено**. Зафиксированы уточнения:

| # | Что говорили docs | Что в реальности | Влияние |
|---|---|---|---|
| 1 | ATOMICTUNING: nudge-строки «weight U32 [vocab, 128], scales/biases [vocab, 16], group 64, 512 B» | Это **AuxModel embedding**-строки. У **n-gram таблицы** своя геометрия: [1 250 028, 16 words] U32, scales/biases [row, 4], group **32**, строка **80 B** | Два разных nudge-таргета; в Rust-ядре параметризуем геометрию (group_size, words), а не хардкодим |
| 2 | README: «21B n-gram/PLE embedding table» | Подтверждается: 128 heads × 1 250 028 × 128 = 20.5B значений (4-бит → 10.24 GB weight + 2.56 GB scales/biases) | — |
| 3 | README-security: скан на коммите `e65c478` | HEAD снапшота — `d952141` (новее) | При pull новых коммитов — ре-скан + дифф ATOMICTUNING.md |
| 4 | «Ple SSD offload», «PLE nudge writes» звучат как отдельная подсистема | PLE = те же n-gram hash-головы; «PLE SSD offload» — стриминг этих же тензоров | Упрощает: один механизм стриминга + один механизм pwrite |
| 5 | Ожидание «PLE-таблицы — кастомная нетензорная сущность» (риск E1) | Таблица — обычные safetensors-тензоры с авто-детектом геометрии | **Риск снижен**: sidecar не нужен, layout уже фикс-строчный |

## Новые находки этапа E1 (2026-12-16)

| # | Находка | Доказательство |
|---|---|---|
| 6 | **Эксперты `switch_mlp` основной модели — 2-бит, gs=64** (120 тензоров, ~32B значений). В config.json они покрыты только defaults верхнего уровня (`bits: 2, group_size: 64`) — override-записей нет | Shape-арифметика: [256,512,128] words × 16 codes = 2048 = hidden_size, scales [.,.,32] → gs=64 ✓; статистика decode: std=0.027 (весьма правдоподобно), альтернативные гипотезы 4/32 и 4/64 дают несовместимые геометрии; round-trip 400/400 byte-exact |
| 7 | Полная карта кванта: experts **2/64**, MTP switch **4/64**, shared_expert **8/128**, full-attn **8/64**, n-gram **4/32**, embed/lm_head **4/64** | oqe-check: все 6 категорий, 1200/1200 строк round-trip byte-exact |
| 8 | Численный edge case формата: при \|scale·q\| ≪ \|bias\| (разница bf16-экспонент > 48) round-trip ломается из-за потери f64-точности в `s·q+b`. В реальных весах не встречается (проверено); proptest-фильтр документирован | proptest minimal failing: scale 0x8001, bias 0x1781 |

## Открытые вопросы (не блокируют E1)

- [ ] Точная точка интеграции n-gram/PLE bias в forward (нужен спайк по коду
      oMLX / `activeMoe_*.py` / `bridge_qwen.py`) — этап 2.
- [ ] Семантика `layer_multipliers` / `splitmix64` — вычитаем из Ada-исходников
      (`littlefluffyowl_ngram_rw.ads` + FFI) при порте в Rust.
- [ ] Работоспособность vision-ветки в снапшоте — отложено (v1 text-only).
- [ ] `ngram_vocab_size_base=10M` vs фактические 1 250 028 строк/голову —
      маппинг через `ngram_heads_vocab_sizes`/`offsets`; проверить при порте
      `map_row`.