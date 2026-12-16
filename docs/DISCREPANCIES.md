# DISCREPANCIES — сверка docs ↔ реальный чекпоинт (Этап 0)

Блокирующих расхождений **не найдено**. Зафиксированы уточнения:

| # | Что говорили docs | Что в реальности | Влияние |
|---|---|---|---|
| 1 | ATOMICTUNING: nudge-строки «weight U32 [vocab, 128], scales/biases [vocab, 16], group 64, 512 B» | Это **AuxModel embedding**-строки. У **n-gram таблицы** своя геометрия: [1 250 028, 16 words] U32, scales/biases [row, 4], group **32**, строка **80 B** | Два разных nudge-таргета; в Rust-ядре параметризуем геометрию (group_size, words), а не хардкодим |
| 2 | README: «21B n-gram/PLE embedding table» | Подтверждается: 128 heads × 1 250 028 × 128 = 20.5B значений (4-бит → 10.24 GB weight + 2.56 GB scales/biases) | — |
| 3 | README-security: скан на коммите `e65c478` | HEAD снапшота — `d952141` (новее) | При pull новых коммитов — ре-скан + дифф ATOMICTUNING.md |
| 4 | «Ple SSD offload», «PLE nudge writes» звучат как отдельная подсистема | PLE = те же n-gram hash-головы; «PLE SSD offload» — стриминг этих же тензоров | Упрощает: один механизм стриминга + один механизм pwrite |
| 5 | Ожидание «PLE-таблицы — кастомная нетензорная сущность» (риск E1) | Таблица — обычные safetensors-тензоры с авто-детектом геометрии | **Риск снижен**: sidecar не нужен, layout уже фикс-строчный |

## Открытые вопросы (не блокируют E1)

- [ ] Точная точка интеграции n-gram/PLE bias в forward (нужен спайк по коду
      oMLX / `activeMoe_*.py` / `bridge_qwen.py`) — этап 2.
- [ ] Семантика `layer_multipliers` / `splitmix64` — вычитаем из Ada-исходников
      (`littlefluffyowl_ngram_rw.ads` + FFI) при порте в Rust.
- [ ] Работоспособность vision-ветки в снапшоте — отложено (v1 text-only).
- [ ] `ngram_vocab_size_base=10M` vs фактические 1 250 028 строк/голову —
      маппинг через `ngram_heads_vocab_sizes`/`offsets`; проверить при порте
      `map_row`.