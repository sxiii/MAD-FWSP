# CHECKPOINT_MANIFEST — LittleFluffyOwl-58B (Этап 0)

- **HF-репо:** `albertstarfield/LittleFluffyOwl-58B`
- **Зафиксированный коммит снапшота:** `d952141` (HEAD на 2026-12-16; README-security
  ссылается на более старый `e65c478` — репо活 động, диффить при обновлениях)
- **Формат:** safetensors, `__metadata__: {"format": "mlx"}`, 6 шардов,
  3260 тензоров, **27.265 GB**
- **Скачивание:** `hf download` → `.downloads/lfo58b/` (в фоне, старт 05:38)
- **Проверка layout:** `tools/inspect_st.py` — геометрия сверена с
  `ngramRw_LittleFluffyOwl_Qwen4Adpt.py` и `config.json`: **OK, расхождений нет**
  (см. DISCREPANCIES.md — не расхождения, а уточнения)

## Архитектура (из config.json)

| Параметр | Значение |
|---|---|
| model_type | `qwen4_moe` (`Qwen4MoeForConditionalGeneration`) — **та же база, что у MAD-Engine** |
| Слои | 40, гибрид: `linear_attention` ×30 + `full_attention` ×10 (каждое 4-е) |
| Attention | 16 q / 2 kv heads, head_dim 256, partial_rotary 0.25, mRoPE |
| MoE | 256 кластеров, 8 на токен, shared expert (intermediate 512) |
| Hidden | 2048, vocab 248320, hyper-connections (hc_count 4, lowrank 256) |
| N-gram/PLE | ngram_size=3, heads_per_ngram=8 → **16 логических голов**, ple_embed_dim=2048, split_ngram_parts=128 |
| MTP | 1 слой full_attention (draft), rope_theta 1e7 |
| Vision | vision_tower в bf16 (SigLIP-подобный, patch 16) — **не квантован** |
| Квант | mlx affine mixed: 4-бит (group 64) для experts/attn, 8-бит (group 64/128) для shared_expert/gates/norms |

## Распределение по шардам/категориям

| Категория | Тензоров | GB |
|---|---|---|
| transformer (40 слоёв, квант 4/8-бит) | 2451 | 12.00 |
| **n-gram таблица** (weight+scales+biases) | 384 | **12.84** |
| vision_tower (bf16) | 337 | 0.89 |
| embed_tokens + lm_head (4-бит) | 6 | 1.09 |
| MTP-слой | 76 | 0.49 |
| прочее (гости, meta) | — | ~0.9 |

## N-gram / PLE таблица — геометрия (верифицировано)

- Ключи: `{prefix}.shards.{0..127}.weight|scales|biases` +
  `…weight_scale` (глобальный BF16), `ngram_heads_vocab_sizes[16]`,
  `ngram_heads_offsets[16]` (I64)
- **128 физических shard-голов** = 16 логических × 8 частей
  (`split_ngram_parts`-маппинг через `map_row`)
- Форма: weight `[1 250 028, 16]` U32, scales/biases `[1 250 028, 4]` BF16
- **Строка = 80 байт** (64 B weight + 8 B scales + 8 B biases),
  row_values = 2048/16 = 128, **group_size = 32**
- Суммарно: 128 × 1 250 028 × 128 ≈ **20.5B значений** — это и есть «≈21B PLE»
- Dekod: nibble low-first (`0x12345678 → q = 8,7,6,5,4,3,2,1`),
  `value = global_scale * (scale * q + bias)`, affine (bias аддитивный)
- Поиск строки: `token_row()` — n-граммы (bigram+trigram) → splitmix64-mix с
  `layer_multipliers` → hash → `(shard_head, local_row)`; EOS-aware сдвиги;
  всё вычисляется в Ada-ядре (портится в Rust тривиально)

## Точки записи FWSP (два независимых механизма — ВАЖНО)

1. **n-gram hash-строки** (`ngramRw_*.py`, 80 B/строка): in-place pwrite
   только weight-диапазона, scales/biases не трогаются; backup
   `ngram-backups.jsonl` (64 байта before); dry-run по умолчанию; `--apply` +
   fsync; после записи **обязателен reload** сервера.
2. **AuxModel embedding-строки** (ATOMICTUNING.md, 512 B/строка, group 64):
   `q' = clamp(round_even((v-b)/s), 0, 15)`, blend 0.02, ≤16 строк/ход;
   плюс opt-in `Run_Turn_Fit` (re-fit scale/bias на группу).
3. Журнал: **SQLite `ngramQueue`** — `journal_begin/journal_finish`,
   old/new bytes + offsets + blend BEFORE write, `journal_audit/journal_revert`.
   Crash-safety: journal-first, запись строки после fsync журнала.

## AuxModel (отдельные чекпоинты, качаются вместе)

- `Qwen3-Embedding-0.6B-4bit-DWQ` — route-2 semantic embedder (nudge-таргет)
- `Qwen3.5-0.8B-4bit` — specprefill draft / head=101

## Выводы для E1/E2

1. **Sidecar-формат для PLE не изобретаем** — таблица уже ordinary safetensors
   с фикс-строчной геометрией. Берём как есть (raw-файл + mmap) или пакуем в
   наш контейнер с тем же layout; nudge = pwrite 64 B по offset.
2. Трансформер (12 GB, 4/8-бит mix) → конвертер oQe→GGUF/нативный формат
   MAD-Engine; архитектура у MAD-Engine уже есть (Qwen4-35B-A3B).
3. Vision (0.89 GB bf16) — v2, не v1.
4. Embedding-таблицы main-модели ([248320, 512 words], group 64) — конверт
   как обычные quant-тензоры.