# MAD-FWSP — Architecture

| 🌐 | 🇬🇧 English | 🇷🇺 Русский |
|---|---|---|
| **README** | [README.md](../README.md) | [README.ru.md](../README.ru.md) |
| **Plan** | [PLAN.md](../PLAN.md) | [PLAN.ru.md](../PLAN.ru.md) |
| **Docs** | [FWSP spec](FWSP.md) · [Architecture](ARCHITECTURE.md) 📍 · [NOTICE](../NOTICE) | 🇷🇺 саммари внутри каждой страницы |

Детальный план и статус — таблица «Plan» выше;
пользовательская спека FWSP — [docs/FWSP.md](FWSP.md).

## Слои системы

```
HF checkpoint (MLX oQe, Apache-2.0)
   │  oqe-conv / mlx2gguf  (Rust, детерминированный)
   ▼
LFO-58B-MAD.gguf (pristine, 26.4 GB, MAD-LFO layout, AQ2/AQ4/AQ8)
LFO-58B-MAD.plegg (sidecar, 12.8 GB, 160 003 584 × 80 B, byte-verified)
AuxModel: Qwen3-Embedding-0.6B-BF16.gguf (донор-латенты)
          Qwen3.5-0.8B-BF16.gguf (nudge-позиции/черновик)
   │
   ▼  MAD-Engine (vendored, MIT): mmap GGUF + plegg-зеркало,
      per_layer_token_embd по token id, POST /admin/ple-reload
   │
   ▼  FWSP-контур: fwsp-core + loopguard + semgate + guard
```

## Крейты workspace

| Крейт | Назначение |
|---|---|
| `oqe-conv` | инспекция/конвертация oQe→GGUF (AQ2/AQ4/AQ8, composite MFAQ) |
| `mlx2gguf` | конвертеры чекпоинтов (Qwen3.5-0.8B и др.) в GGUF для llama.cpp |
| `plegg` | sidecar PLE: 4K-заголовок + плотные 80 B строки; extract/verify/row |
| `fwsp-core` | ядро FWSP: apply/revert/journal/canary/nudge/aux/auxturn/inter |
| `loopguard` | детектор циклов: shingle-Jaccard 0.78 + cosine 0.92 |
| `semgate` | семантический гейт: raw-TCP embedder-клиент, JSON FIFO 8 |
| `guard` | 1:1 порты Ada/SPARK слоёв (embed_memo, context_memory) |
| `lfo-tools` | утилиты: `lfo-inspect`, `lfo-manifest` (SHA-256) |

Vendored `vendor/MAD-Engine` — отдельный git-репозиторий (ветка
`mad-fwsp-aq`, только локально): патчи gguf/quant/api, `--ngram *.plegg`,
hot-reload. Никогда не пушится; оригинальный движок не изменяется.

## Ключевые форматы

- **GGUF oQe**: U32 packed codes (low nibble first, 8/u32), BF16
  scales/biases, gs=64; кастомные типы AQ2=100/AQ4=101/AQ8=102;
  tensor-заголовок MFAQ 32 B. Оффсеты тензоров — section-relative
  (контракт установленного llama.cpp-ридера).
- **plegg**: 4K-заголовок (magic/rows/source-manifest) + dense rows
  80 B `[codes 64][scales 8][biases 8]`, побайтовые срезы GGUF →
  pwrite-совместимо; движок патчит owned-строки по token id.
- **Journal**: JSONL, `begin → … → finish`, revert по id, карантин
  malformed.

## Контур FWSP (runtime)

1. Токены хода → `aux_nudge_turn` (positions/dedup/donor/blend|repel).
2. Loopguard: синтаксический (Jaccard) + семантический (cosine gate).
3. semgate (опц.): эмбеддинг ответа через живого embedder, exit 2 →
   force-repel.
4. `fwsp ple-apply` (dry-run по умолчанию): pre-check round-trip,
   запись weight-блоков, journal-first.
5. `POST /admin/ple-reload` — hot-reload без рестарта.
6. Canary + revert — дрейф и откат.

Политика безопасности GPU/системы: ошибки вместо паник (no desktop
kill), production-порт никогда не трогается, `/tmp` — tmpfs (эфемерен).

## Тестовая стратегия

- Byte-exact round-trip (`--verify` 911/911 composite-блоков).
- Юнит-тесты во всех крейтах (34 fwsp-core + 10 guard + …), `cargo test
  --workspace`.
- Live-смоук `run-lfo-test.sh` (порт 18091, прод 18090 не трогается).
- Loopguard A/B, canary-сравнение, 24h soak (E5 финал).

---

## Русская сводка

Слои: HF-чекпоинт → конвертеры (oqe-conv/mlx2gguf) → pristine GGUF +
plegg-sidecar → vendored MAD-Engine (mmap + hot-reload) → FWSP-контур
(fwsp-core, loopguard, semgate, guard). FWSP-ход: токены → aux_nudge_turn
(≤16 строк, blend/repel) → гейты цикла → dry-run/apply с journal-first →
hot-reload → canary/revert. Vendored-движок патчится только локально
(ветка mad-fwsp-aq, без пуша); прод Qwen4 на :18090 не трогается.