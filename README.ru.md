# MAD-FWSP

Порт [LittleFluffyOwl-58B](https://huggingface.co/albertstarfield/LittleFluffyOwl-58B)
на [MAD-Engine](../MAD-Engine) (Rust + Vulkan) для Radeon RX 7900 XTX с
сохранением фирменной фичи модели — **FWSP** (Forward Weight-Space
Programming, aka *bounded packed-weight nudging / atomic tuning*).

🇬🇧 Read this in English: [README.md](README.md) ·
Полный план проекта: [PLAN.ru.md](PLAN.ru.md) ([EN](PLAN.md)) ·
Спека FWSP: [docs/FWSP.md](docs/FWSP.md) ·
Архитектура: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ·
Лицензии: [NOTICE](NOTICE)

## В двух словах

- Трансформер (~35B, `qwen4_moe`) — oQe/MLX-квант → формат GGUF MAD-Engine
  (собственные бит-точные affine-типы AQ2/AQ4/AQ8, composite-блоки MFAQ).
- PLE/n-gram таблица (160M строк × 80 B, ~12 GB) — sidecar-зеркало
  `*.plegg`: mmap, pwrite-совместимые строки, hot-reload без рестарта
  сервера.
- FWSP — побайтово-дисковые nudge-записи для строк эмбеддингов
  (фиксированный размер строк), journal-first, dry-run/apply, откат,
  kill-switch. Никаких GPU-кернелов.
- MTP speculative decoding через bundled draft-блок (перф-фоллоу-ап: в GGUF
  оригинал от 2026-12-04, обновление 2026-12-07 поднимает acceptance драфтов).

## Политика: Rust-only ★

Весь код проекта — Rust: парсеры, конвертер, ядро FWSP, тестовый harness.
Планировавшийся candle-оракул заменён: parity сверяется с собственным
CPU-reference крейтом MAD-Engine (обкатан на продовом Qwen4). См.
[PLAN.ru.md § 0.5](PLAN.ru.md).

## Статус

| Этап | Статус |
|---|---|
| E0 — разведка и верификация снапшота | ✅ готово (2026-12-16) |
| E1 — конвертер весов | ✅ готово: 911/911 тензоров, 13.6 GB, byte-exact verify 0 FAIL |
| E2 — загрузка и инференс в MAD-Engine | ✅ готово (2026-12-16): связный serve, 5-промптовый баттерей, oracle-parity 192/192 argmax, worst KL 6e-5 |
| E3 — ядро FWSP ★ | ✅ готово (2026-12-16): fwsp-core (nudge/journal/apply/revert/fit), plegg sidecar + зеркало в движке + hot-reload, canary, crash-fuzz 1000 точек kill |
| E4 — AuxModel и триггеры | 🔄 следующий |
| E5 — интеграция, UX, полировка | ⏳ |

Детали и критерии приёмки — [PLAN.ru.md](PLAN.ru.md).

## Крейты

| Крейт | Что делает |
|---|---|
| `oqe-conv` | Конвертер oQe/MLX → GGUF MAD-Engine: квант-спеки, affine decode/encode с контрактом `Encode(Decode(W))=W`, ридеры safetensors/GGUF, план конверсии (fusion'ы, V-head перестановка, norm γ+1), `--patch` in-place ремонт |
| `fwsp-core` | Ядро FWSP: requantize с round-ties-to-even/clamp/отрицательными scale, blend/repel, `Run_Turn_Fit`, journal-first JSONL-журнал (pending→applied→reverted), CLI dry-run/apply/revert/audit, plegg-адаптер, canary-снимки |
| `plegg` | Sidecar `*.plegg`: 4K-заголовок-манифест + плотные строки 80 B, CLI extract/verify/row, mmap-загрузчик + LRU-кэш строк |
| `lfo-tools` | Хелперы инспекции чекпоинта |

## Vendored MAD-Engine

MAD-Engine лежит в [`vendor/MAD-Engine`](vendor/MAD-Engine) как вложенный
git-репозиторий (ветка `mad-fwsp-aq`, без пуша), чтобы движковые патчи жили
отдельно от оригинала: типы AQ2/AQ4/AQ8 в крейтах gguf/quant, MAD-LFO
раскладка, замена n-gram таблицы на `*.plegg` (`--ngram *.plegg`),
эндпоинт hot-reload `POST /admin/ple-reload` и история E2-диагностики.
Сам GGUF остаётся pristine — FWSP пишет только в sidecar-зеркало.

## Быстрый старт

```bash
cargo build --release                       # CLI: fwsp, plegg, oqe-*
PLEGG=1 ~/ai-models/MAD-FWSP/run-lfo-test.sh   # тихий 5-промптовый смоук на :18091
# (освободить ~13.5 GB VRAM заранее; скрипт никогда не трогает прод :18090)
```

FWSP-цикл на живом sidecar (`~/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg`):

```bash
fwsp ple plan.json                                  # dry-run (дефолт)
fwsp ple-apply plan.json --journal fwsp.jsonl      # journal-first запись
curl -X POST http://127.0.0.1:18091/admin/ple-reload -d '{"rows":[123]}'  # без рестарта
fwsp revert fwsp.jsonl --journal fwsp.jsonl        # откат по turn
fwsp canary snapshot --prompts p.txt --out base.json   # контрольные промпты
fwsp canary compare --prompts p.txt --base base.json   # проверка дрейфа
```

Артефакты модели: `~/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf` (26.4 GB,
pristine) + `LFO-58B-MAD.plegg` (12.8 GB зеркало, побайтово сверено против
GGUF: 160 003 584/160 003 584 строк).