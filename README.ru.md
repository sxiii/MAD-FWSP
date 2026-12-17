# MAD-FWSP

Порт [LittleFluffyOwl-58B](https://huggingface.co/albertstarfield/LittleFluffyOwl-58B)
на [MAD-Engine](../MAD-Engine) (Rust + Vulkan) для Radeon RX 7900 XTX с
сохранением фирменной фичи модели — **FWSP** (Forward Weight-Space
Programming, aka *bounded packed-weight nudging / atomic tuning*).

| 🌐 | 🇬🇧 English | 🇷🇺 Русский |
|---|---|---|
| **README** | [read in English](README.md) | 📍 вы здесь |
| **План** | [PLAN.md](PLAN.md) | [PLAN.ru.md](PLAN.ru.md) |
| **Доки** | [FWSP spec](docs/FWSP.md) · [Architecture](docs/ARCHITECTURE.md) · [NOTICE](NOTICE) | [FWSP](docs/FWSP.ru.md) · [Architecture](docs/ARCHITECTURE.ru.md) |

## Как родился этот проект

Стоит увидеть умную и интересную идею — сразу тянусь за ней: так я наткнулся
на концепцию FWSP (Forward Weight-Space Programming) и сразу ощутил её
потенциал. Порывшись в сети, я также нашёл HF-репозиторий LittleFluffyOwl, где
автор объяснил не только то, почему FWSP — хорошая идея, но и свою
мотивацию. Цитирую его мотивацию вкратце — это важно; оригинал (на английском)
и остальное — [здесь](https://huggingface.co/albertstarfield/LittleFluffyOwl-58B/blob/main/Motivation.md):

>> **Почему этот проект существует** *(перевод; оригинал — по ссылке)*
>>
>> Я разочарован централизованно размещёнными коммерческими моделями, которые могут провалить задачу, не сказав, что произошло. Я хочу локальные, проверяемые, обратимые инструменты, которые не предают и не ударяют в спину оператора тихо, не скрывают прошлый провал, неутвердительно не заявляют, что всё было хорошо, не отбрасывают релевантный контекст, не отвергают обдуманную позицию лишь потому, что она не статус-кво, или не делают сам статус-кво мерилом достоверности.
>>
>> Я хочу систему, которая говорит, что она предприняла, что проверила, что не смогла проверить, что провалилось, что изменилось, что откачено, что осталось неизвестным и какие нужны доказательства. Первая ошибка или несогласие могут быть исправлены; последующие утверждения, что ошибки не было, не должны опираться на уверенность, повторение, авторитет, эмоции, популярность, инерцию положения или молчание.
>>
>> Это заявление личной мотивации, а не доказательство о каждом провайдере и не утверждение, что какое-то названное учреждение, демографическая группа, источник, модель или человек исключительно прав, исключительно виноват или исключительно чист.

Единственное, с чем я не согласен с автором — концепция написана на Python ;)
Личное предпочтение — поэтому этот репозиторий полностью на Rust.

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
| E4 — AuxModel и триггеры | ✅ готово (2026-12-17): E2E 10/10 (живой токенизатор → loop-ход → apply → reload → canary без дрейфа → revert побайтово) + A/B: 0/20 диалогов возмущены адресным nudge |
| E5 — интеграция, UX, полировка | ✅ готово (2026-12-17): 400-минутный soak **PASS, 0 ошибок** (27 FWSP-ходов, 14 чатов, RSS плато ~20.1 GB); серверные флаги + control plane `/fwsp/*`, тест-харнессы; DIAG-маяки убраны → **v1.0** |

Детали и критерии приёмки — [PLAN.ru.md](PLAN.ru.md).

**Свежие результаты (2026-12-16/17):**

- 🎉 Первый живой инференс LFO-58B на RX 7900 XTX: связный вывод,
  ~145–164 tok/s, TTFT ~60 мс; MAD_VERIFY 911/911 тензоров на GPU, 0 расхождений
- Fused AQ4/AQ8 кернелы hyper-connection миксера: вывод побайтово идентичен
  unfused-пути, на ~8 % быстрее (152.5 vs 141.4 tok/s)
- Тест-сьют FWSP 18/18: цикл plan → dry-run → apply → revert побайтово
  идентичен (sha256), журнал чист на no-op ходах, kill-switch и живой
  control plane проверены
- OpenAI-совместимый API работает с Goose — чат и tool calling проверены
  вживую ([настройка](#использование-с-goose-openai-совместимый-api))
- 🛁 Релизный soak 400 минут: **PASS, 0 ошибок** — 27 FWSP dry-run ходов,
  14 chat-генераций, health не падал, RSS плато ~20.1 GB (утечки нет); все
  чекпоинты приёмки зелёные → **v1.0**
- 🎯 **FWSP сломал луп вживую** (2026-12-17): engine-accurate PLE-hash
  адресация строк + live reload на свежем состоянии движка — rep_rate
  loop-кейса упал 0.133 → 0.078, модель вышла из паттерна буквального
  повтора; все 6 контрольных промптов и canary не изменились, revert
  побайтово точен ([харнесс](docs/FWSP.ru.md))
- 📊 **Вердикт слепого парного A/B** (2026-12-17, батарея из 14 промптов на
  интенсивности демо): nudge изменяет 11/14 выводов — механизм действует на
  живую модель — но повторы не падают систематически (4 win / 4 loss,
  средний Δrep +0.024). FWSP доказан как живой рычаг; таргетный лом лупов
  требует доводки батареи/метрики (подробности в PLAN)

## Крейты

| Крейт | Что делает |
|---|---|
| `oqe-conv` | Конвертер oQe/MLX → GGUF MAD-Engine: квант-спеки, affine decode/encode с контрактом `Encode(Decode(W))=W`, ридеры safetensors/GGUF, план конверсии (fusion'ы, V-head перестановка, norm γ+1), `--patch` in-place ремонт |
| `fwsp-core` | Ядро FWSP: requantize с round-ties-to-even/clamp/отрицательными scale, blend/repel, `Run_Turn_Fit`, journal-first JSONL-журнал (pending→applied→reverted), CLI dry-run/apply/revert/audit, plegg-адаптер, canary-снимки |
| `plegg` | Sidecar `*.plegg`: 4K-заголовок-манифест + плотные строки 80 B, CLI extract/verify/row, mmap-загрузчик + LRU-кэш строк |
| `lfo-tools` | Хелперы инспекции чекпоинта |

## Vendored MAD-Engine

MAD-Engine лежит в [`vendor/MAD-Engine`](vendor/MAD-Engine) как вложенный
git-репозиторий (движок 0.3.1 + FWSP-патчи в `master` форка
`sxiii/MAD-Engine`; апстрим не тронут), чтобы движковые патчи жили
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
## Тестирование движка и FWSP

Предусловия: свободная видеокарта (≥15 GiB VRAM — сначала останови прод на
:18090) и журнал FWSP вне `/tmp` (tmpfs — летучий).

**Ручной запуск сервера** (ленивая загрузка на первом запросе, ~5 с):

```bash
./vendor/MAD-Engine/target/release/amd-engine-server \
  --model ~/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf \
  --ngram ~/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg \
  --fwsp dry-run --fwsp-journal logs/manual.fwsp.jsonl \
  --port 18093 --ctx 65536
```

**Эндпоинты для проверки:**

```bash
curl -s localhost:18093/health                      # {"status":"ok","loaded":true,...}
curl -s localhost:18093/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Скажи одно слово: привет"}],"max_tokens":64}'
curl -s localhost:18093/fwsp/status                 # счётчики applied/pending/reverted
curl -s 'localhost:18093/fwsp/journal/tail?n=10'    # последние записи журнала
curl -s -X POST localhost:18093/fwsp/revert -d '{}'          # откатить всё применённое
curl -s -X POST localhost:18093/fwsp/revert -d '{"turn_id":"<id>"}'
```

**Проверки безопасности FWSP** (~2 мин): `--fwsp apply` + `FWSP_AUTO_APPLY=0`
должны давать `kill_switch:true` / `effective_mode:"dry-run"` в `/fwsp/status`;
`--fwsp` без `--ngram` выходит с кодом 2; `/fwsp/*` отвечает 404 без `--fwsp`;
журнал переживает `kill -9` и рестарт.

**Автоматические харнессы:**

```bash
~/ai-models/MAD-FWSP/debug-lfo-chat.sh       # быстрый 2-прогонный зонд (normal + --spec 0, MAD_VERIFY)
DURATION_MIN=360 ~/ai-models/MAD-FWSP/run-soak-24h.sh   # 6-часовой релизный гейт (v1.0)
# ночной прогон на медленные утечки: DURATION_MIN=1440
```

**Офлайн CLI FWSP** (GPU не нужен):

```bash
./target/release/fwsp ple-turn ~/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg --tokens "10,255,30"
./target/release/fwsp list <журнал>          # ходы журнала
./target/release/fwsp audit <журнал>         # целостность журнала
./target/release/fwsp revert <файл> --turn <id>
```

## Использование с Goose (OpenAI-совместимый API)

Vendored-сервер отдаёт `POST /v1/chat/completions` (со стримом и без, `tools`
принимаются, без авторизации по API-ключу). Живой инференс проверен
2026-12-16: HTTP 200, ~145–164 tok/s и ~60 мс TTFT на RX 7900 XTX.

**Можно ли юзать с Goose уже сейчас?** Технически да — но это pre-release,
учти:

- 6-часовой soak (гейт v1.0) ещё не пройден — жди шероховатостей.
- Tool calling эндпоинтом принимается, но **для LFO-58B не проверен**; Goose
  активно использует tool calling, поэтому при странном поведении отключи
  расширения или ограничь Goose чат-режимом.

Направь встроенный OpenAI-провайдер Goose на сервер (сверено с
[goose-docs.ai](https://goose-docs.ai/docs/getting-started/providers)):

1. Запусти сервер как выше (порт 18093).
2. Экспортируй переменные окружения и запусти Goose:

   ```sh
   export OPENAI_HOST=http://127.0.0.1:18093
   export OPENAI_API_KEY=dummy        # поле обязательно для Goose; сервер его игнорирует
   export GOOSE_PROVIDER=openai
   export GOOSE_MODEL=LittleFluffyOwl-58B   # любое имя; сервер эхо-возвращает его
   goose
   ```

   `OPENAI_BASE_PATH` по умолчанию `v1/chat/completions` — совпадает с этим
   сервером, не задавай. Те же значения можно сохранить через `goose configure`
   → OpenAI (Host URL) или в goose Desktop: Settings → Models → Configure
   providers. Важно: API-ключи, положенные прямо в `config.yaml`, Goose
   игнорирует — используй env-переменные или `goose configure`.
