# MAD-FWSP

Портирование [LittleFluffyOwl-58B](https://huggingface.co/albertstarfield/LittleFluffyOwl-58B)
на [MAD-Engine](../MAD-Engine) (Rust + Vulkan) для Radeon RX 7900 XTX,
с сохранением ключевой фичи модели — **FWSP** (Forward Weight-Space
Programming, в репо называется *bounded packed-weight nudging / atomic
tuning*).

🇬🇧 English version: [README.md](README.md) · Подробный план:
[PLAN.ru.md](PLAN.ru.md) ([англ](PLAN.md))

## Кратко

- Трансформер (~35B, `qwen4_moe`) — oQe/MLX-quant → формат GGUF MAD-Engine
  (кастомные bit-exact affine-типы AQ2/AQ4/AQ8, composite-блоки MFAQ).
- PLE/n-gram таблицы (~21B) — sidecar-формат с mmap-стримингом с SSD.
- FWSP — дисково-байтовые nudge-записи строк эмбеддингов (фиксированный
  размер строки), journal-first, dry-run/apply, rollback, kill-switch.
  Без GPU-кернелов.
- MTP speculative decoding через бандленный 0.8B draft.

## Политика: Rust-only ★

Весь код проекта — Rust: парсеры, конвертеры, ядро FWSP и тестовый контур
(оракул на candle вместо любого Python-референса). См.
[PLAN.ru.md § 0.5](PLAN.ru.md).

## Vendored MAD-Engine

MAD-Engine скопирован (vendor) в [`vendor/MAD-Engine`](vendor/MAD-Engine) (только
исходники; `target/`, `refs/` исключены), чтобы engine-патчи (E2: поддержка
AQ-типов в крейтах gguf/quant) разрабатывались здесь, не трогая исходную
репу. `vendor/` в git-ignore; path-зависимость в `crates/oqe-conv` указана
на vendored-копию.

## Статус

| Этап | Статус |
|---|---|
| E0 — разведка и верификация снапшота | ✅ выполнено (2026-12-16) |
| E1 — конвертер весов | ✅ закрыт: 911/911 тензоров, 13.6 GB, verify 0 FAIL |
| E2 — загрузка и инференс в MAD-Engine | 🔄 следующий (AQ-типы, sidecar, смоук против оракула) |
| E3 — ядро FWSP ★ | ⏳ |
| E4 — AuxModel и триггеры | ⏳ |
| E5 — интеграция, UX, полировка | ⏳ |

Подробности и критерии приёмки — [PLAN.ru.md](PLAN.ru.md).