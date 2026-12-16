# MAD-FWSP

Портирование [LittleFluffyOwl-58B](https://huggingface.co/albertstarfield/LittleFluffyOwl-58B)
на [MAD-Engine](../MAD-Engine) (Rust + Vulkan) для Radeon RX 7900 XTX,
с сохранением FWSP (bounded packed-weight nudging / atomic tuning).

Подробный план — [PLAN.md](PLAN.md).

## Кратко

- Трансформер (~35B, qwen4_moe) — конвертация oQe/MLX-quant → формат MAD-Engine.
- PLE/n-gram таблицы (~21B) — sidecar-формат с mmap-стримингом с SSD.
- FWSP — дисково-байтовые nudge-записи строк эмбеддингов (512 B/строка),
  journal-first, dry-run/apply, rollback, kill-switch. Без GPU-кернелов.
- MTP speculative decoding через бандленный 0.8B draft.

## Статус

Этап 0 — разведка снапшота. См. PLAN.md.