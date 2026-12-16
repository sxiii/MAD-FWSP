# MAD-FWSP

Porting [LittleFluffyOwl-58B](https://huggingface.co/albertstarfield/LittleFluffyOwl-58B)
to [MAD-Engine](../MAD-Engine) (Rust + Vulkan) for the Radeon RX 7900 XTX,
preserving the model's signature feature — **FWSP** (Forward Weight-Space
Programming, aka *bounded packed-weight nudging / atomic tuning*).

🇷🇺 Read this in Russian: [README.ru.md](README.ru.md) ·
Full project plan: [PLAN.md](PLAN.md) ([рус](PLAN.ru.md))

## In a nutshell

- Transformer (~35B, `qwen4_moe`) — oQe/MLX-quant → MAD-Engine GGUF format
  (custom bit-exact affine types AQ2/AQ4/AQ8, composite MFAQ blocks).
- PLE/n-gram tables (~21B) — sidecar format with mmap streaming from SSD.
- FWSP — disk-byte-level nudge records for embedding rows (fixed-size rows),
  journal-first, dry-run/apply, rollback, kill-switch. No GPU kernels.
- MTP speculative decoding via the bundled 0.8B draft model.

## Policy: Rust-only ★

All project code is Rust — parsers, converters, the FWSP core, and the test
harness (a candle-based oracle replaces any Python reference). See
[PLAN.md § 0.5](PLAN.md).

## Vendored MAD-Engine

MAD-Engine is vendored into [`vendor/MAD-Engine`](vendor/MAD-Engine) (source
only; `target/`, `refs/` excluded) so that engine-side patches (E2: AQ type
support in the GGUF/quant crates) are developed here without touching the
original repository. `vendor/` is git-ignored; the path dependency in
`crates/oqe-conv` points at the vendored copy.

## Status

| Stage | Status |
|---|---|
| E0 — snapshot recon & verification | ✅ done (2026-12-16) |
| E1 — weight converter | ✅ done: 911/911 tensors, 13.6 GB, byte-exact verify 0 FAIL |
| E2 — MAD-Engine load & inference | 🔄 next (AQ types, sidecar, smoke vs oracle) |
| E3 — FWSP core ★ | ⏳ |
| E4 — AuxModel & triggers | ⏳ |
| E5 — integration, UX, polish | ⏳ |

Details and acceptance criteria — [PLAN.md](PLAN.md).