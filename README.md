# MAD-FWSP

Porting [LittleFluffyOwl-58B](https://huggingface.co/albertstarfield/LittleFluffyOwl-58B)
to [MAD-Engine](../MAD-Engine) (Rust + Vulkan) for the Radeon RX 7900 XTX,
preserving the model's signature feature — **FWSP** (Forward Weight-Space
Programming, aka *bounded packed-weight nudging / atomic tuning*).

🇷🇺 Read this in Russian: [README.ru.md](README.ru.md) ·
Full project plan: [PLAN.md](PLAN.md) ([рус](PLAN.ru.md)) ·
FWSP spec: [docs/FWSP.md](docs/FWSP.md) ·
Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ·
Licensing: [NOTICE](NOTICE)

## In a nutshell

- Transformer (~35B, `qwen4_moe`) — oQe/MLX-quant → MAD-Engine GGUF format
  (custom bit-exact affine types AQ2/AQ4/AQ8, composite MFAQ blocks).
- PLE/n-gram table (160M rows × 80 B, ~12 GB) — `*.plegg` sidecar mirror:
  mmap, pwrite-compatible rows, hot-reload without a server restart.
- FWSP — disk-byte-level nudge records for embedding rows (fixed-size rows),
  journal-first, dry-run/apply, rollback, kill-switch. No GPU kernels.
- MTP speculative decoding via the bundled draft block (perf follow-up:
  the GGUF carries the 2026-12-04 original, the 2026-12-07 update lifts
  draft acceptance).

## Policy: Rust-only ★

All project code is Rust — parsers, converters, the FWSP core, the test
harness. The planned candle oracle was superseded: parity is checked against
MAD-Engine's own CPU reference crate (battle-tested on the production
Qwen4). See [PLAN.md § 0.5](PLAN.md).

## Status

| Stage | Status |
|---|---|
| E0 — snapshot recon & verification | ✅ done (2026-12-16) |
| E1 — weight converter | ✅ done: 911/911 tensors, 13.6 GB, byte-exact verify 0 FAIL |
| E2 — MAD-Engine load & inference | ✅ done (2026-12-16): coherent serve, 5-prompt battery, oracle parity 192/192 argmax, worst KL 6e-5 |
| E3 — FWSP core ★ | ✅ done (2026-12-16): fwsp-core (nudge/journal/apply/revert/fit), plegg sidecar + engine mirror + hot-reload, canary, crash-fuzz 1000 kill points |
| E4 — AuxModel & triggers | 🔄 next |
| E5 — integration, UX, polish | ⏳ |

Details and acceptance criteria — [PLAN.md](PLAN.md).

## Crates

| Crate | What it does |
|---|---|
| `oqe-conv` | oQe/MLX → MAD-Engine GGUF converter: quant specs, affine decode/encode with the `Encode(Decode(W))=W` contract, safetensors/GGUF readers, the conversion plan (fusions, V-head permutation, norm γ+1), `--patch` in-place repair |
| `fwsp-core` | FWSP core: requantize with round-ties-to-even/clamp/negative scales, blend/repel, `Run_Turn_Fit`, journal-first JSONL journal (pending→applied→reverted), dry-run/apply/revert/audit CLI, plegg adapter, canary snapshots |
| `plegg` | `*.plegg` sidecar: 4K manifest header + dense 80 B rows, extract/verify/row CLI, mmap loader + LRU row cache |
| `lfo-tools` | checkpoint inspection helpers |

## Vendored MAD-Engine

MAD-Engine lives at [`vendor/MAD-Engine`](vendor/MAD-Engine) as a nested git
repo (branch `mad-fwsp-aq`, never pushed) so engine-side patches are kept
separate from the original: AQ2/AQ4/AQ8 types in the gguf/quant crates, the
MAD-LFO layout, `*.plegg` n-gram replacement (`--ngram *.plegg`), hot-reload
endpoint `POST /admin/ple-reload`, and the E2 diagnostic history. The GGUF
itself stays pristine — FWSP writes only to the sidecar mirror.

## Quick start

```bash
cargo build --release                       # fwsp, plegg, oqe-* CLIs
PLEGG=1 ~/ai-models/MAD-FWSP/run-lfo-test.sh   # quiet 5-prompt smoke on :18091
# (frees ~13.5 GB VRAM first; the script never touches production :18090)
```

FWSP cycle on the live sidecar (`~/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg`):

```bash
fwsp ple plan.json                                  # dry-run (default)
fwsp ple-apply plan.json --journal fwsp.jsonl      # journal-first write
curl -X POST http://127.0.0.1:18091/admin/ple-reload -d '{"rows":[123]}'  # no restart
fwsp revert fwsp.jsonl --journal fwsp.jsonl        # rollback by turn
fwsp canary snapshot --prompts p.txt --out base.json   # control prompts
fwsp canary compare --prompts p.txt --base base.json   # drift check
```

Model artifacts: `~/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf` (26.4 GB,
pristine) + `LFO-58B-MAD.plegg` (12.8 GB mirror, byte-verified against the
GGUF: 160 003 584/160 003 584 rows).