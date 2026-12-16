# MAD-FWSP — Architecture

| 🌐 | 🇬🇧 English | 🇷🇺 Русский |
|---|---|---|
| **README** | [README.md](../README.md) | [README.ru.md](../README.ru.md) |
| **Plan** | [PLAN.md](../PLAN.md) | [PLAN.ru.md](../PLAN.ru.md) |
| **Docs** | [FWSP spec](FWSP.md) · [Architecture](ARCHITECTURE.md) 📍 · [NOTICE](../NOTICE) | [FWSP](FWSP.ru.md) · [Architecture](ARCHITECTURE.ru.md) |

Detailed plan and status — the «Plan» row of the banner above;
the FWSP user spec — [docs/FWSP.md](FWSP.md).

## System layers

```
HF checkpoint (MLX oQe, Apache-2.0)
   │  oqe-conv / mlx2gguf  (Rust, deterministic)
   ▼
LFO-58B-MAD.gguf (pristine, 26.4 GB, MAD-LFO layout, AQ2/AQ4/AQ8)
LFO-58B-MAD.plegg (sidecar, 12.8 GB, 160 003 584 × 80 B, byte-verified)
AuxModel: Qwen3-Embedding-0.6B-BF16.gguf (donor latents)
          Qwen3.5-0.8B-BF16.gguf (nudge positions/draft)
   │
   ▼  MAD-Engine (vendored, MIT): mmap GGUF + plegg mirror,
      per_layer_token_embd by token id, POST /admin/ple-reload
   │
   ▼  FWSP layer: fwsp-core + loopguard + semgate + guard
```

## Workspace crates

| Crate | Purpose |
|---|---|
| `oqe-conv` | oQe→GGUF inspection/conversion (AQ2/AQ4/AQ8, composite MFAQ) |
| `mlx2gguf` | checkpoint converters (Qwen3.5-0.8B etc.) to GGUF for llama.cpp |
| `plegg` | PLE sidecar: 4K header + dense 80 B rows; extract/verify/row |
| `fwsp-core` | FWSP core: apply/revert/journal/canary/nudge/aux/auxturn/inter |
| `loopguard` | loop detector: shingle-Jaccard 0.78 + cosine 0.92 |
| `semgate` | semantic gate: raw-TCP embedder client, JSON FIFO 8 |
| `guard` | 1:1 ports of the Ada/SPARK layers (embed_memo, context_memory) |
| `lfo-tools` | utilities: `lfo-inspect`, `lfo-manifest` (SHA-256) |

The vendored `vendor/MAD-Engine` is a separate git repository (branch
`mad-fwsp-aq`, local only): gguf/quant/api patches, `--ngram *.plegg`,
hot-reload. Never pushed; the original engine is not modified.

## Key formats

- **GGUF oQe**: U32 packed codes (low nibble first, 8/u32), BF16
  scales/biases, gs=64; custom types AQ2=100/AQ4=101/AQ8=102;
  32 B MFAQ tensor header. Tensor offsets are section-relative
  (the installed llama.cpp reader contract).
- **plegg**: 4K header (magic/rows/source-manifest) + dense rows
  80 B `[codes 64][scales 8][biases 8]`, byte-slices of the GGUF →
  pwrite-compatible; the engine patches owned rows by token id.
- **Journal**: JSONL, `begin → … → finish`, revert by id, malformed
  quarantine.

## FWSP layer (runtime)

1. Turn tokens → `aux_nudge_turn` (positions/dedup/donor/blend|repel).
2. Loopguard: syntactic (Jaccard) + semantic (cosine gate).
3. semgate (optional): embed the reply through the living embedder,
   exit 2 → force-repel.
4. `fwsp ple-apply` (dry-run by default): round-trip pre-check,
   weight-block writes, journal-first.
5. `POST /admin/ple-reload` — hot-reload without a restart.
6. Canary + revert — drift and rollback.

GPU/system safety policy: errors instead of panics (no desktop kill),
the production port is never touched, `/tmp` is tmpfs (ephemeral).

## Testing strategy

- Byte-exact round-trip (`--verify` 911/911 composite blocks).
- Unit tests in every crate (34 fwsp-core + 10 guard + …), `cargo test
  --workspace`.
- Live smoke `run-lfo-test.sh` (port 18091, production 18090 untouched).
- Loopguard A/B, canary comparison, soak (E5 finale).