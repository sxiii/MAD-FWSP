# FWSP — Forward Weight-Space Programming (user spec)

| 🌐 | 🇬🇧 English | 🇷🇺 Русский |
|---|---|---|
| **README** | [README.md](../README.md) | [README.ru.md](../README.ru.md) |
| **Plan** | [PLAN.md](../PLAN.md) | [PLAN.ru.md](../PLAN.ru.md) |
| **Docs** | [FWSP spec](FWSP.md) 📍 · [Architecture](ARCHITECTURE.md) · [NOTICE](../NOTICE) | [FWSP](FWSP.ru.md) · [Architecture](ARCHITECTURE.ru.md) |

FWSP is the user spec of the **bounded packed-weight nudging** mechanism
from [LittleFluffyOwl-58B](https://huggingface.co/albertstarfield/LittleFluffyOwl-58B)
(«atomic tuning»), ported 1:1 to Rust in this project
(crate [`fwsp-core`](../crates/fwsp-core)).

## What it is — and what it is NOT

- **It is:** a bounded, reversible nudge of selected rows of the packed
  table (PLE/n-gram) at the disk-byte level. Only repeat-linked bounded
  n-gram bias.
- **It is not:** fine-tuning, loss, gradients, backprop, optimizer,
  retraining. There is no guarantee that `blend` always overcomes the
  quantization («no-change» / saturation are normal). There is no
  semantic truth verifier. Full cluster/expert learning is deliberately
  not implemented.

## Row mathematics (oQe / MLX affine-quant, gs=64)

A row is 80 B: `[codes 64 B][scales 8×BF16][biases 8×BF16]`; 4-bit codes,
8 codes per U32 (low nibble first).

```
value = scale * q + bias          (per group of 64 values)
q'    = clamp(round_even((v − bias) / scale), 0, 15)
```

Invariants carried over verbatim from the spec:

- `scale == 0` → the row is rejected (round-trip impossible);
- mandatory pre-check `Encode(Decode(W)) == W` (round-even,
  `roundTiesToEven`); round-trip failure → the row is skipped;
- non-finite scales/biases → rejection;
- negative scales are legal; overflow → clamp;
- **only** the weight block (512 B) is rewritten; the original
  scales/biases are preserved byte-for-byte.

Operations (crate `fwsp-core`, module `nudge`):

| Operation | Formula | When |
|---|---|---|
| `blend` | `v' = (1−β)·target + β·donor` | regular nudge |
| `repel` | `v' = target + β·(target − donor)` | `loop_detected` (syntactic) |
| `values` | absolute v' from the plan | result of `aux_nudge_turn` |
| `fit` | per-group re-fit (separate, NOT in auto-turn) | `Run_Turn_Fit` |

## `aux_nudge_turn` (autonomous turn)

Contract from `littlefluffyowl_aux_nudge.ads`, port —
`crates/fwsp-core/src/auxturn.rs`:

- `Max_Selected = 16` rows per turn; `Max_Sequence = 65536` tokens
  (the tail is trimmed);
- positions — evenly spread `min(count, 16)`, the first = 1;
- dedup first-wins; donor = mean of the latents of the **remaining**
  valid rows (≥2 valid required);
- `blend = 0.02` by default; on `loop_detected` — `repel`;
- latent is 1024 floats per row (aux embedder `Qwen3-Embedding-0.6B`).

## Server side (vendored MAD-Engine)

A server started with `--fwsp off|dry-run|apply --ngram <sidecar.plegg>`
brings up the FWSP control plane (branch `mad-fwsp-aq`, local):

```
GET  /fwsp/status          # mode, kill-switch, journal summary
GET  /fwsp/journal/tail?n  # last n journal lines
POST /fwsp/revert          # {"turn_id": "..."} or {} — rollback
```

`FWSP_AUTO_APPLY=0` lowers apply to dry-run. Revert uses the same
fwsp-core (CORRUPT-refusal). After a revert — `POST /admin/ple-reload`
with the returned `rows` (response body) so the live table matches disk.

## Write safety

1. **Journal-first**: the journal (JSONL, `begin → write → finish`) is
   written before the disk changes; a crash mid-turn → the journal says
   it was not finished; malformed lines are quarantined.
2. **Dry-run by default**: `fwsp ple plan.json` writes nothing.
3. **Kill-switch**: `FWSP_AUTO_APPLY=0` (fwsp level) and
   `FWSP_NUDGE_APPLY=0` (`run-aux-nudge.sh` level) — apply is cancelled,
   the process exits cleanly.
4. **Revert**: `fwsp revert journal.jsonl` rolls turns back from the
   journal.
5. **Canary**: `fwsp canary snapshot|compare` — control prompts against
   the living server; drift is visible before and after.
6. **Hot-reload**: `POST /admin/ple-reload` on the engine — rows are
   picked up without a server restart. The GGUF stays pristine; FWSP
   writes only to the `*.plegg` sidecar.

## CLI (the `fwsp` binary)

```bash
fwsp ple plan.json                     # dry-run nudge (blend|repel|values)
fwsp ple-apply plan.json --journal j.jsonl
fwsp ple-turn --tokens 1,2,3 --plegg p.plegg   # plan from tokens + loopguard
fwsp ple-turn ... --model m.gguf       # engine-accurate row targeting
fwsp aux ...                           # aux path (+ fit)
fwsp aux-turn ckpt --tokens ... --loop # manual nudge turn
fwsp revert j.jsonl                    # rollback
fwsp list / audit                      # journal
fwsp canary snapshot|compare           # drift
```

`ple-turn --model <gguf>` addresses PLE rows the same way the engine
does: the plegg table is a hash table of n-gram contexts (bigram/trigram
of the token and its two predecessors), not a table indexed by token id.
With `--model`, `ple-turn` reads the PLE config from the GGUF and targets
the rows the decoder actually gathers for the given token sequence (up to
16 rows). Row placement depends on the mode: with `--loop` it targets the
repeated n-gram region — positions of 2nd+ occurrences of repeated
token windows, round-robin across heads (the loop lives mid-text; the
tail is just where the text ended); without `--loop`, tail-first along
the context. Without the flag it falls back to the legacy token-id-as-row
mode, which nudges rows unrelated to the context — kept only for backward
compatibility with old harnesses.

The `run-aux-nudge.sh` orchestrator: `ple-turn` → plan → loopguard mark →
optional semgate (`GET` gate 0.92 on embedding cosine; exit 2 → plan
regeneration with forced `--loop`) → dry-run always → apply only with
`--apply` and both kill-switches. «Turn is clean» → exit 0 without a
write.

## Observations from live runs (spec, not bugs)

- blend 0.02 on real data often yields «unchanged» — the quantization
  swallows a small shift; this is the spec's expected behaviour.
- semgate 0.92 catches near-verbatim repeats (identical → 0.99998);
  «same text + 2-character tail» → ~0.89, below the gate.