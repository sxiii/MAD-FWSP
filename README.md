# MAD-FWSP

Porting [LittleFluffyOwl-58B](https://huggingface.co/albertstarfield/LittleFluffyOwl-58B)
to [MAD-Engine](../MAD-Engine) (Rust + Vulkan) for the Radeon RX 7900 XTX,
preserving the model's signature feature — **FWSP** (Forward Weight-Space
Programming, aka *bounded packed-weight nudging / atomic tuning*).

| 🌐 | 🇬🇧 English | 🇷🇺 Русский |
|---|---|---|
| **README** | 📍 you are here | [читать по-русски](README.ru.md) |
| **Plan** | [PLAN.md](PLAN.md) | [PLAN.ru.md](PLAN.ru.md) |
| **Docs** | [FWSP spec](docs/FWSP.md) · [Architecture](docs/ARCHITECTURE.md) · [NOTICE](NOTICE) | [FWSP](docs/FWSP.ru.md) · [Architecture](docs/ARCHITECTURE.ru.md) |

## How this project came to life

Whenever I see a smart and interesting idea I immediately want to follow it,
and I found this concept of FWSP and immediately realized its potential. 
Surfing the web I also found the LittleFluffyOwl HF repo, where the author 
explained not only why FWSP is a good idea but also his motivation for developing 
this project. I'll quote his motivation text a little, as it's important — you can 
read the original and the rest [here](https://huggingface.co/albertstarfield/LittleFluffyOwl-58B/blob/main/Motivation.md):

>> **Why this project exists**
>>
>> I am frustrated with centrally hosted commercial models that can fail a task without saying what happened. I want local, inspectable, reversible tools that do not quietly betray or backstab the operator, hide earlier failure, assert overconfidently that nothing was wrong, discard relevant context, reject a considered position merely because it is not status quo, or make status quo itself the standard of validity.
>>
>> I want a system that says what it attempted, what it checked, what it could not check, what failed, what changed, what was reverted, what remains unknown, and what evidence would be needed. A first mistake or disagreement can be corrected; later claims that no mistake occurred must not rest on confidence, repetition, authority, emotion, popularity, incumbency, or silence.
>>
>> This is a statement of personal motivation, not proof about every provider or a claim that any named institution, demographic group, source, model, or person is purely right, purely wrong, or purely pure.

The only place where I disagree with the author is writing the concept using
Python ;) Just a personal preference — so this repo is all-Rust.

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
| E4 — AuxModel & triggers | ✅ done (2026-12-17): E2E 10/10 (live tokenizer → loop turn → apply → reload → canary no-drift → revert byte-identical) + A/B: 0/20 dialogues perturbed by a targeted nudge |
| E5 — integration, UX, polish | ✅ done (2026-12-17): 400-min soak **PASS, 0 errors** (27 FWSP turns, 14 chats, RSS flat ~20.1 GB); server flags + `/fwsp/*` control plane, test harnesses; debug beacons removed → **v1.0** |

Details and acceptance criteria — [PLAN.md](PLAN.md).

**Latest results (2026-12-16/17):**

- 🎉 First live LFO-58B inference on the RX 7900 XTX: coherent output,
  ~145–164 tok/s, TTFT ~60 ms; MAD_VERIFY 911/911 tensors on GPU, 0 mismatches
- Fused AQ4/AQ8 hyper-connection mixer kernels: output byte-identical to the
  unfused path, ~8 % faster (152.5 vs 141.4 tok/s)
- FWSP test suite 18/18: plan → dry-run → apply → revert round-trip is
  byte-identical (sha256), journal stays clean on no-op turns, kill-switch
  and live control plane verified
- OpenAI-compatible API works with Goose — chat and tool calling verified
  live ([setup](#use-with-goose-openai-compatible-api))
- 🛁 Release soak 400 min: **PASS, 0 errors** — 27 FWSP dry-run turns, 14 chat
  generations, health never failed, RSS flat at ~20.1 GB (no leak); all
  acceptance checkpoints green → **v1.0**
- 🎯 **FWSP loop-break demonstrated live** (2026-12-17): engine-accurate
  PLE-hash row targeting + live reload on a fresh engine state — the loop
  case's repetition rate dropped 0.133 → 0.078, the model broke out of the
  verbatim-repeat pattern, all 6 control prompts and the canary unchanged,
  revert byte-exact ([harness](docs/FWSP.md))
- 📊 **Blind paired A/B verdict** (2026-12-17, 14-prompt battery at the
  demo's intensity): the nudge changes 11/14 outputs — the mechanism acts
  on the live model — but repetition does not drop systematically (4 wins /
  4 losses, mean Δrep +0.024). FWSP is proven as a live lever; targeted
  loop-breaking needs battery/metric refinement (details in PLAN)

## Crates

| Crate | What it does |
|---|---|
| `oqe-conv` | oQe/MLX → MAD-Engine GGUF converter: quant specs, affine decode/encode with the `Encode(Decode(W))=W` contract, safetensors/GGUF readers, the conversion plan (fusions, V-head permutation, norm γ+1), `--patch` in-place repair |
| `fwsp-core` | FWSP core: requantize with round-ties-to-even/clamp/negative scales, blend/repel, `Run_Turn_Fit`, journal-first JSONL journal (pending→applied→reverted), dry-run/apply/revert/audit CLI, plegg adapter, canary snapshots |
| `plegg` | `*.plegg` sidecar: 4K manifest header + dense 80 B rows, extract/verify/row CLI, mmap loader + LRU row cache |
| `lfo-tools` | checkpoint inspection helpers |

## Vendored MAD-Engine

MAD-Engine lives at [`vendor/MAD-Engine`](vendor/MAD-Engine) as a nested git
repo (engine 0.3.1 + FWSP patches on `master` of the `sxiii/MAD-Engine`
fork; upstream untouched) so engine-side patches are kept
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
## Testing the engine and FWSP

Prereqs: a free GPU (≥15 GiB VRAM — stop production on :18090 first) and the
FWSP journal outside `/tmp` (tmpfs is volatile).

**Manual server run** (lazy load on the first request, ~5 s):

```bash
./vendor/MAD-Engine/target/release/amd-engine-server \
  --model ~/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf \
  --ngram ~/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg \
  --fwsp dry-run --fwsp-journal logs/manual.fwsp.jsonl \
  --port 18093 --ctx 65536
```

**Endpoints to poke:**

```bash
curl -s localhost:18093/health                      # {"status":"ok","loaded":true,...}
curl -s localhost:18093/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say one word: hi"}],"max_tokens":64}'
curl -s localhost:18093/fwsp/status                 # applied/pending/reverted counts
curl -s 'localhost:18093/fwsp/journal/tail?n=10'    # last journal records
curl -s -X POST localhost:18093/fwsp/revert -d '{}'          # revert everything applied
curl -s -X POST localhost:18093/fwsp/revert -d '{"turn_id":"<id>"}'
```

**FWSP safety checks** (~2 min): `--fwsp apply` + `FWSP_AUTO_APPLY=0` must
show `kill_switch:true` / `effective_mode:"dry-run"` in `/fwsp/status`;
`--fwsp` without `--ngram` exits 2; `/fwsp/*` answers 404 without `--fwsp`;
the journal survives `kill -9` and restart.

**Automated harnesses:**

```bash
~/ai-models/MAD-FWSP/debug-lfo-chat.sh       # quick 2-pass probe (normal + --spec 0, MAD_VERIFY)
DURATION_MIN=360 ~/ai-models/MAD-FWSP/run-soak-24h.sh   # 6 h release gate (v1.0)
# overnight slow-leak run: DURATION_MIN=1440
```

**Offline FWSP CLI** (no GPU needed):

```bash
./target/release/fwsp ple-turn ~/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg --tokens "10,255,30"
./target/release/fwsp list <journal>         # turns in a journal
./target/release/fwsp audit <journal>        # journal integrity
./target/release/fwsp revert <file> --turn <id>
```

## Use with Goose (OpenAI-compatible API)

The vendored server exposes `POST /v1/chat/completions` (streaming and
non-streaming, `tools` accepted, no API-key auth). Live inference verified
2026-12-16: HTTP 200, ~145–164 tok/s and ~60 ms TTFT on the RX 7900 XTX.

**Can you use it with Goose right now?** Technically yes — but it is
pre-release, so keep these in mind:

- The 6 h soak (the v1.0 gate) has not passed yet — expect rough edges.
- Tool calling is accepted by the endpoint but **unverified for LFO-58B**;
  Goose leans heavily on tool calling, so if behaviour is off, disable
  extensions or restrict Goose to chat-only use.

Point Goose's built-in OpenAI provider at the server (verified against
[goose-docs.ai](https://goose-docs.ai/docs/getting-started/providers)):

1. Start the server as above (port 18093).
2. Export the environment variables and start Goose:

   ```sh
   export OPENAI_HOST=http://127.0.0.1:18093
   export OPENAI_API_KEY=dummy        # Goose requires the field; the server ignores it
   export GOOSE_PROVIDER=openai
   export GOOSE_MODEL=LittleFluffyOwl-58B   # any name; the server echoes it back
   goose
   ```

   `OPENAI_BASE_PATH` defaults to `v1/chat/completions`, which matches this
   server — leave it unset. The same values can be entered persistently via
   `goose configure` → OpenAI (Host URL), or in goose Desktop under
   Settings → Models → Configure providers. Note: API keys placed directly
   in `config.yaml` are ignored by Goose — use env vars or `goose configure`.
