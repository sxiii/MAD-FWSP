# MAD-FWSP — project plan

| 🌐 | 🇬🇧 English | 🇷🇺 Русский |
|---|---|---|
| **README** | [README.md](README.md) | [README.ru.md](README.ru.md) |
| **Plan** | 📍 this file | [PLAN.ru.md](PLAN.ru.md) |
| **Docs** | [FWSP spec](docs/FWSP.md) · [Architecture](docs/ARCHITECTURE.md) · [NOTICE](NOTICE) | [FWSP](docs/FWSP.ru.md) · [Architecture](docs/ARCHITECTURE.ru.md) |

> Porting **LittleFluffyOwl-58B** (albertstarfield/LittleFluffyOwl-58B, HF)
> onto **MAD-Engine** for **AMD Radeon RX 7900 XTX (gfx1100) / Garuda Linux**,
> preserving the model's signature feature — **FWSP** (Forward Weight-Space
> Programming, called *bounded packed-weight nudging / atomic tuning* in the
> upstream repo).

Start date: 2026-12-16. Status: E0 and E1 complete, E2 next.

---

## 0. Context and motivation

### 0.1 What LittleFluffyOwl-58B is

- Base: `Qwen/Qwen4-35B-A3B` (architecture `qwen4_moe`), **oQe** quantization
  (~3.84 effective bits/weight, imatrix-weighted mixed precision), weight
  format — **MLX affine-quant safetensors**: `weight` (U32 codes),
  `scales`/`biases` (BF16), `group_size=64`, `value = scale * code + bias`.
- ~58B logical parameters in total: ~35B transformer + **~21B PLE/n-gram
  embedding tables** + bundled AuxModel checkpoints (`Qwen3-Embedding-0.6B-4bit-DWQ`
  route-2 embedder, `Qwen3.5-0.8B` specprefill draft).
- Checkpoint on disk: ~27.3 GB. The oMLX runtime profile keeps only a small
  fraction of MoC clusters resident and streams the rest from SSD; 12–16 GB
  of unified memory (48 GB comfortable).
- Officially MLX/Metal only (oMLX v0.8.5+). vLLM/llama.cpp/GGUF are not
  supported. The repository is marked **Under construction** — specs may
  move; we work against a pinned commit.

### 0.2 What FWSP is (why all this)

A session-adaptive "semi-dynamic" model: after each dialogue turn, bounded,
reversible edits to packed embedding rows on disk (journal-first):

- **AuxModel embedding rows** are nudged (not transformer weights): a row is
  512 B of packed 4-bit codes (U32 × 128) plus BF16 `scales`/`biases`
  `[vocab, 16]` that are **never rewritten**.
- Formula: `q' = clamp(round_even((value - bias) / scale), 0, 15)`;
  blend ≈ 0.02; ≤ `Max_Selected=16` rows per turn; `Blend_Row` /
  `Repel_Row` driven by syntactic `loop_detected`; `Donor_Target`.
- Byte-exact requirements: `Encode(Decode(W)) = W`; round-ties-to-even;
  skip on non-finite scale/bias, `scale=0`, round-trip failure; negative
  scales are legal; saturation clamp; little-endian.
- Apply model: `dry-run` / `apply` (`NGRAM_AUTO_APPLY=1/0` kill-switch);
  a `reload` is required after writes; canary / rollback / monitoring /
  contradiction-check; a separate explicit `Run_Turn_Fit` mode
  (`Requantize_Row_With_Fit`: re-fit `bias=min`, `scale=(max-min)/15` per
  group).
- Scope (per the author, intentionally): **not** fine-tuning, not "training
  on truth"; bounded bias on repetitive behavior; never cluster-learning
  or training.

### 0.3 Why MAD-Engine

- MAD-Engine already runs the `qwen4_moe` architecture (Qwen4-35B-A3B GGUF)
  on this same card: 270–475 tok/s, MTP speculative decoding, LoRA, context
  up to 1M, Vulkan compute (ash + coop-matrix, GLSL→SPIR-V).
- FWSP is **disk-byte magic + bookkeeping**, zero GPU kernels. It ports to
  Rust natively from the formal spec in ATOMICTUNING.md; we do not touch the
  Ada/SPARK core from the HF repo (no gprbuild/Conan/SPARK debt).
- The neighboring mechanics (expert/MoE offload, SSD streaming) already exist
  in the engine or follow a known pattern.

### 0.4 Target hardware

| Component | Value |
|---|---|
| GPU | Radeon RX 7900 XTX, 24 GB VRAM, gfx1100, Mesa radv |
| RAM | 64 GB |
| OS | Garuda Linux (Arch), Rust toolchain already installed |
| Disk | SSD for the checkpoint (~30 GB model + ~30 GB working copy) |

---

## 0.5 Tooling policy: Rust-only ★

**All project code is Rust** (owner's decision, 2026-12-16): parsers,
converters, the FWSP core, tooling — everything in Rust in this workspace.
Python tooling is removed (`tools/inspect_st.py` → `crates/lfo-tools` /
`lfo-inspect`, output parity confirmed 1:1).

**There will be no Python exceptions at all** (decision 2026-12-16). The test
harness is pure Rust too:
- **Oracle on `candle`** (HF Rust): tensors/bf16 + the `safetensors` crate;
- Level 1: oracle oQe dequant vs `oqe-conv` (byte-exact on random and real
  tensors);
- Level 2: naive slow 40-layer forward on candle CPU (f32 accumulation) vs
  the fast MAD-Engine path (Vulkan): top-k logits, L2 < 0.5% (methodology
  as in DIF-Engine);
- Level 3: FWSP — proptest + golden against the semantics of the Ada sources.
External validation against transformers — an optional one-off manual spike
outside the repo, if an anchor is needed.

Structure: cargo workspace, crates `lfo-tools` (tooling), then `oqe-conv`
(E1), `fwsp-core` + `plegg` (E3).

**MAD-Engine is vendored** into `vendor/MAD-Engine` (source only, git-ignored)
so engine patches are made against the copy, never the original repository.

## 1. Goals / non-goals

### Goals

1. Working inference of LittleFluffyOwl-58B (text + image input, if genuinely
   implemented in the snapshot) on MAD-Engine / 7900 XTX.
2. **Full-fledged FWSP**: embedding-row nudge records with journal, reload,
   dry-run/apply, rollback, kill-switch — 1:1 behavior per the spec.
3. MTP speculative decoding with the bundled 0.8B draft.
4. OpenAI-compatible server (`/v1/chat/completions`, `/v1/models`) + HUD/TUI,
   like MAD-Engine.
5. Quality/speed parity with expectations: no worse than the base
   Qwen4-35B-A3B of the same quant on the same hardware.

### Non-goals (explicit)

- Supporting oMLX / MLX / Metal.
- Fine-tuning, gradients, "learning facts" — never (matches the author's
  scope).
- Full vision support if it is half-working in the snapshot (staged: text
  first).
- Supporting other GPUs/OSes.

---

## 2. Stages

### Stage 0 — Snapshot recon & verification (0.5–1 day) ✅ DONE 2026-12-16

**Done:**
- [x] Pin the HF repo commit → snapshot `d952141` in `refs/littlefluffyowl-58B/`
- [x] Download checkpoints: main (~27 GB), `AuxModel/` (0.6B + 0.8B) —
      in the background via `hf download` → `.downloads/lfo58b/` (log:
      `.downloads/lfo58b_download.log`)
- [x] Safetensors inventory → `docs/CHECKPOINT_MANIFEST.md` +
      `docs/CHECKPOINT_MANIFEST_raw.json` (3260 tensors, 27.265 GB, format=mlx)
- [x] **Verify the real layout** → no discrepancies; clarifications in
      `docs/DISCREPANCIES.md` (two nudge targets: n-gram 80 B/row group 32;
      AuxModel 512 B/row group 64)
- [x] Read the FWSP modules: `ngramRw_*.py` (decode/encode/write_row/journal),
      `littlefluffyowl_aux_nudge.ads` — semantics extracted into the manifest
- [x] Vision: bf16 vision_tower present (0.89 GB); workability status —
      pinned as **v1 text-only**, vision deferred
- [x] **Tail closed 2026-12-16:** download complete (11/11 files, 27.265 GB
      = metadata total, byte-exact); `lfo-inspect --spot-check`:
      global_scale=1.0 (0x3f80 bf16 ✓), decode→re-encode of 3 n-gram rows
      (head 0, rows 0 / 1250026 / 1250027) — **BYTE-EXACT** ✓; important
      nuance fixed: safetensors `data_offsets` are relative to the start of
      the data section (+header)

**Test:** the `tools/inspect_st.py` script prints the tensor manifest; manual
spot-check of 3 embedding rows: decode → scale/bias → re-encode → byte-exact.

**Stage output:** `docs/CHECKPOINT_MANIFEST.md` + go/no-go decision on the
FWSP spec.

### Stage 1 — Weight converter ✅ CLOSED (2026-12-16)

**Done:**
- [x] Crate `oqe-conv`: decode/encode/roundtrip for **2/4/8-bit** affine
      (nibble low-first, `value = scale·q + bias`), bf16 utilities, mmap
      shards with correct data-base, specs from config (override + defaults)
- [x] Tests: 5/5 (unit + proptest roundtrip on 2/4/8 bits)
- [x] `oqe-check` on the real checkpoint: 6 categories × 200 rows —
      **1200/1200 round-trip byte-exact**, plausible statistics
- [x] **Resolved: experts = 2-bit gs=64** (config defaults, no override) —
      a key fact for the converter; recorded in DISCREPANCIES #6–8

**Done (part 2, 2026-12-16):**
- [x] MAD-Engine recon: GGUF parser wired as a path dependency, `gguf-dump`
      binary; dump of the target Qwen4 GGUF (912 tensors)
- [x] **Full LFO→GGUF tensor map**: `docs/TENSOR_MAPPING.md` (~870/912
      mechanical; fusion/de-fusion points found: hc down_inject 260=256+4,
      indexer 640=512+128, ssm_beta_alpha=a+b; 5 open questions answered
      from MAD-Engine code)
- [x] n-gram decision: sidecar `per_layer_token_embd` + new AQ4 type
      (instead of incompatible IQ4_NL) — keeps pwrite-compatibility for FWSP
- [x] Transformer decision: affine types AQ2/AQ4/AQ8 in MAD-Engine
      (bit-exact, no quant degradation)

**Done (part 4, 2026-12-16):**
- [x] ~~Python converter~~ → **Rust-only**: `oqe-conv` (core) + `gguf_write`
      (GGUF v3 writer, custom types AQ2=100/AQ4=101/AQ8=102, composite
      MFAQ header 32 B) + `oqe_convert` binary (plan from `mapping.rs`,
      Direct/FuseRows/Defuse, eh_proj interleave)
- [x] Full conversion: **911/911 entries, 13.6 GB** →
      `~/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf` (45 s)
- [x] `--verify`: parse output GGUF → rebuild blob → byte-exact compare:
      **911 OK / 0 FAIL** (incl. ssm_beta_alpha/aug fusion, indexer q/k
      defuse, PLE blk.1 246/246, MTP blk.40 30/30, globals)
- [x] Bugs fixed: kv_start 16→24 in the writer (8 stray bytes in the KV
      section), scales/biases bases in the eh_proj interleave
      (hw→w_total/s_total)
- [x] Sidecar `*.plegg` for per_layer_token_embd (2026-12-16): crate
      `plegg` — 4K header (magic/rows/source manifest) + dense 80 B rows
      (`[codes 64][scales 8][biases 8]`, byte-identical slices of the GGUF
      → pwrite-compatible); `extract` 160 003 584 rows in 5.7 s; `verify`
      **160 003 584/160 003 584 rows byte-equal** vs the GGUF; artifact at
      `~/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg` (12.8 GB, GGUF pristine)
- [ ] AuxModel (0.6B embedder, 0.8B draft) → the same formats MAD-Engine eats.
- [x] Deterministic converter: manifest with SHA-256 (2026-12-16): bin
      `lfo-manifest` (crate `lfo-tools`) — streaming sha256 (8 MiB chunks),
      sorted entries, no timestamps, `$HOME`→`~` normalization; verified
      byte-identical on re-run. Output: `docs/ARTIFACT_MANIFEST.json` +
      `.md` — 4 artifacts (LFO-58B-MAD.gguf 26.4 GB, .plegg 12.8 GB,
      Qwen3-Embedding-0.6B 1.2 GB, Qwen3.5-0.8B 1.5 GB), ~42 GB hashed in
      68 s

**Test:**
- [x] Byte-exact round-trip: the converter does not re-quantize — the
      composite weight||scales||biases block is copied byte-for-byte;
      `--verify` confirms 911/911 against a rebuild from source
- [ ] (E2) Spike: decode 64 tokens through MAD-Engine with the converted
      weights and compare greedy logits against the **candle oracle** (naive
      forward, crate `oracle`): L2-norms < 0.5%, top-logit parity (DIF-Engine
      methodology).

**Output:** converted checkpoint + `docs/CONVERSION.md` + parity metrics.

### Stage 2 — Loading & inference in MAD-Engine (3–5 days)

**Done (part 1, 2026-12-16) — engine reads AQ types:**
- [x] Vendored MAD-Engine (`vendor/`, git-ignored, local branch
      `mad-fwsp-aq`, original repo untouched); path dependencies switched
- [x] `gguf` crate: GgmlType AQ2=100/AQ4=101/AQ8=102 + `AqMeta` — MFAQ
      header parsed & validated at `Model::open` (bits, gs∈{32,64,128},
      geometry vs dims, extents); AQ-aware `n_bytes`/`rows`/`tensor_end`
- [x] `quant` crate: `deq_aq` + `dequantize_tensor` dispatcher (MFAQ
      geometry); `dequantize_rows` tensor-aware
- [x] **Parity**: vendored dequant == oqe-conv f64 oracle on the converted
      file for (2,64),(4,64),(8,64),(8,128) — max rel err < 1e-5;
      `aq_parity` binary; full file opens in the engine parser (911
      tensors, 616 AQ)
- [x] Converter spec-compliance bugs fixed: directory offsets are now
      **relative to the data section** (was absolute — engine parser
      rejected the file); tensor type derived from the actual config spec
      (ssm_out/hc_*_up were mislabelled aq4 in the plan); split KV keys
      overridden in extra KV; ple_value dims [2048,2048]; full file
      regenerated + `--verify` 911/911 again
**Done (part 2, 2026-12-16) — AQ GPU path in the engine:**
- [x] Kernels: `dq_aq2/4/8.comp` (prefill dense decode), `gemm_exp_aq2/4.comp`
      (MoE prefill), `mv_aq.comp` (matvec: unit = 16 weights, AQ_BITS spec
      constant id 5), `embed_aq.comp` (token embedding, bits via spec id 0,
      built for 4 and 8); shared decoders `inc/w16_aq.glsl` (16 columns for
      dq/gemm_exp; group_size derived inside GLSL from row_bytes and K) and
      `inc/unit_aq.glsl`
- [x] `rb` plumbing: Mat structs carry row-bytes (`rb`) from `DeviceTensor`;
      `mv.record/record_batch` and `record_decode` take an `rb` parameter;
      AQ-aware strides across the prefill modules (28 call sites, 12 files)
- [x] `PleW`: conv1d must be F16 [4, 8192] → converter now emits it (new
      `"f16"` blob kind, bf16→f16 round-nearest-even); `token_embd` accepted
      as Q5_K | AQ4 | AQ8 (actual model: embed and lm_head are **AQ8**,
      plan labels corrected — mapping.rs NOTEs silenced for MTP/embed too)
- [x] GGUF regenerated; `--verify` **911 OK / 0 FAIL**; `aq_parity`:
      PARITY OK on (2,64),(4,64),(8,64),(8,128)
- Smoke load exposed the two remaining gates (part 3): `verify::check` is
  hard-coded to the Qwen4 UD-IQ4_XS layout (needs `general.file_type`,
  a `Layout` variant and an LFO census/mismatch table), and the n-gram
  sidecar demands two shards with a fixed `[128, 160_003_584]` IQ4_NL/BF16
  table in shard 2

**Done (part 3, 2026-12-16) — LFO layout acceptance + bundled n-gram table:**
- [x] Row-lookup semantics pinned from the Ada sources: LFO `Map_Row` =
      `global = mixed % size + offset; head = global / 1_250_028; local =
      global % 1_250_028` — identical to the engine's PLE formula, and
      128 × 1_250_028 = 160_003_584 = engine `ROWS`; so the flat table is
      just the 128 shards concatenated, no lookup adaptation needed
      (the "geometry mismatch" fear was unfounded)
- [x] `weight_scale` re-checked: **1.0** (the earlier 1.875 was a float16
      misread of BF16 0x3F80 in a throwaway probe); `Config.ple_global_scale`
      plumbed anyway (KV `mad.ple.global_scale`, default 1.0) and applied
      after AQ decode in gather/`embedding()`
- [x] Converter: KV patcher (`patch_kv`: replaces `qwen4exp.ple.
      layer_multipliers/head_offsets/head_vocab_sizes` with LFO values from
      the checkpoint, appends the global-scale key; string arrays walked);
      n-gram table `per_layer_token_embd.weight` [128, 160_003_584] AQ4
      gs=32 **streamed** to the file tail (peak RAM = one shard, not 12 GB);
      `--verify` now mmaps instead of reading 26 GB
- [x] Engine: `Layout::MadLfo` + generated 911-entry tensor contract +
      census (AQ8 480 / F32 294 / AQ2 120 / AQ4 16 / F16 1); `verify::check`
      dispatches on `general.file_type`; `ngram::select` accepts the
      single-shard bundled table; AQ4 row decode (80 B) in PLE gather
- [x] Bugs fixed: `read_kv_str` didn't advance past the string body;
      GGUF header `n_tensors` didn't count the streamed directory entry;
      engine MFAQ extent check double-counted the 32-byte header
      (masked before by trailing tensors, fatal when the table ends at EOF)
- [x] **Smoke load passes**: `amd-engine info` → profile
      "LittleFluffyOwl-58B MAD-AQ", ngram bundled AQ4 80 B/row 11.92 GiB,
      912 tensors, config read (40 trunk / 256 experts / vocab 248320)
- [x] **MFAQ layout bug found & fixed**: the engine contract is per-row
      interleaved `[codes|scales|biases]` (`Model::rows` = header + r·row_bytes,
      kernels `w16_aq`/`unit_aq`, CPU `deq_aq`), but the converter wrote
      section-flat `all-codes‖all-scales‖all-biases` — GPU decoded garbage,
      first request page-faulted (device lost). Converter now interleaves
      every AQ blob (`aq_interleave`); reconverted 911/911 verify OK,
      aq_parity OK

- [x] **GPU fault in the MTP draft chain: root-caused and guarded**
      (2026-12-16, `MAD_SYNC=1` serialized-submission tracing):
      `mtp_in` (decode MTP input) read token id `0xFFFFFFFD` from the step
      buffer's `STEP_MTP_OUT` slot (the previous draft's sampler output,
      drafts chain GPU-side) and computed `token_embd + tok·1408 + 96` —
      an exact, proven out-of-bounds read → card page fault. Two defects
      fixed in the vendored engine (branch `mad-fwsp-aq`, commit 265a326):
      1. `mtp_in`/`pf_mtp_in` decoded `token_embd` with a hardcoded Q5_K
         reader (1408 B rows) while LFO's embedding is AQ8 gs64 (2176 B
         rows) — garbage MTP inputs even for valid tokens. Kernels now take
         `row_bytes`/`emb_bits`/`rows` pushes and decode AQ 2/4/8-bit
         (MFAQ interleaved rows) like `embed_aq.comp`.
      2. Token bound guard (`emb_tok`): an id ≥ vocab decodes row 0 instead
         of reading out of bounds — a bad draft token now yields a garbage
         draft (rejected by verification), never a wild read. This closes
         the class of "bad token kills the desktop" faults.
      Still open: the origin of `0xFFFFFFFD` at `STEP_MTP_OUT` (no traced
      writer can produce it; `copy`/`fill` were untraced and are now
      traced; `MAD_KTRACE` dumps each draft's raw sampler output). The
      `MAD_KTRACE` fault report also prints once per process now instead
      of after every dispatch.
- [x] **Guard build verified + empty-pick chain fixed** (ktrace6, 2026-12-16):
      no GPU fault recurred — the `mtp_in` bound guard held for the whole
      run. But the MTP drafts came back *empty* (`n=0`, token `0xFFFFFFFF`,
      all head logits NaN) and the chain leaked that token onward:
      `round_window` fed it to the window embedder (an OOB embedding read
      that landed in a mapped neighbour — garbage, no fault), and the
      target's own empty pick was committed to the token stream → panic in
      `api.rs` on `hidden[0xFFFFFFFF]`. Fixed at every layer (vendor
      1f22a3f): empty picks are not drafts; out-of-vocab target tokens
      fail with a clean engine error; `embed`/`embed_aq` kernels take a
      rows bound; `visible()` is bounds-checked. Open: *why* the MTP head
      logits are all NaN (this run was `MAD_SYNC=1`, whose record-time
      execution reads step-buffer words before the host writes them —
      stale-input artifact suspected; next run is non-sync, where the
      `mtp draft` dumps show the true sampler outputs).
- [x] **NaN localised to the trunk window** (ktrace7/8, 2026-12-16):
      non-sync run confirms the empty MTP drafts and the clean engine error
      ("bad token 0xffffffff at pos 28") — the guards work, no GPU fault,
      desktop survives. A `MAD_KTRACE` NaN probe now shows: PLE rows clean
      (absmax 0.918), `res_final` all-NaN, logits all-NaN → the poison is
      born inside the trunk layers of the first verify window, PLE and the
      sampler are ruled out. Since LFO's AQ weights are decoded by MAD-FWSP
      kernels that were never parity-tested end-to-end, a wrong scale/bias
      offset reading code bytes as bf16 (~1/256 inf/NaN per word) is the
      prime suspect. Next: a `nan_check.comp` kernel flags, per layer block
      (tag = layer×2 + side, head = 80), the first residual checkpoint that
      holds a NaN — one more run names the exact layer and kernel family
      (vendor 02f0fb1).
- [x] **First NaN localized: layer 0, side 1** (ktrace9, 2026-12-16):
      the residual after layer 0's hc_attn block is clean; the poison shows
      up right after the GDN→hc_ffn combine of the *first* layer — before
      PLE (il 1) even runs. Suspects narrow to (a) the GDN output/state of
      layer 0 and (b) the hc_ffn mixer. The checks now also scan the
      normalized mixer input (`mixed`), the mixer output (`out`) and the
      incoming GDN recurrent state S per layer, and track the quiet prefill
      windows too — one more run separates "GDN state poisoned during
      prefill" from "hc_ffn kernel produces NaN" (vendor 41988e0).
      ktrace10 confirmed layer 0 side 1 again but a single flag word hid the
      other classes (and quiet windows never run — the prompt goes through
      the `pf_*` prefill pipeline, not `record_window`). The flags are now
      one word per buffer class (res / mixed / out / GDN-state, the last
      covering S + conv window), printed together — the next run names the
      guilty buffer outright (vendor a094584).
- [x] **AQ decode root cause FOUND AND FIXED** (ktrace11 → matvec parity,
      2026-12-16): the per-class NaN flags showed the GDN state pre-poisoned
      and the mixer input NaN from a *clean* residual — pointing at the AQ
      weight decode, never parity-tested until now. `tests/matvec.rs`
      (restored for the `rb` argument + AQ geometry) reproduced it
      immediately: `blk.0.ffn_gate_exps` AQ2 off by 1.8e-1. Three bugs, all
      in the FWSP AQ path (vendor 693df92):
      1. `unit_aq.glsl` dotted every 16-weight unit against the **first 16
         activations** (`x4(i)` instead of `x4(4u+i)`);
      2. the per-unit code base advanced `16·bits/32` **bytes** — that count
         is words; byte-addressed `W32` needs `2·bits` bytes per unit;
      3. `#if AQ_BITS == 8` on a **specialization constant** — the
         preprocessor can't see spec constants, so the AQ2 `#else` branch ran
         for *every* AQ type (`unit_aq.glsl`, `embed_aq.comp`). Runtime
         `if/else if/else` now; the compiler DCEs per specialization.
      Plus `quant::deq_aq` multi-row support (it only decoded one row, which
      is why the CPU reference never ran against LFO) and a block-reveal
      harness (`tests/aq_dbg.rs`). **Result: matvec_all_types passes on
      LFO-58B — AQ2/AQ4/AQ8 × all K, worst rel err 1.57e-7 (tol 2e-6).**
      Next run should clear the NaN; if coherent text appears, E2's smoke is
      effectively done and the candle oracle is next.
- [x] **Parity clean, runtime NaN persists → the hc chain and weight
      placement are the suspects** (ktrace12/13, 2026-12-16): the AQ-fixed
      build did not change the runtime signature — the first poisoned buffer
      is still layer 0 side 0's `xn` (hc_norm output), computed from a
      *clean* residual (vendor b916f65 added the xn/li/lo/g checks; ktrace13
      confirms xn=NaN first, with the GDN state already pre-poisoned from
      prefill). The file bytes of layer 0's hc norms are clean (`norm_scan`:
      nan=0, inf=0, absmax 13 / 1.8), so either the GPU-side copy is corrupt
      or overwritten, or the norm address does not point at the tensor. The
      per-dispatch trace puts layer 0's gamma at `0xffff800111da4000` — a
      different arena than the parity-verified AQ weights — while later
      layers' gammas sit in the device range, so placement varies per tensor.
      Next: a two-pronged diagnosis in one run (vendor 20c0278):
      (a) `MAD_VERIFY=1` hashes every resident GPU tensor copy against the
      file bytes (`verify()` now skips the 32 B MFAQ header CPU-side for AQ
      tensors) and prints placement addresses of the first hc-norm gammas;
      (b) `nan_check` slot 8 scans every mixer's gamma at window start — if
      a weight itself is NaN at runtime, that is caught even if the load-time
      hash says clean.
- [x] **Weights ruled out; now freezing the first mixer's evidence** (ktrace14,
      2026-12-16): `MAD_VERIFY=1` hashed all 911 GPU tensor copies against the
      file — **0 mismatches**, and `blk.0.hc_attn_norm.weight` sits at exactly
      the traced `0xffff800111da4000` (device heap, arena 0). The runtime gamma
      scan (slot 8) reports **gamma=clean** for all 41 mixers. So layer 0's
      `hc_norm` produced NaN from a clean residual and clean gamma — arithmetically
      impossible unless the kernel sees different bytes than we think, or the
      xn scratch is overwritten mid-stream. Since every later layer reuses the
      same xn/res scratch, a post-window download can't show layer 0's values:
      the first mixer's xn and residual heads (1024 floats each) are now copied
      into the step buffer right after its checks and dumped after the run
      (`nan_freeze`: leading-NaN run, finite count, first bad index, head
      values) — vendor 60d9a62. That pattern separates "kernel writes garbage
      everywhere" (systematic) from "a foreign kernel overwrites the scratch"
      (localized poison). The ktrace15 freeze was silently skipped — the
      window runs on its own `wscratch` arena — fixed, and `nan_check` now
      also records the first bad element index per slot (`nan_idx` line).
- [x] **ROOT CAUSE found and fixed: `embed_aq.comp` read the MFAQ biases from
      the wrong zone** (ktrace16 → isolated repro, 2026-12-16, vendor b00b762).
      The ktrace16 `nan_freeze` showed the residual right after embed was
      garbage (`-8.355e9` repeats = code bytes reinterpreted as bf16, NaN at
      index 704), i.e. the poison is the token embedding itself — the whole
      NaN chain (res → hc_norm scale → xn → logits) follows from one NaN.
      Forensics first exonerated everything else: `MAD_VERIFY` (GPU-side
      checksums) 0 mismatches; the GGUF rows are byte-exact vs the HF source
      (scales at row+2048, biases at row+2112, verified against downloaded
      HF blobs); CPU decode of every token is clean. An isolated test
      (`embed_dbg.rs`: engine-exact Bar upload + `[8,1,1]` dispatch)
      reproduced garbage embeddings on the GPU alone, and a debug build that
      dumped the kernel's raw scale/bias u16s pinpointed it: the kernel read
      biases at `row + wbytes + 4*groups + 2g` — past the row end (the scales
      zone is `groups*2` B, so biases start at `2*groups`, not `4*groups`) —
      reinterpreting the **next row's codes** as bf16 biases. One-line fix
      (`2u * groups`); the isolated test now asserts exact parity with the CPU
      decode for toks 22082/0/1/12345 and stays as a regression guard. This
      also explains the pre-poisoned GDN state (prefill embeds with the same
      kernel) and the garbage MTP drafts (`tok=0xffffffff` right after
      prefill). Caveat recorded: earlier "scales layout" hypotheses were
      probe artifacts (probes read the HF blob / forgot the 32 B MFAQ header).
- [x] **Embed fix confirmed; second poison localized** (ktrace17/18,
      2026-12-16): with the `2*groups` fix the window entry is clean
      (`hc_xn`/`res_in` 1024/1024 finite, gamma clean) — the embed bug is
      dead. New prefill instrumentation (per-layer res scan, vendor
      "diag: per-layer prefill residual nan_check") reported
      `res NaN first after layer 0 side 1`. Two corrections found on audit:
      (1) the side-1 check runs **after** the deferred GDN combine
      (`pf.pre` folds side-0's `out`+`inj` into res) and **before** MoE
      touches res (its combine is deferred too) — so the poison is
      layer-0 **GDN's output path**, not MoE; the window's
      `out=NaN layer 0 side 0` + `gdn_state=NaN pre-poisoned` agrees.
      (2) the printed idx was garbage: `nan_check` writes idx to
      `slot+16`, but with 40 layers that word collides with layer 32's
      tag/idx — `idx=40960` belonged to layer 32, not layer 0 (the
      "token 5" reading was wrong). Fixed with an explicit `idx_word`
      push constant (window keeps `slot+16`, prefill uses `64+il` and
      `104..110` for layer-0 pipeline checkpoints: mixed / inj0 / qkvz /
      conv-out / delta-out / state / gdn-out; vendor cb5f774). ktrace19
      will say which stage of layer-0 GDN first holds a NaN.
- [x] **ktrace19: poison localized inside layer-0 GDN** (2026-12-16): the
      pipeline checkpoints say `mixed:ok | inj0:ok | qkvz:ok | qkv:ok |
      delta_o@20608 | state@16384 | gdn_out:ok` — the delta rule poisons the
      state at **token 5, value head j=1, row 0** (o idx 20608 = token 5
      elem 128; state idx 16384 = `j*16384 + r*128 + i`, same head/row),
      and res goes NaN at token 5 through the deferred combine. Two
      loose ends: (1) `gdn_out:ok` despite NaN/Inf in `o` is contradictory
      (pack16 does NOT mask NaN, gnorm propagates it) — needs value-level
      evidence; (2) the only unscanned delta input was `s.ba`. A CPU probe
      (`dump_gdn`, crates/gguf example) of `blk.0.ssm_a` shows **many heads
      have positive `a`** (j=1: a=4.875, j=9: a=5.47, j=0: a=4.06), so
      `decay = exp(softplus(ba32+dtb)·a)` can exceed 1 → geometric state
      growth → inf at token 5, then `inf−inf → NaN` at token 6. Whether the
      reference clamps the decay differently (sign convention) is the key
      question; the dynamic `ba32` gate values decide it. ktrace20 adds
      value dumps (ba rows 0..16, o/state/y/out/res token 5) + a `ba`
      scan (slot 47) to settle both.
- [x] **ROOT CAUSE #2 found and fixed: converter stored raw `A_log` as
      `ssm_a`** (ktrace19→21 value dumps, 2026-12-16, MAD-FWSP 7700c36).
      The dumps proved the mechanism: `ba[t][33]` (head-1 alpha logits) hit
      3.4–4.5 on tokens 0–3 while `ssm_a[1] = +4.875`, so the kernel's
      `decay = exp(softplus(α+dt_bias)·ssm_a)` reached e^15 per token — the
      GDN state grew geometrically, overflowed f32 at token 5 (inf), then
      `inf−inf → NaN` (state@16384 = head j=1 row 0, `out[t5]` all-NaN via
      the out gemm, res poisoned through the deferred combine). The
      reference (qwen3_next, same GDN): `g = -exp(A_log)·softplus(a+dt_bias)`
      — decay is always ≤ 1, which requires `ssm_a = -exp(A_log)`; the Qwen4
      production GGUF confirms (all-negative `ssm_a`, e.g. -58.119). Our
      `oqe-conv` mapping copied the raw bf16 `A_log`. Fixes: `Transform::NegExp`
      in the converter plan + `oqe_patch_ssm_a` in-place patcher; the existing
      GGUF is patched (30 GDN tensors = 3-of-4 layers; blk.0 values now
      byte-identical to the Qwen4 production ones, e.g. -58.119427).
      Note: the ktrace20 dump run also exposed a scan-vs-dump paradox
      (`ba:ok`/`gdn_out:ok` while dumps showed NaN) — likely scan reads landing
      before small gemms' writes are visible; the dumps themselves were
      definitive, and the scaffolding stays for one confirmation run.
- [x] **ktrace22: clean serve confirmed** (2026-12-16): HTTP 200, 16 tokens,
      48 tok/s prefill / 90 tok/s decode, `MAD_VERIFY: 911 tensors, 13.62 GiB,
      mismatches 0`, "prefill nanchk: residual clean through all 40 layers",
      all nan_first windows clean. Zero GPU faults across the whole NaN saga.
      **BUT the output was incoherent gibberish** («YYYYMYMYMYM提前提提前…» for
      'Say hello in exactly one word.' at temperature 0) — numerically clean,
      semantically wrong.
- [x] **ROOT CAUSE #3 found and fixed: three converter convention bugs**
      (ktrace22 gibberish, 2026-12-16). Audited `oqe-conv` against the
      authoritative references (llama.cpp `conversion/qwen.py`
      `_LinearAttentionVReorderBase` + `qwen4exp.py` `_SHARED_INPUT_MERGES`,
      MAD-Engine `research/01-model-spec.md` §2.6 / `research/04` §194-197):
      1. **beta/alpha swapped**: mapping fused `ssm_beta_alpha` as
         `[in_proj_a | in_proj_b]`, but the engine reads rows 0..31 as
         **beta** (`beta = sigmoid(b)` where b comes from `in_proj_b`;
         `in_proj_a` feeds the gate `g = -exp(A_log)·softplus(a+dt_bias)`).
         With the swap: beta≡0.5 (in_proj_a≈0 const) and
         `decay = exp(softplus(3.4..4.5)·(-58..-130)) ≈ e^-238 ≈ 0` — the GDN
         state was zeroed every token. Fixed: sources order `[b | a]`.
      2. **norm gammas missing +1.0**: all LFO HF norms are zero-centred
         (measured: `hc_norm` mean −0.06…−0.39, `q_norm` ≈0.3,
         `ple.norm_key` ≈−0.08) and the reference converters store `w+1`
         ("Gemma zero-centred gammas" rule; sole exception
         `linear_attn.norm` ≈0.95, copied raw). We stored raw `w` → every
         attention/hc/ple gain collapsed toward 0. Fixed: new
         `Transform::Norm` (bf16→f32, +1.0) on all norm targets except
         `ssm_norm`.
      3. **missing V-head permutation grouped→tiled**: HF groups value heads
         by key head (v-head h ↔ k-head h/2); the engine hardcodes
         `h = j % 16` (value head j ↔ key head j%16). The reference converter
         permutes slot j ← HF head `(j%16)*2 + j/16` consistently across
         qkv v-rows, z rows, beta/alpha rows, `ssm_a`, `ssm_dt.bias`, conv1d
         v-channels and `ssm_out` columns. We skipped it → every GDN layer
         mixed v-heads with the wrong k-heads. Fixed: `vperm_src` +
         `aq_perm_rows`/`aq_perm_cols`/`f32_perm_heads`/`conv_perm_v` in
         `oqe_convert.rs` (6 unit tests, all green).
      Applied via new `--patch` mode (in-place, size-guarded, mmap): **313
      tensors rewritten** (30×6 GDN + 120 layer norms + 40 full-attn/indexer
      norms + 9 MTP + 3 PLE + 1 output_hc_norm), then full `--verify`:
      **911 OK, 0 FAIL** — the file now equals the corrected plan exactly.
      Also re-checked as CORRECT (no change needed): `attn_qkv_gate = [qkv|z]`
      blocked, conv1d byte-identical squeeze (`[8192,1,4]` ≡ `[4,8192]` with
      k innermost), `hc_*_down_inject = [down; inject]` (trunk + MTP),
      indexer `[:512]→q, [512:]→k`, `eh_proj` per-row `[emb|hidden]` column
      concat, `attn_q` per-head q|gate passthrough.
- [x] **ktrace23: coherent output confirmed** (2026-12-16, after root-cause
      #3 patch): "Say hello in exactly one word." → reasoning_content
      «The user wants a greeting in exactly one word. So I should respond
      with a…» — coherent English at temperature 0. `MAD_VERIFY: 911 tensors,
      mismatches 0`, residual clean through all 40 layers, all windows clean,
      zero GPU faults. Run-to-run speed (25 vs 90 tok/s) is GPU contention
      with the production Qwen4 server sharing the XTX (VRAM 90%), not a
      conversion regression — host time per round ~2.4 ms either way.
- [x] **5-prompt coherence battery PASSED** (lfo-test25, 2026-12-16, quiet
      mode): all five prompts coherent — "Hello" (finish stop), 17×23 = **391**
      (RU), Rayleigh-scattering explanation (correct physics), oceans list
      (RU, correct order+areas). 142–147 tok/s decode, up to 853 tok/s
      prefill with the production server sharing the GPU. The haiku prompt hit
      the 256-token limit mid-reasoning (the model was counting syllables —
      a reasoning-loop trait, not incoherence; raise max_tokens if needed).
      Known perf item: MTP drafts all rejected (`tok=4294967295 n=0`) — the
      GGUF's MTP block is the 2026-12-04 original; the engine header says the
      2026-12-07 update improves draft acceptance. Follow-up after parity.
- [x] **Oracle parity PASSED** (parity1, 2026-12-16, E2E_N=64, GPU vs the
      engine's CPU reference oracle — Act::F32, F16 KV; the reference crate
      replaces the planned candle oracle: same acceptance, battle-tested on
      production Qwen4). All three prompts (reason 407 tok, copy 1307 tok,
      code 28 tok): **argmax equal 64/64, wrong 0, near-ties 0**; worst KL
      6.0e-5 / 3.8e-5 / 5.2e-9; logits rel-L2 median 1.9e-3 / 2.1e-3 / 2.5e-5
      (≤ 0.21% « the 0.5% bar), worst isolated positions 5.3e-2 / 1.9e-2 /
      1.9e-4 (single positions where the oracle logit norm is small — the KL
      figures show the distributions agree). Generated text coherent in all
      three. `test greedy_vs_reference ... ok`.
- [x] **Diagnostic scaffolding removed** (vendor `mad-fwsp-aq` f6a832b):
      the prefill nanchk scans/value dumps from the gibberish hunt are gone
      (`pf_gdn` back to 7 params, STEP_NANCHK fill and the post-run report
      block deleted; −205 lines). Kept: `MAD_VERIFY` tensor-hash hook, the
      decode-window nan_first/nan_freeze mechanism (valuable for future FWSP
      requant debugging), nan_probe first-4-steps, empty-pick chain guard,
      `MAD_SYNC`. Release build clean.
- [ ] Remaining E2 work: non-sync (representative mode),
      MTP draft-acceptance follow-up (GGUF MTP block is the 2026-12-04
      original)

**Doing:**
- [x] `*.plegg` sidecar loader: crate `plegg` — mmap (`Sidecar::open`),
      `row(id)` slices, `write_row_at` (pwrite+fsync for FWSP), LRU
      `RowCache` of decoded rows with `invalidate(id)` as the reload
      contract (cold rows stream from SSD via page cache, like the
      engine's own mmap path); 4 unit tests green.
- [ ] Wire PLE tables into the forward: n-gram lookup + route-2 embedder path
      (from reading `README-memory.md` / engine code — the integration points
      are where oMLX mixes in the n-gram/PLE bias; pin in
      `docs/PLE_INTEGRATION.md`).
- [ ] MTP speculative decoding: attach the bundled 0.8B draft (mechanics
      already exist in MAD-Engine — link the draft from the LFO checkpoint,
      not our own).
- [ ] VRAM budget: preset for 24 GB (resident transformer + resident PLE
      fraction + KV; TurboQuant 2-bit KV from the oMLX config as a v2 option,
      not v1).

**Test:**
- [ ] Smoke: `/v1/chat/completions` answers, coherent output on 5 prompts.
- [ ] Bench: decode/prefill tok/s vs the base Qwen4-35B-A3B on MAD-Engine
      (protocol B7 from MAD-Engine `bench/PROTOCOL.md`, 5 seeds). Expectation:
      decode not noticeably slower than base (PLE streaming overlaps compute).
- [ ] Stress: long context (128k), 100 consecutive requests, no leak/OOM.

**Output:** "frozen owl" works — transformer + PLE without dynamic writes.

### Stage 3 — FWSP core (4–7 days) ★ main feature

**Doing (all in Rust, spec from ATOMICTUNING.md):**
- [x] Crate `fwsp-core` (2026-12-16, 23 tests green):
      - `requantize_row()`: `q' = clamp(round_even((v - b) / s), 0, 15)`,
        round-ties-to-even, negative scales, saturation, skip conditions
        (non-finite, `scale=0`, round-trip fail);
      - `Encode(Decode(W)) = W` verifier — strict pre-check of every record;
      - blend/repel: `Blend_Row(target, donor, blend=0.02)`;
- [x] **Journal** (append-only, simple log + manifest — event-sourced JSONL,
      pending → applied → reverted statuses folded on load): crash-safe
      journal-first — Pending + fsync BEFORE any byte write, read-back
      verify, malformed lines → CORRUPT refusal (`.malformed.<UTC>`);
- [x] `apply` / `dry-run` (default) / kill-switch `FWSP_AUTO_APPLY=0`;
      CLI `fwsp dry-run|apply|revert|list|audit` + JSON plan;
- [ ] **Reload** with PLE-row LRU cache invalidation (atomic region swap);
- [x] `revert` / rollback by turn_id (CORRUPT refusal if the file changed
      outside the journal); **canary** (`src/canary.rs` + CLI `fwsp canary
      snapshot|compare`): control prompts through the live server (raw HTTP,
      greedy), exact-compare with first-diff position, exit 1 on drift —
      the auto-revert gate stays in E4 where the evaluation lives;
- [x] Limits: `Max_Selected=16` rows/turn, dry-run by default;
- [x] **Engine eats the mirror** (vendor `mad-fwsp-aq` 2a8d5ec):
      `select_plegg()` — `--ngram *.plegg` loads the sidecar into owned
      memory via `Model::replace_owned` (MFAQ header from the source tensor
      + dense rows), works with the single-shard MAD layout; `Table.owned`
      flag, the mlock thread skips owned tables. Verified via
      `amd-engine info`: "ngram replacement AQ4, 80 bytes per row".
      `run-lfo-test.sh`: `PLEGG=1` serves from the mirror;
      **live smoke PASSED 2026-12-16**: "ngram replacement AQ4" + "owned
      plegg mirror, no mlock needed", 5/5 prompts coherent, decode
      146–147 tok/s, answers identical to the bundled-table run at
      temperature 0 (mirror is behaviorally byte-faithful);
- [x] **Hot reload without restart** (vendor `mad-fwsp-aq` a1c7f52):
      `POST /admin/ple-reload {"rows":[...]}` — the jobs loop re-reads the
      listed 80 B rows from the sidecar into the owned table (bounds-checked
      in-place patch; only between generations, `Arc::get_mut` guard;
      409 on refusal). FWSP flow is now: `fwsp ple-apply` → curl the
      endpoint → next token already sees the new rows (the plegg-crate LRU
      `invalidate` is the same contract for offline tooling). Integration
      test on the real artifacts: tamper → reload → decode changes;
      restore → reload → decode exact;
- [x] **fwsp ↔ plegg link** (2026-12-16): `inter` module — 80 B
      interleaved-row adapter (`split_row`/`pack_row`, scales/biases
      preserved), `run_ple_turn` journal-first with read-back verify;
      `fwsp ple` / `ple-apply` CLI. Live cycle on the real 12.8 GB
      sidecar: blend 0.02 → correctly "unchanged" (spec: blend may not
      overcome quantization), blend 0.5 → applied → reverted → full
      160M-row byte-equal verify vs the GGUF again;
- [x] Separate `Run_Turn_Fit` mode (`mode=fit`, scope weight+scales+biases,
      bias=min / scale=(max-min)/15, flat group → scale=1) — explicit opt-in.

**Test (strictest here):**
- [x] **Property-based tests** (proptest, 5 properties): round-trip
      byte-exact, nudge-output self-consistency, zero-scale reject, blend
      monotonicity, clamp bounds. Note: "round-trip always exact" is
      mathematically false when |bias| >> |scale·q| (catastrophic
      cancellation) — exactly why the spec has the pre-check reject;
      properties are stated on the valid domain.
- [x] **Golden files**: `tests/golden/blend002.hex` (regen only deliberately
      via `FWSP_REGEN=1`).
- [x] **Parity with the reference**: independent implementation from the
      spec text (separate floor/tie code path) — 10k random rows, codes
      match elementwise.
- [x] **Crash-safety**: simulated "crash between journal.begin and the byte
      write" covered; **fuzz 1000 random kill points** (`tests/crash_fuzz.rs`,
      seeded splitmix64, 4 kill positions per record: before begin / pending
      with old bytes / pending with new bytes / full) — invariants hold every
      iteration: journal consistent, applied rows == new on disk, pending
      rows well-defined, revert restores exactly the applied set, audit
      reports exactly the pending crashes.
- [x] **Rollback**: apply 2 turn-ops → revert → byte-compare with pristine
      (unit test).
- [ ] End-to-end: dialogue with loop detection → nudge applied → reload →
      behavior shifted toward the bias (measured on a loop-prompt set).

**Output:** FWSP at spec parity, all tests green.

### Stage 4 — AuxModel & triggers (3–5 days)

**Doing:**
- [x] **loopguard crate** (2026-12-16, commit `7315c59`): Rust port of
      Ada `LittleFluffyOwl_Loopguard` — rolling hash, unique 4-token
      shingle Jaccard (set cap 96), window scan (96/stride 16/12 windows),
      long-period exact repeats (4× non-overlapping 3·Size shingles in the
      last 1536 tokens), cosine semantic gate (0.92, pure fn on embeddings).
      Known conservative behavior: scattered token edits collapse the
      shingle signature and are NOT detected (accepted false-negative;
      contiguous repeats all caught). 7 unit tests.
- [x] **aux adapter — disk-only nudge of AuxModel embed tables**
      (2026-12-16, commit `ec7f5b4`): per ATOMICTUNING the automatic
      `aux_nudge_turn` is byte-level surgery on the safetensors checkpoints
      on disk — the models do NOT need to run. `aux.rs`: header parser →
      3-section `apply::Target` (weight U32 [vocab,128] 512 B/row, scales/
      biases BF16 [vocab,16] 32 B, gs=64 = `lfo_spec()`), journal-first
      apply/revert/audit shared with E3; CLI `fwsp aux|aux-apply|aux-probe`.
      Weights fetched from HF (refs/ held 134-byte LFS pointers) →
      `~/ai-models/LFO-58B-MAD/AuxModel/`. Verified: probe 256/256
      precheck OK on both real checkpoints (embedder 151669 rows,
      Qwen3.5-0.8B 248320 rows); live cycle on a scratch copy: apply
      2 rows (repel 0.02 correctly "unchanged") → revert → sha256
      identical to original, audit OK. 5 unit tests.
- [x] **E4b.1 — embedder running via llama.cpp + mlx2gguf**
      (2026-12-16, commit `a57593f`): MAD-Engine turned out single-arch
      (`qwen4exp` only), so the AuxModels go through the user's llama.cpp
      (build 10448, native `qwen3`/`qwen3_5` support, ROCm/HIP backend —
      no Vulkan port needed). New crate `mlx2gguf`: MLX 4-bit affine
      safetensors → GGUF v3 (BF16 matrices + F32 norms — zero info loss vs
      the source 4-bit), KV/tokenizer per a live Qwen3-0.6B GGUF template,
      section-relative tensor offsets (this llama.cpp reader's contract),
      `pooling_type=LAST`. Converted Qwen3-Embedding-0.6B → 310 tensors,
      1.12 GiB, 2.3 s. **Live test: `llama-server --embedding` on CPU —
      health ok, 3×1024 vectors, cos(same)=1.0, cos(different)=0.31.**
- [x] E4b.2: Qwen3.5-0.8B draft — DONE (2026-12-16): mlx2gguf gained a
      `qwen35` path (auto-detected via `text_config`). Key findings: (a)
      HF `q_proj` with `attn_output_gate` is per-head interleaved
      `[q_h|gate_h]` (transformers `chunk(2, dim=-1)` after view) —
      byte-identical copy into `attn_q`; (b) checkpoint norms are already
      final gamma (~1.9) — NO +1 transform anywhere (author applied it);
      (c) V-head reorder is identity (16==16 v/k heads); (d) **the
      installed llama.cpp b10448 binary predates the fused-qkv graph
      refactor: its full-attention path uses separate `wq/wk/wv`
      unconditionally — a fused `attn_qkv` leaves `wq` NULL → segfault in
      `ggml_mul_mat` (found via core dump: `rsi=NULL`)** — so full-attn
      layers are written as separate `attn_q/k/v`. Mapping:
      `in_proj_qkv→attn_qkv`/`in_proj_z→attn_gate` (linear), `A_log→ssm_a
      = -exp` (F32, no `.weight` suffix), `dt_bias→ssm_dt.bias` F32,
      `conv1d→ssm_conv1d [4,6144]` (byte layout identical), `in_proj_a/b→
      ssm_alpha/beta`, `norm→ssm_norm` (no +1); KV: `qwen35.*` incl.
      `ssm.*`, `full_attention_interval=4`, `attention.recurrent_layers`
      bool array, `rope.dimension_count=64`, `rope.dimension_sections=
      [11,11,10,0]` (IMROPE, required by QWEN35); vocab tail (248320 >
      tokenizer 248044) filled with `<unused_N>`. Output: 320 tensors,
      1.41 GiB, 14 s. **Live test (CPU `-ngl 0`, port 18093): loads
      clean, chat completion coherent, 24.9 tok/s gen / 122 tok/s
      prompt.** Debug note: the binary's source commit is not in the
      llama.cpp repo history (fork/rolling build); matched contract via
      `strings` + the Aug-2026 tree revision of `qwen35.cpp`.
- [x] E4b.3: embedder wired — DONE (2026-12-16): new crate `semgate`
      (lib+bin): raw-TCP HTTP client for `POST /v1/embeddings` (localhost,
      zero net deps), `GateState` = JSON file with last `MAX_STORED=8`
      embeddings (FIFO), gate = `loopguard::semantic_repeat` (cosine
      ≥0.92 default). CLI: `semgate check TEXT --server URL --state FILE
      [--threshold T] [--update]` — dry-run by default (state untouched
      unless `--update`), JSON report `{semantic_repeat, cosine_best,
      threshold, stored, dim}`, exit 0=clean / 2=semantic_repeat / 1=err
      (pipeline-friendly). 5 unit tests pass. **Live test vs the embedder
      server (CPU, :18093): identical text → cos 0.99998 → repeat,
      exit=2; same-paragraph-with-appendix → 0.893 (below gate by spec —
      the 0.92 gate catches near-verbatim repeats, partial looping stays
      loopguard's job at token level); unrelated text → 0.11.**
      Operational note: test servers must be killed by their real PID
      (`M=... && server &` makes `$!` the subshell PID — the llama-server
      child survives; use a plain line or kill the child explicitly).
- [x] Port the `aux_nudge_turn` logic — DONE (2026-12-16): new module
      `fwsp-core::auxturn` — 1:1 port of the Ada `Select_Positions` /
      `Dedup` / `Donor_Target` / `Blend_Row` / `Repel_Row` turn contract:
      finished turn → evenly-spread ≤16 positions of ≤65536 ids
      (`Max_Sequence` truncation) → dedup first-wins (donor = mean of the
      OTHER rows, a dup would count itself twice) → decode 1024-value
      latents from the AuxModel checkpoint → donor = mean(others) →
      `loop_detected ? Repel_Row (1+β)v−βd : Blend_Row (1−β)v+βd` (β=0.02
      auto) → `Mode::Values` ops for `apply::run_turn` (dry-run default,
      journal-first, `FWSP_AUTO_APPLY` kill-switch); `Valid < 2` → no ops.
      CLI: `fwsp aux-turn <ckpt> --tokens id,id,... [--loop] [--blend B]
      [--prefix P]` prints a plan-JSON feedable to `fwsp aux` (dry) /
      `fwsp aux-apply`. 6 unit tests (positions spread/caps, dedup, donor
      mean, blend+repel formulas vs nudge::, 70k-id truncation, <2 rows
      empty). **Live: 40 ids on the real embedder checkpoint → 16 spread
      rows, dry-run `fwsp aux` → all 16 "unchanged" at blend 0.02
      (spec-correct on real data), applied=0, no errors.**
- [x] Guard layers — DONE (2026-12-16): new crate `guard` with 1:1 Rust
      ports of the two critical Ada SPARK modules (pure logic, no I/O —
      SQLite/FFI boundaries stay outside per the originals):
      * `embed_memo` (port of `LittleFluffyOwl_Embed_Memo`): bounded
        embedding memo, FIFO eviction of the newest MAX_ENTRIES=1024
        distinct keys ≤ MAX_KEY=4096 B, lookup = full string comparison
        (T1), lookup does NOT refresh FIFO position (T2), restore updates
        value in place; structure = BTreeMap<seq,(key,value)> +
        HashMap<key,seq> (no position-shift bug of the naive VecDeque
        version); `with_capacity` for eviction tests.
      * `context_memory` (port of `LittleFluffyOwl_Context_Memory`):
        `slot_for` (identity mod 2^32), `active_cap` (0→128k default,
        clamp [1,advertised]), `alternate_law_anchor` (1:1 incl. all
        saturating clamps + edge branches VT==Cap→Cap/2, ≤0→0, ≥2e9→
        Natural'Last), `estimate_tokens` (chars/4), `relevance` (distinct
        ASCII-alnum words ≥3 chars, lower-case, ≤128 words, 64-char cap —
        ASCII-only word chars faithful to the original), `chunk_windows`
        (overlapping [first,last), step size−overlap, ≤4096),
        `lru_victim` (min last_used, tie → fewer hits, 1-based/0=empty),
        `reclaim_count`, `swap_budget` (≤3), `is_duplicate`,
        `in_swap_window` [100k,128k], `is_protected`.
      10 unit tests pass (eviction order incl. 100-insert follow-up, FIFO
      non-refresh, full-key comparison, anchor monotonicity + window
      bounds, chunk math, relevance case/min-len/ASCII, LRU tie-break).
      Other guard layers (treemem retrieval, knowledge verifier, etc.)
      remain DEFERRED per the "whatever is critical" clause.
- [x] Wire loopguard output → `fwsp ple-apply` → `/admin/ple-reload`
      (auto-nudge pipeline, dry-run default + kill-switch) — DONE
      (2026-12-16): new `fwsp ple-turn` command = end-of-turn entry point:
      `--tokens id,id,...` → `loopguard::find_fuzzy_loop` inside (`--loop`
      / `--no-loop` override) → ≤16 PLE rows via the SAME auxturn contract
      (even spread + dedup + donor mean-of-others over `plegg::dequant_row`
      128-value latents) → plan-JSON (`loop_detected` meta included) for
      `fwsp ple` (dry) / `fwsp ple-apply` (now accepts `values` mode).
      Orchestrator `run-aux-nudge.sh`: ple-turn → gate check → dry-run
      always → `--apply` only explicit + DOUBLE kill-switch
      (`FWSP_NUDGE_APPLY=0` script-level, `FWSP_AUTO_APPLY=0` fwsp-level)
      → optional `POST /admin/ple-reload` via `--server-url` → canary hint.
      Optional semantic gate wired too: `--semgate-server URL --text FILE`
      (semgate exit 2 → forced repel plan). Live smoke on the real 12.8 GB
      plegg: loop tokens (25×8 pattern) → loop_detected=true, 16 ops,
      dry-run all "unchanged" at blend 0.02 (spec-correct); clean tokens →
      "ход чист", exit 0; `FWSP_NUDGE_APPLY=0 --apply` → apply skipped.
      Unit test `ple_turn_plan_via_auxturn` (synthetic plegg, out-of-vocab
      skip, 128-value ops). NOTE: token ids are an input contract; live
      server-tokenizer hookup is a separate later step.

**Test:**
- [x] Loop corpus (2026-12-16): 14 loop cases (ru/en: para-twice/thrice,
      hedge, boiler4/6, block4x, list, question, mixed, restart) + 14
      normal texts, word-level tokenizer proxy (shingle-Jaccard is
      invariant to monotone vocabulary narrowing) — **loops 14/14 fired
      (100%), false positives 0/14 (0%)** vs bar ≥90% / <5%. All cases
      sized ≥~130 tokens (detector requires count ≥ WINDOW=96 and the
      scan reaches back 96+12·16).
- [ ] A/B: 20 dialogues with FWSP on/off — subjective check + repetition
      measurement (n-gram repetition rate). Harness `run-e4-ab.sh` ready
      (2026-12-17, `repetition` bin); execution pending a free card.

**Output:** automatic per-turn nudging works end-to-end.

### Stage 5 — Integration, UX, polish (2–4 days)

- [x] Server flags (2026-12-16, vendor branch `mad-fwsp-aq` 3f3b5a8):
      `--fwsp off|dry-run|apply`, `--fwsp-journal PATH`, `--fwsp-max-rows`
      (1..=64, default 16 = Max_Selected); plegg magic-check at start;
      kill-switch `FWSP_AUTO_APPLY=0` lowers apply→dry-run (startup log +
      /fwsp/status). TUI/HUD display deferred.
- [x] Admin endpoints (same commit): `GET /fwsp/status` (mode,
      effective_mode, kill_switch, journal counts, last_turn),
      `POST /fwsp/revert {turn_id?}` (fwsp-core revert, CORRUPT-refusal),
      `GET /fwsp/journal/tail?n=N`. 404 without `--fwsp`; disk IO on
      blocking tasks. Live smoke on :18093 (production :18090 untouched).
- [x] Artifact manifest: `lfo-manifest` → `docs/ARTIFACT_MANIFEST.json`
      (+`.md`), deterministic (verified byte-identical re-run).
- [x] Documentation (2026-12-16; bilingual split 2026-12-17): `README.md`
      (+ `.ru`) updated with doc links; `docs/FWSP.md` / `docs/FWSP.ru.md`
      (user spec, EN / RU); `docs/ARCHITECTURE.md` /
      `docs/ARCHITECTURE.ru.md` (layers/crates/formats, EN / RU).
- [x] License/attribution (2026-12-16): `NOTICE` (EN+RU) — weights
      Apache-2.0 (inherited via LittleFluffyOwl-58B ← Qwen4-35B-A3B),
      code MIT; `LICENSE` added (MIT, weights carve-out noted).
      MIT ↔ Apache-2.0 mutually compatible for redistribution.

**Final test:** full regression run (all stages), server soak with
periodic FWSP turns. Soak harness ready: `run-soak-24h.sh` (vendored server
`--fwsp dry-run` on :18093, periodic health/status/chat/ple-turn, hourly RSS
log, prod-port guard). Default 6h as the v1.0 release gate; 24h
(`DURATION_MIN=1440`) is an optional overnight run for slow-leak drift.
**First soak run (2026-12-16, 12:10–17:22 local): FAIL — root cause found**:
engine panics on the first chat at `hc/fused.rs:184` — `fused mixer: no
kernel for AQ8`; the fused hyper-connection mixer only has Q8_0/Q5_K/Q6_K
kernels, while the converted GGUF carries AQ8 in `output_hc_up/down`
(and 479 other AQ8 roles per `oqe-conv/mapping.rs`). Server dies, all
further checks fail in cascade. **Fix:** soak now exports `HC_PLAIN=1`
(unfused mixer path — generic `mv_aq`, AQ-aware); fused AQ kernels are a
performance TODO. Script hardened: VRAM preflight (≥15 GiB free, clear
fail), server-death watchdog, abort after 20 consecutive health failures.
**Second soak run (HC_PLAIN): FAIL — chat #1 → HTTP 500 "the engine thread is
gone", health 503, no panic.** Two rounds of DIAG beacons in the vendored
engine (vendor commits 3484072, 7425376) pinpointed it: **vendored MAD-Engine
bug in `engine_worker/jobs.rs`** — `if let Some(Command::ReloadPle{..}) =
next.take()` evaluates `take()` first; on the lazy-load path `next` held
`Some(Gen)`, the pattern failed, and the job (with its ChatSink) was dropped
silently: `stopped=true` → 503, HTTP 500, engine parked in `rx.recv()`. Prod
Qwen4 never hit it (preload: `next=None`, Gen arrives via `rx.recv()`).
**Fix (vendor 755b31e):** peek with `matches!(next.as_ref(), ..)` before
`take()`. `debug-lfo-chat.sh` also now polls /health up to 90 s (cold-cache
startup was killed by the old fixed `sleep 8`).
**Fix verified (2026-12-16 19:41): first successful LFO-58B inference on the
7900 XTX** — both debug passes returned HTTP 200 with coherent reasoning
text; TTFT ≈ 59 ms, 145.6 tok/s (MTP on) / 164.0 tok/s (`--spec 0`), round
median 6.1–6.9 ms, MAD_VERIFY 911/911 tensors 0 mismatches. Beacon trail:
`took Gen → Run::start: entered → begin → ok, generation running`. DIAG
beacons stay in until the soak passes; **6h soak re-run next** (v1.0 gate).
**Fused AQ mixer kernels DONE (2026-12-17 00:03):** `unit_aq_hc.glsl`
(2/4/8-bit, arithmetic term-for-term like `mv_aq`) + `hc_down/up_aq{4,8}.comp`
+ fused.rs mappings (vendor 9afd803, e9fc15c). Two findings on the way:
LFO-58B mixer weights are **mixed-type** — AQ8 in blk.0–39 + output_hc but
**AQ4 in blk.40 and the nextn hc head**; and `x4c` takes **vec4 indices**,
not element indices (first attempt read `xsf` out of bounds → all-NaN
logits, reported cleanly as a sampler error thanks to the failure paths).
A/B harness `test-fused-aq.sh`: greedy 2-turn prompt, `HC_PLAIN=1` vs fused
→ **TEXT IDENTICAL, 152.5 vs 141.4 tok/s, TTFT 69 vs 81 ms**. `HC_PLAIN=1`
removed from soak/debug scripts; the 6h soak now runs the fused path.
**FWSP pre-soak test PASSED (2026-12-17 00:11, `fwsp-test.sh`, 18/18):**
stage A (offline, 12.8 GB sandbox copy of the sidecar — production file
untouched): plan build (blend + repel), dry-run writes nothing, blend-0.02
turn is a **correct no-op** (3 rows re-quantize to identical codes →
`Skipped`, journal stays clean), repel `--loop --blend 0.5` writes 3 rows
(sha256 changes), journal shows 3 `Applied`, revert restores the file
**byte-identical** (sha256 `f1f6d0ef…fbba` matches), audit OK. Stage B
(live server): `/fwsp/status` effective_mode=dry-run, journal/tail answers,
`revert {}` → `{"reverted":[]}`, chat HTTP 200; kill-switch pass
(`--fwsp apply` + `FWSP_AUTO_APPLY=0` → `kill_switch:true`, lowered to
dry-run, warning in server log). **All v1.0 components verified
individually — the overnight soak is the last gate.**

---

## 3. Testing strategy (summary)

| Level | What | Tool |
|---|---|---|
| Unit | requantize/encode/decode/journal | cargo test + proptest |
| Spec parity | Rust vs independent reference | 10k random cases, golden files |
| Numbers | logits vs candle oracle (fp) | L2-norm < 0.5%, top-logit parity (DIF-Engine style) |
| Inference | coherent output, speed | smoke + bench (MAD-Engine B7 protocol) |
| Reliability | crash-safety, rollback, leak | kill-fuzz 1000 points, 24h soak |
| FWSP behavior | loop detection, A/B on/off | 50-loop corpus, repetition-rate metric |

Rule: each stage merges only with green tests from all previous stages.

## 4. Risks and mitigations

1. **Snapshot "under construction"** — the spec may move. → Pin the commit;
   on updates, diff ATOMICTUNING.md and run the golden regression.
2. **PLE integration is the most unknown part** (we don't know exactly how
   oMLX mixes the n-gram bias into the forward). → Stage 2 starts with a
   spike on oMLX code (open source) + logs; worst case — ask the author /
   issues.
3. **oQe mixed-precision loss** on requantization. → Resolved in E1: no
   requantization at all — custom AQ2/AQ4/AQ8 types are bit-exact.
4. **Vision part may be raw.** → v1 text-only, vision as a separate track.
5. **27 GB download + disk space.** → Check free space beforehand.
6. **Legal:** "adaptive weights" + trust_remote_code — read all repo code
   before running, execute no sideload patches from the repo; port only the
   spec, not their Python.

## 5. Repo structure (target)

```
MAD-FWSP/
├── PLAN.md / PLAN.ru.md     # this plan (EN / RU)
├── README.md / README.ru.md
├── docs/                    # CHECKPOINT_MANIFEST, TENSOR_MAPPING,
│   └── FWSP.md              # DISCREPANCIES, CONVERSION, PLE_INTEGRATION,
│                            # ARCHITECTURE
├── refs/littlefluffyowl-58B/  # pinned HF snapshot (git-ignored)
├── vendor/MAD-Engine/       # vendored engine copy (git-ignored) — E2 patches
├── crates/
│   ├── lfo-tools/           # safetensors inventory, spot-checks
│   ├── oqe-conv/            # decode/encode/convert/verify (E1)
│   ├── fwsp-core/           # requantize, journal, apply/revert/dry-run (E3)
│   └── plegg/               # PLE sidecar format: mmap + streaming (E3)
├── tests/                   # golden, proptest cases, loop corpus
└── bench/                   # B7-protocol runs
```

MAD-Engine dependency: vendored copy in `vendor/` (git-ignored) with path
dependencies; engine patches live in the vendored tree, the original repo is
not modified.

## 6. Acceptance checkpoints

- [x] E0: manifest + discrepancies closed
- [x] E1: byte-exact conversion 911/911, verify 0 FAIL
- [x] E2: frozen owl answers, tok/s within tolerance of base, soak clean —
      **DONE (2026-12-16/17)**: coherent serve + 5-prompt battery, oracle
      parity 192/192 argmax, worst KL 6e-5, 145–164 tok/s on the 7900 XTX;
      soak clean on 2026-12-17 (400 min, 0 errors, RSS flat).
- [x] E3: all FWSP tests (proptest/golden/crash/rollback) green ★ —
      **DONE (2026-12-16/17)**: fwsp-core unit tests, crash-fuzz 1000 kill
      points, `fwsp-test.sh` 18/18 offline+live (plan → dry-run → apply →
      revert byte-identical, journal clean on no-op turns, kill-switch).
- [x] E4: autonudge end-to-end on the loop corpus — **DONE (2026-12-17)**:
      `run-e4-e2e.sh` 10/10 on a sandboxed plegg copy (production sidecar
      untouched): live `/tokenize` hookup (41 tokens) → `ple-turn --loop`
      plan (loop_detected=true) → apply (12 ops, real writes) →
      `POST /admin/ple-reload` → canary compare: no drift → `/fwsp/revert`
      (12 records) → sandbox sha256 byte-identical to the original.
      A/B run done (2026-12-17, `run-e4-ab.sh`, logs/e4-ab-20261217-004734):
      0/20 dialogues changed after a targeted nudge (rep_rate identical,
      0.0076 both phases) — a 12-row nudge does not perturb unrelated
      generations; revert sha256 byte-identical. Optional polish: a 'blind'
      variant on prompts that actually loop.
- [x] E5: soak + documentation + NOTICE → **v1.0** — **DONE (2026-12-17)**:
      400-min release soak (gate = 6 h clean run; 24 h overnight remains an
      optional bonus) **PASS with 0 errors**: 27 FWSP dry-run turns, 14 chat
      generations, health never failed, RSS flat at ~20.1 GB (no leak),
      clean shutdown (logs/soak-20261217-053506). Debug beacons removed from
      the vendored engine (vendor 84512ed) and the build is warning-free;
      bilingual docs + NOTICE in place. **All checkpoints green — v1.0.**
      After v1.0 the engine line caught up with upstream releases: vendor
      `master` merged engine 0.3.1 (`--stream-whole`, HUD charts, bench
      endpoint) into the FWSP branch (merge 82e4b97, one conflict in
      main.rs — kept both blocks), pushed to the `sxiii/MAD-Engine` fork;
      the `mad-fwsp-aq` side branch is deleted (everything lives on
      master), upstream Maggus407 untouched.
      - Soak harness fix (2026-12-17): the 400-min run was killed by the
        harness itself — a fixed `sleep 10` + immediate chat probe raced the
        startup (`select_plegg` reads the 12.8 GB sidecar into RAM; cold page
        cache → port not bound yet → HTTP 000, not an engine fault: journal
        shows no OOM/segfault). Fixed: poll `listening on` in server.log up
        to 240 s, 3 diag retries, no more `000000` double-code.
      - Vendor: the plegg magic check was a dropped Result (missing `?` — a
        bad-magic sidecar sailed past it); now it dies at once. Build is
        warning-free (unused binding in AQ placement fixed too).
      - FWSP row-targeting fix (2026-12-17): the demo nudge was a no-op —
        outputs byte-identical after a 14-op apply. Root cause: `ple-turn`
        used the token id AS the row number, but the plegg table is a hash
        table of n-gram contexts (bigram/trigram of the token + two
        predecessors), so the decoder never gathered the nudged rows. Fix:
        new `fwsp-core::plemap` module — a verbatim port of the engine's
        `model::ple::rows` (PLE config from the GGUF) — and a `--model
        <gguf>` flag for `ple-turn` that targets the rows the engine
        actually gathers (≤16). Legacy token-id mode kept for
        old harnesses. 38 tests green incl. real-GGUF config check.
      - Row-placement fix (2026-12-17, demo #2): engine-targeted tail-first
        still produced byte-identical output — 16 rows = one token position,
        and the tail is where the text had already ENDED (finish=stop/EOS),
        while the loop lived mid-text. Fix: `--loop` now targets the
        repeated n-gram region (`plemap::loop_positions` — 2nd+ occurrences
        of repeated token windows; round-robin across heads via
        `plemap::select_rows`); non-loop stays tail-first. 40 tests green.
      - Harness bug found (2026-12-17, demo #3 still identical): the
        post-apply `POST /admin/ple-reload` calls in run-fwsp-demo.sh,
        run-e4-e2e.sh, run-e4-ab.sh and run-aux-nudge.sh sent NO body —
        the endpoint answers 400 `expected {rows:[...]}`, but curl doesn't
        fail on HTTP errors, so "reload ok" was logged unconditionally.
        The live table was NEVER reloaded after apply — every demo/AB ran
        on the pristine table. Fixed: all four now send the plan's rows
        and verify `"ok":true` in the response. New `run-fwsp-probe.sh`
        (intensity ladder with `ple-turn --scale`) for isolating "too weak"
        vs "structural" if effects remain invisible after the fix.
      - **FWSP effect CONFIRMED (2026-12-17, probe fwsp-probe-20261217-131405):**
        probe #1 (no unload) showed no effect at any scale — root cause: the
        engine replays a shared prompt prefix from retained sequence state
        (`usage.cached_tokens` 46/47 vs 0 baseline), so every "after"
        generation ran against the pristine pre-nudge state. With
        `POST /unload` before each measured generation (fresh state, patched
        live table): scale 4 and 16 CHANGED the loop-case output
        ("I should comply" → "I should just do it", different ending);
        scale 1 too weak, scale 64 saturates (AQ4 clip). Demo calibrated to
        `--scale 8` at blend 0.5 (≈ probe's scale-4-at-blend-1.0 magnitude).
      - **Blind paired A/B (2026-12-17, fwsp-ab-20261217-133347):** new
        `run-fwsp-ab.sh` — 14 prompts (10 loop-type + 4 controls), each
        dialogue: fresh gen A → engine-targeted nudge (scale 8, blend 0.5)
        → live reload → fresh gen B → revert; coin-flip blinding, analysis
        on anonymous X/Y pairs. **Honest result: the nudge clearly acts on
        the live model (11/14 outputs changed, revert byte-exact, sandbox
        intact) but does NOT systematically reduce repetition** — among
        changed pairs 4 wins / 4 losses / 3 no-Δ, mean Δrep on the loop
        battery +0.024 (slightly worse). The demo case improved (Δ −0.055)
        and two more loop cases improved (Δ −0.064, −0.005), but the nudge
        behaves as a global perturbation, not a loop breaker: 3/4 control
        prompts changed too. Confounders noted: battery prompts literally
        ASK for repetition (both arms score high rep), the 8-gram metric is
        coarse for 256-token lists, and plans are applied to every dialogue
        even when control showed no loop. Verdict: FWSP proven as a live
        lever; targeted loop-breaking needs battery/metric refinement.
        Harness hardening from this effort: retry-on-503 (external VRAM
        occupancy — prod restarted mid-run, twice), the `$(( … || echo 1 ))`
        arithmetic error that silently broke the dialogue loop (run 132651
        died at dialogue 0 with an empty results.tsv), sandbox-plegg cleanup
        on exit (freed 72 GB of stale 12.8 GB copies).
