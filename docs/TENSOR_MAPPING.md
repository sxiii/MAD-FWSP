# TENSOR_MAPPING — LFO-58B (HF/safetensors) → MAD-Engine (GGUF `qwen4exp`)

Составлено 2026-12-16 по реальным данным:
- **Источник:** `albertstarfield/LittleFluffyOwl-58B` @ `d952141` (3260 тензоров)
- **Цель:** имена/форматы из `~/ai-models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS`
  (912 уникальных тензоров) + `MAD-Engine/crates/model/src/load.rs`

## Конвенции (важно!)

1. **GGUF `dims[0]` — внутреннее измерение** (длина строки в памяти),
   т.е. порядок **обратный** HF (`[out, in]` HF ↔ `[in, out]` GGUF).
   Почти все матрицы требуют **транспонирования** при конверсии.
2. LFO quant-тензор = тройка `.weight` (U32 packed) + `.scales` + `.biases` (BF16).
  GGUF-аналог — один тензор одного типа. **План: affine-типы в MAD-Engine**
   (AQ2/AQ4/AQ8), тогда weight/scales/biases пакуются 1:1 без потерь.
3. Карта кванта LFO: experts **2/64**, MTP switch **4/64**, shared **8/128**,
   full-attn **8/64**, GDN in/out — по override/defaults config, n-gram **4/32**,
   embed/lm_head **4/64**.

## Тронк: `layers.{0..39}` → `blk.{0..39}`

Паттерн слоёв совпадает (30 GDN + 10 full-attn, каждый 4-й).

### MoE / FFN
| LFO (HF) | GGUF | Заметки |
|---|---|---|
| `mlp.switch_mlp.gate_proj` [256,512,128w] | `ffn_gate_exps` [2048,512,256] | transpose + 2-bit unpack→AQ2 |
| `mlp.switch_mlp.up_proj` | `ffn_up_exps` | то же |
| `mlp.switch_mlp.down_proj` [256,2048,32w] | `ffn_down_exps` [512,2048,256] | transpose |
| `mlp.shared_expert.{gate,up,down}_proj` | `ffn_{gate,up,down}_shexp` | transpose |
| `mlp.shared_expert_gate` [1,512w] | `ffn_gate_inp_shexp` [2048] | squeeze |
| `mlp.gate` BF16 [256,2048] | `ffn_gate_inp` [2048,256] F32 | transpose + BF16→F32 |

### GDN (linear_attention) — 30 слоёв
| LFO | GGUF | Заметки |
|---|---|---|
| `linear_attn.in_proj_qkv` [8192,512w] | `attn_qkv_gate` [2048,12288] | **fusion**: qkv+a+b+z? Проверить: 12288 vs 8192+32+32+4096=12352 ⚠️ открыть вопрос |
| `linear_attn.in_proj_a` + `in_proj_b` [32,512w] ×2 | `ssm_beta_alpha` [2048,64] | fusion a+b (64 = 2×32) |
| `linear_attn.in_proj_z` [4096,512w] | `attn_qkv_gate` (часть) | ⚠️ см. выше |
| `linear_attn.A_log` BF16 [32] | `ssm_a` [32] F32 | |
| `linear_attn.conv1d.weight` [8192,4,1] | `ssm_conv1d` [4,8192] F32 | transpose/squeeze |
| `linear_attn.dt_bias` | `ssm_dt.bias` | |
| `linear_attn.norm` [128] | `ssm_norm` [128] | |
| `linear_attn.out_proj` [2048,1024w] | `ssm_out` [4096,2048] | transpose (4096 in × 2048 out) |

### Full attention — 10 слоёв (3,7,…,39)
| LFO | GGUF | Заметки |
|---|---|---|
| `self_attn.q_proj` [8192,512w] | `attn_q` [2048,8192] | transpose |
| `self_attn.k_proj` / `v_proj` [512,512w] | `attn_k` / `attn_v` [2048,512] | transpose |
| `self_attn.o_proj` [2048,1024w] | `attn_output` [4096,2048] | transpose |
| `self_attn.q_norm` / `k_norm` [256] | `attn_q_norm` / `attn_k_norm` | |
| `self_attn.indexer.index_qk_proj` [640,512w] | `indexer.q_proj` [2048,512] + `indexer.k_proj` [2048,128] | **de-fusion по строкам**: 640 = 512(q) + 128(k); порядок slices уточнить по коду |
| `indexer.q_layernorm` / `k_layernorm` [128] | `indexer.q_norm` / `k_norm` | |

### Hyper-connections (каждый слой ×2: attn/ffn)
| LFO | GGUF | Заметки |
|---|---|---|
| `*_hyper_connection.input_mix_weight_up` [8192,64w] | `hc_{attn,ffn}_up` [256,8192] | transpose (64w×4b = 256) |
| `*_hyper_connection.input_mix_weight_down` [256,2048w] **+** `block_inject_weight` [4,2048w] | `hc_{attn,ffn}_down_inject` [8192,**260**] | **fusion по колонкам: 260 = 256 + 4** (block_inject как 4 доп. колонки) |
| `*_hyper_connection.hc_norm` [8192] | `hc_{attn,ffn}_norm` [8192] | |

### PLE (только layer 1)
| LFO | GGUF | Заметки |
|---|---|---|
| `ple.key_proj` [8192,512w] | `ple_key.weight` | transpose |
| `ple.value_proj` [2048,512w] | `ple_value.weight` | transpose |
| `ple.norm_{key,query,conv}` [8192] | `ple_norm_{key,query,conv}` | |
| `ple.conv1d.weight` [8192,4,1] | `ple_conv1d.weight` | |
| `ple.ple_embedding.ngram_embedding.shards.{0..127}` | `per_layer_token_embd.weight` [128, 160M] | **СЕКРЕТ-САЙКАР**: см. ниже |
| `ple.ple_embedding.{layer_multipliers, ngram_heads_offsets, ngram_heads_vocab_sizes, weight_scale}` | (в KVs / sidecar-meta) | перенести в GGUF KV или meta sidecar |

## N-gram таблица — ключевое решение

| | База Qwen4 (GGUF) | LFO-58B |
|---|---|---|
| Тензор | `per_layer_token_embd.weight` [128, 160 003 584] | 16 лог. голов × 8 шардов × [1 250 028, 16w] |
| Всего значений | 20.48B | 20.48B (**то же**) |
| Формат | IQ4_NL (72 B/строка, 10.73 GiB) или BF16 | affine 4-bit, 80 B/строка (12.84 GB) |
| Загрузка | sidecar: `AMD_ENGINE_NGRAM` / `replace_tensor_file` | те же safetensors-шарды |

**Решение:** не конвертировать в IQ4_NL (кодовая книга не совместима с affine,
плюс ломает FWSP-формулы). Вместо этого: **расширить sidecar-путь MAD-Engine
новым типом AQ4** (наши 80-байтные строки pwrite-совместимы — идеальная база
для FWSP). Конвертер переупаковывает 16×8 голов в [128, rows] логистику
(пересчёт `ngram_heads_offsets/vocab_sizes` — hash-lookup останется нашим).

## MTP: `mtp.*` → `blk.40.nextn.*` + `blk.40.*`

| LFO | GGUF | Заметки |
|---|---|---|
| `mtp.fc_embedding` + `mtp.fc_hidden` [2048,256w] ×2 | `blk.40.nextn.eh_proj` [4096,2048] | fusion; порядок/транспоз уточнить по `MAD draft.rs` ⚠️ |
| `mtp.hyper_connection_mixer.input_mix_weight_{up,down}` | `blk.40.nextn.hc_head_{up,down}` | ⚠️ детали по draft.rs |
| — | `blk.40.nextn.{enorm,hnorm,hc_head_norm}` | ⚠️ искать источники (hc_norm mtp? нет в LFO list?) |
| `mtp.layers.0.*` (attn/mlp/hc/indexer) | `blk.40.{attn_*,ffn_*,hc_*,indexer.*}` | те же правила, что тронк; switch_mlp = 4/64 |

## Прочее

| LFO | Цель |
|---|---|
| `language_model.model.embed_tokens` [248320,512w] | `token_embd.weight` |
| `language_model.lm_head` [248320,512w] | `output.weight` |
| `language_model.model.hyper_connection_mixer.*` | `output_hc_{up,down,norm}` |
| `vision_tower.*` (bf16, 0.89 GB) | `mmproj-BF16.gguf` (отдельный файл) — v2, не v1 |

## Открытые вопросы — ЗАКРЫТЫ 2026-12-16 по коду MAD-Engine

1. ✅ `attn_qkv_gate` (engine/gdn.rs:3): `qkvz = q 2048 | k 2048 | v 4096 | z 4096`
   → fusion `concat(in_proj_qkv [8192], in_proj_z [4096])` по строкам.
   `ssm_beta_alpha` (64) = `concat(in_proj_a [32], in_proj_b [32])`.
2. ✅ `index_qk_proj` [640, …]: q = строки 0..512 (`indexer.q_proj` [2048,512]),
   k = строки 512..640 (`indexer.k_proj` [2048,128]) — по attn.rs:200-239.
3. ✅ MTP: `nextn.enorm` ← `mtp.pre_fc_norm_embedding` (+`pre_fc_norm_hidden`);
   `eh_proj` [4096, 2048] = fusion `fc_embedding` + `fc_hidden` по выходу
   (4096 = 2×2048, порядок emb|hidden — верифицировать численно при загрузке);
   `nextn.hc_head_norm` ← `mtp.hyper_connection_mixer.hc_norm`;
   `nextn.hnorm` ← предположительно trunk `hyper_connection_mixer.hc_norm`
   (⚠️ единственная догадка — численная верификация при загрузке).
4. ✅ Experts: GGUF dims = `[k, n, e]` (dims[0]=k внутреннее) ↔ LFO
   `[e, n, k_words]` — ре порядок осей + распаковка k.
5. AQ2/AQ4/AQ8: новый GgmlType + dequant в `crates/quant`; repack-стратегия
   (прямые Vulkan-кернелы vs dequant-to-f16-tiles при загрузке) — решение E2.

## Итоговая сводка покрытия

- Отображено механически: ~870 из 912 целевых тензоров
- Требуют fusion/de-fusion (реализуемо, порядок ясен): ~35
- Отложено (vision/mmproj): ~7
- Открытые вопросы: 5 (все — по коду MAD-Engine, не блокируют формат)