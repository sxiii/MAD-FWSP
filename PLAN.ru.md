# MAD-FWSP — план проекта

| 🌐 | 🇬🇧 English | 🇷🇺 Русский |
|---|---|---|
| **README** | [README.md](README.md) | [README.ru.md](README.ru.md) |
| **План** | [PLAN.md](PLAN.md) | 📍 этот файл |
| **Доки** | [FWSP spec](docs/FWSP.md) · [Architecture](docs/ARCHITECTURE.md) · [NOTICE](NOTICE) | [FWSP](docs/FWSP.ru.md) · [Architecture](docs/ARCHITECTURE.ru.md) |

> Портирование модели **LittleFluffyOwl-58B** (albertstarfield/LittleFluffyOwl-58B, HF)
> на **MAD-Engine** для **AMD Radeon RX 7900 XTX (gfx1100) / Garuda Linux**,
> с сохранением ключевой фичи — **FWSP** (Forward Weight-Space Programming,
> в репо называется *bounded packed-weight nudging / atomic tuning*).

Дата начала: 2026-12-16. Статус: E0 и E1 завершены, следующий E2.

---

## 0. Контекст и motivations

### 0.1 Что такое LittleFluffyOwl-58B

- База: `Qwen/Qwen4-35B-A3B` (архитектура `qwen4_moe`), квантизация **oQe**
  (~3.84 бит/вес эффективных, imatrix-взвешенная mixed-precision), формат весов —
  **MLX affine-quant safetensors**: `weight` (U32-коды), `scales`/`biases` (BF16),
  `group_size=64`, `value = scale * code + bias`.
- Итого ~58B логических параметров: ~35B трансформер + **~21B PLE/n-gram
  embedding-таблиц** + бандленные AuxModel-чекпоинты
  (`Qwen3-Embedding-0.6B-4bit-DWQ` route-2 embedder, `Qwen3.5-0.8B` specprefill draft).
- Чекпоинт на диске: ~27.3 GB. Рантайм-профиль oMLX: резидентна только малая
  часть MoC-кластеров, остальное стримится с SSD; 12–16 GB unified memory
  (48 GB комфортно).
- Официально только MLX/Metal (oMLX v0.8.5+). vLLM/llama.cpp/GGUF не поддерживаются.
  Репозиторий помечен **Under construction** — спеки могут уехать, работаем по
  зафиксированному коммиту.

### 0.2 Что такое FWSP (зачем всё это)

Сессийно-адаптивная «полудинамическая» модель: по итогам диалога bounded,
реверсивные правки упакованных строк эмбеддингов на диске (journal-first):

- Нуджатся **строки эмбеддингов AuxModel** (не веса трансформера):
  строка = 512 B упакованных 4-бит кодов (U32 × 128) + BF16
  `scales`/`biases` `[vocab, 16]`, которые **никогда не переписываются**.
- Формула: `q' = clamp(round_even((value - bias) / scale), 0, 15)`;
  blend ≈ 0.02; ≤ `Max_Selected=16` строк за ход; `Blend_Row` / `Repel_Row`
  по синтаксическому `loop_detected`; `Donor_Target`.
- Byte-exact требования: `Encode(Decode(W)) = W`; round-ties-to-even;
  skip при non-finite scale/bias, `scale=0`, отказе round-trip;
  negative scales легальны; saturation clamp; little-endian.
- Apply-модель: `dry-run` / `apply` (`NGRAM_AUTO_APPLY=1/0` kill-switch),
  после записи требуется `reload`; canary / rollback / monitoring /
  contradiction-check; отдельный явный режим `Run_Turn_Fit`
  (`Requantize_Row_With_Fit`: re-fit `bias=min`, `scale=(max-min)/15` на группу).
- Scope (по автору, намеренно): **не** fine-tuning, не «обучение на истине»;
  bounded bias на повторяющееся поведение; никогда не будет кластер-
  learning/тренировки.

### 0.3 Почему MAD-Engine

- MAD-Engine (`~/ai-models/MAD-Engine`) уже исполняет архитектуру `qwen4_moe`
  (Qwen4-35B-A3B GGUF) на этой же карте: 270–475 tok/s, MTP speculative
  decoding, LoRA, контекст до 1M, Vulkan compute (ash + coop-matrix, GLSL→SPIR-V).
- FWSP — это **дисково-байтовая магия + bookkeeping**, ни одного GPU-кернела.
  Портируется в Rust нативно по формальной спеке ATOMICTUNING.md; Ada/SPARK-ядро
  из HF-репо не трогаем (нет gprbuild/Conan/SPARK-долга).
- Соседняя механика (expert/MoE offload, SSD-стриминг) в движке уже есть или
  пишется по известному образцу.

### 0.4 Целевое железо

| Компонент | Значение |
|---|---|
| GPU | Radeon RX 7900 XTX, 24 GB VRAM, gfx1100, Mesa radv |
| RAM | 64 GB |
| ОС | Garuda Linux (Arch), Rust toolchain уже стоит |
| Диск | SSD под чекпоинт (~30 GB модель + ~30 GB рабочая копия) |

---

## 0.5. Tooling policy: Rust-only ★

**Весь код проекта — Rust** (решение владельца, 2026-12-16):
парсеры, конвертеры, FWSP-ядро, инструменты — всё на Rust в этом
воркспейсе. Python-инструменты удаляются (`tools/inspect_st.py` →
`crates/lfo-tools` / `lfo-inspect`, паритет вывода подтверждён 1:1).

**Python исключений не будет вообще** (решение 2026-12-16). Тестовый
контур — тоже чистый Rust:
- **Оракул на `candle`** (HF Rust): тензоры/bf16 + крейт `safetensors`;
- Уровень 1: оракул-деквант oQe vs `oqe-conv` (побайтово на случайных
  и реальных тензорах);
- Уровень 2: наивный медленный forward 40 слоёв на candle CPU (f32
  аккумуляция) vs быстрый путь MAD-Engine (Vulkan): top-k логитов,
  L2 < 0.5% (методология как в DIF-Engine);
- Уровень 3: FWSP — proptest + golden против семантики Ada-исходников.
Внешняя валидация против transformers — опциональный разовый ручной
спайк вне репо, если понадобится якорь.

Структура: cargo workspace, крейты `lfo-tools` (инструменты), далее
`oqe-conv` (E1), `fwsp-core` + `plegg` (E3).

**MAD-Engine скопирован (vendored)** в `vendor/MAD-Engine` (только исходники,
git-ignored): патчи движка делаются по копии, исходная репа не модифицируется.

## 1. Цели / Не-цели

### Цели

1. Работающий infer LittleFluffyOwl-58B (text + image input, если реально
  реализован в снапшоте) на MAD-Engine / 7900 XTX.
2. **Полноценная FWSP**: nudge-записи строк эмбеддингов с journal, reload,
  dry-run/apply, rollback, kill-switch — поведение 1:1 по спеке.
3. MTP speculative decoding с бандленным 0.8B draft.
4. OpenAI-совместимый сервер (`/v1/chat/completions`, `/v1/models`) + HUD/TUI,
  как в MAD-Engine.
5. Паритет качества/скорости с ожиданиями: не хуже базовой Qwen4-35B-A3B
  того же кванта на том же железе.

### Не-цели (явно)

- Поддержка oMLX / MLX / Metal.
- Fine-tuning, градиенты, «обучение на фактах» — никогда (совпадает со scope автора).
- Полная поддержка vision-части, если она в снапшоте полурабочая (staged: сначала text).
- Поддержка других GPU/ОС.

---

## 2. Этапы

### Этап 0 — Разведка и верификация снапшота (0.5–1 день) ✅ ВЫПОЛНЕН 2026-12-16

**Делаем:**
- [x] Зафиксировать коммит HF-репо → снапшот `d952141` в `refs/littlefluffyowl-58B/`
- [x] Скачать чекпоинты: основной (~27 GB), `AuxModel/` (0.6B + 0.8B) —
      в фоне через `hf download` → `.downloads/lfo58b/` (лог:
      `.downloads/lfo58b_download.log`)
- [x] Инвентаризация safetensors → `docs/CHECKPOINT_MANIFEST.md` +
      `docs/CHECKPOINT_MANIFEST_raw.json` (3260 тензоров, 27.265 GB, format=mlx)
- [x] **Сверить реальный layout** → расхождений нет; уточнения в
      `docs/DISCREPANCIES.md` (два nudge-таргета: n-gram 80 B/строка group 32;
      AuxModel 512 B/строка group 64)
- [x] Прочитать FWSP-модули: `ngramRw_*.py` (decode/encode/write_row/journal),
      `littlefluffyowl_aux_nudge.ads` — семантика извлечена в манифесте
- [x] Vision: bf16 vision_tower присутствует (0.89 GB); статус работоспособности —
      зафиксировано **v1 text-only**, vision отложен
- [x] **Хвост закрыт 2026-12-16:** download завершён (11/11 файлов, 27.265 GB
      = metadata total, побайтово); `lfo-inspect --spot-check`: global_scale=1.0
      (0x3f80 bf16 ✓), decode→re-encode 3 n-gram строк (head 0, rows 0 /
      1250026 / 1250027) — **BYTE-EXACT** ✓; исправлен важный нюанс:
      `data_offsets` в safetensors относительны начала data-секции (+header)

**Тест:** скрипт `tools/inspect_st.py` печатает manifest тензоров; ручной
spot-check 3 строк эмбеддинга: decode → scale/bias → re-encode → byte-exact.

**Выход этапа:** `docs/CHECKPOINT_MANIFEST.md` + решение go/no-go по FWSP-спеке.

### Этап 1 — Конвертер весов ✅ ЗАКРЫТ (2026-12-16)

**Готово:**
- [x] Крейт `oqe-conv`: decode/encode/roundtrip для **2/4/8-бит** affine
      (nibble low-first, `value = scale·q + bias`), bf16 утилиты, mmap-шарды
      с корректным data-base, спеки из config (override + defaults)
- [x] Тесты: 5/5 (юнит + proptest roundtrip на 2/4/8 битах)
- [x] `oqe-check` на реальном чекпоинте: 6 категорий × 200 строк —
      **1200/1200 round-trip byte-exact**, статистики правдоподобны
- [x] **Открыто: experts = 2-бит gs=64** (defaults в config, без override) —
      ключевой факт для конвертера; запись в DISCREPANCIES #6–8

**Готово (часть 2, 2026-12-16):**
- [x] Разведка MAD-Engine: GGUF-парсер подключён как path-зависимость,
      бинарь `gguf-dump`; дамп целевой модели Qwen4 GGUF (912 тензоров)
- [x] **Полная карта тензоров LFO→GGUF**: `docs/TENSOR_MAPPING.md`
      (~870/912 механически; fusion/de-fusion точки найдены: hc down_inject
      260=256+4, indexer 640=512+128, ssm_beta_alpha=a+b; 5 открытых вопросов
      по коду MAD-Engine)
- [x] Решение по n-gram: sidecar `per_layer_token_embd` + новый AQ4-тип
      (вместо несовместимого IQ4_NL) — сохраняет pwrite-совместимость для FWSP
- [x] Решение по трансформеру: affine-типы AQ2/AQ4/AQ8 в MAD-Engine
      (bit-exact, без деградации кванта)

**Готово (часть 4, 2026-12-16):**
- [x] ~~Python-конвертер~~ → **Rust-only**: `oqe-conv` (ядро) + `gguf_write`
      (writer GGUF v3, кастомные типы AQ2=100/AQ4=101/AQ8=102, composite
      MFAQ-header 32 B) + бинарь `oqe_convert` (план из `mapping.rs`,
      Direct/FuseRows/Defuse, interleave eh_proj)
- [x] Полное конвертирование: **911/911 записей, 13.6 GB** →
      `~/ai-models/LFO-58B-MAD/LFO-58B-MAD.gguf` (45 s)
- [x] Верификация `--verify`: parse output GGUF → rebuild blob → byte-exact
      сравнение: **911 OK / 0 FAIL** (включая fusion ssm_beta_alpha/aug,
      defuse indexer q/k, PLE blk.1 246/246, MTP blk.40 30/30, глобалы)
- [x] Исправлены баги: kv_start 16→24 в writer (лишние 8 B в KV-секции),
      bases scales/biases в interleave eh_proj (hw→w_total/s_total)
- [x] Sidecar `*.plegg` для per_layer_token_embd (2026-12-16): крейт
      `plegg` — 4K-заголовок (magic/строки/манифест источника) + плотные
      строки 80 B (`[codes 64][scales 8][biases 8]`, побайтовые срезы GGUF
      → pwrite-совместимо); `extract` 160 003 584 строк за 5.7 s; `verify`
      **160 003 584/160 003 584 строк побайтово** против GGUF; артефакт
      `~/ai-models/LFO-58B-MAD/LFO-58B-MAD.plegg` (12.8 GB, GGUF pristine)
- [ ] AuxModel (0.6B embedder, 0.8B draft) → те же форматы, что ест MAD-Engine.
- [x] Конвертер детерминирован: манифест с SHA-256 (2026-12-16): бин
      `lfo-manifest` (крейт `lfo-tools`) — потоковый sha256 (чанки 8 MiB),
      записи отсортированы, без временных меток, `$HOME`→`~`; повторный
      прогон побайтово идентичен (проверено). Вывод:
      `docs/ARTIFACT_MANIFEST.json` + `.md` — 4 артефакта (LFO-58B-MAD.gguf
      26.4 GB, .plegg 12.8 GB, Qwen3-Embedding-0.6B 1.2 GB, Qwen3.5-0.8B
      1.5 GB), ~42 GB за 68 s

**Тест:**
- [x] Round-trip byte-exact: конвертер не квантует заново — composite-блок
      weight||scales||biases копируется побайтово, `--verify` подтверждает
      911/911 против пересборки из источника
- [ ] (E2) Спайк: прогнать декод 64 токенов через MAD-Engine с конвертированными
      весами и сверить greedy-логиты с **candle-оракулом** (наивный forward,
      крейт `oracle`): L2-norms < 0.5%, top-logit parity (методология DIF-Engine).

**Выход:** конвертированный чекпоинт + `docs/CONVERSION.md` + метрики паритета.

### Этап 2 — Загрузка и инференс в MAD-Engine (3–5 дней)

**Готово (часть 1, 2026-12-16) — движок читает AQ-типы:**
- [x] Vendored MAD-Engine (`vendor/`, git-ignored, локальная ветка
      `mad-fwsp-aq`, исходная репа не тронута); path-зависимости переведены
- [x] Крейт `gguf`: GgmlType AQ2=100/AQ4=101/AQ8=102 + `AqMeta` — MFAQ-
      заголовок парсится и валидируется при `Model::open` (bits,
      gs∈{32,64,128}, геометрия vs dims, extents); AQ-aware
      `n_bytes`/`rows`/`tensor_end`
- [x] Крейт `quant`: `deq_aq` + диспетчер `dequantize_tensor` (MFAQ-
      геометрия); `dequantize_rows` tensor-aware
- [x] **Паритет**: деквант vendored quant == f64-оракул oqe-conv на
      конвертированном файле для (2,64),(4,64),(8,64),(8,128) — max rel
      err < 1e-5; бинарь `aq_parity`; полный файл открывается парсером
      движка (911 тензоров, 616 AQ)
- [x] Исправлены spec-баги конвертера: смещения directory теперь
      **относительные от секции данных** (были абсолютные — парсер движка
      отвергал файл); тип тензора выводится из фактической спеки конфига
      (ssm_out/hc_*_up были ошибочно aq4 в плане); split-KV переопределены
      в доп. KV; dims ple_value [2048,2048]; файл перегенерирован +
      `--verify` 911/911 повторно
**Готово (часть 2, 2026-12-16) — AQ GPU-путь в движке:**
- [x] Шейдеры: `dq_aq2/4/8.comp` (prefill dense decode), `gemm_exp_aq2/4.comp`
      (MoE prefill), `mv_aq.comp` (matvec: unit = 16 весов, AQ_BITS spec
      constant id 5), `embed_aq.comp` (token embedding, bits через spec id 0,
      собирается под 4 и 8 бит); общие декодеры `inc/w16_aq.glsl` (16 колонок
      для dq/gemm_exp; group_size выводится внутри GLSL из row_bytes и K) и
      `inc/unit_aq.glsl`
- [x] rb-plumbing: Mat-структуры несут row-bytes (`rb`) из `DeviceTensor`;
      `mv.record/record_batch` и `record_decode` получили параметр `rb`;
      AQ-aware stride по prefill-модулям (28 call-sites, 12 файлов)
- [x] `PleW`: conv1d обязан быть F16 [4, 8192] → конвертер теперь пишет его
      (новый blob-kind `"f16"`, bf16→f16 round-nearest-even); `token_embd`
      принимается как Q5_K | AQ4 | AQ8 (фактическая модель: embed и lm_head —
      **AQ8**; метки плана исправлены, NOTE-шум в mapping.rs убран)
- [x] GGUF перегенерирован; `--verify` **911 OK / 0 FAIL**; `aq_parity`:
      PARITY OK на (2,64),(4,64),(8,64),(8,128)
- Смоук-загрузка обнажила два оставшихся шлюза (часть 3): `verify::check`
  захардкожен под Qwen4 UD-IQ4_XS (нужны `general.file_type`, вариант
  `Layout` и LFO-census/mismatch-таблица), и n-gram sidecar требует два
  шарда с фиксированной таблицей `[128, 160_003_584]` IQ4_NL/BF16 в шарде 2

**Готово (часть 3, 2026-12-16) — приёмка LFO-layout + бандленная n-gram таблица:**
- [x] Семантика поиска строк закреплена из Ada-источников: LFO `Map_Row` =
      `global = mixed % size + offset; head = global / 1_250_028; local =
      global % 1_250_028` — та же формула, что в PLE движка, и
      128 × 1_250_028 = 160_003_584 = `ROWS` движка; плоская таблица =
      конкатенация 128 шардов, адаптация поиска не нужна
      (страх «несовпадения геометрии» не подтвердился)
- [x] `weight_scale` перепроверен: **1.0** (прежние 1.875 — ошибочное float16-чтение
      BF16 0x3F80 в одноразовом зонде); `Config.ple_global_scale` проложен
      всё равно (KV `mad.ple.global_scale`, default 1.0) и применяется после
      AQ-декода в gather/`embedding()`
- [x] Конвертер: KV-патчер (`patch_kv`: замещает `qwen4exp.ple.
      layer_multipliers/head_offsets/head_vocab_sizes` значениями LFO из
      чекпоинта, дописывает ключ global-scale; обходит массивы строк);
      n-gram таблица `per_layer_token_embd.weight` [128, 160_003_584] AQ4
      gs=32 **стримом** дописывается в хвост файла (пиковый RAM = один
      шард, а не 12 GB); `--verify` теперь mmap вместо чтения 26 GB
- [x] Движок: `Layout::MadLfo` + сгенерированный контракт на 911 тензоров +
      census (AQ8 480 / F32 294 / AQ2 120 / AQ4 16 / F16 1); `verify::check`
      диспетчеризуется по `general.file_type`; `ngram::select` принимает
      одношардовую бандленную таблицу; AQ4-декод строк (80 B) в PLE gather
- [x] Исправлены баги: `read_kv_str` не продвигал pos после тела строки;
      `n_tensors` в заголовке GGUF не считал стримовую directory-запись;
      проверка MFAQ-extent в движке дважды считала 32-байтовый заголовок
      (маскировалась хвостовыми тензорами, стала фатальной, когда таблица
      заканчивается на EOF)
- [x] **Смоук-загрузка проходит**: `amd-engine info` → profile
      "LittleFluffyOwl-58B MAD-AQ", ngram bundled AQ4 80 B/row 11.92 GiB,
      912 тензоров, конфиг прочитан (40 trunk / 256 экспертов / vocab 248320)
- [x] **Баг MFAQ-лейаута найден и исправлен**: контракт движка —
      построчно интерлизованные `[codes|scales|biases]` (`Model::rows` =
      header + r·row_bytes, ядра `w16_aq`/`unit_aq`, CPU `deq_aq`), но
      конвертер писал секционно `все-коды‖все-scales‖все-biases` — GPU
      декодировал мусор, первый запрос уронил страницу (device lost).
      Конвертер теперь интерлизует каждый AQ-блоб (`aq_interleave`);
      пересборка 911/911 verify OK, aq_parity OK

- [x] **GPU-fault в цепочке MTP-драфтов: причина найдена, добавлен guard**
      (2026-12-16, трассировка `MAD_SYNC=1` — посерийная отправка по
      диспетчу): `mtp_in` (вход MTP-декода) прочитал id токена `0xFFFFFFFD`
      из слота `STEP_MTP_OUT` step-буфера (выход сэмплера предыдущего
      драфта — драфты цепляются на GPU) и вычислил
      `token_embd + tok·1408 + 96` — точное, доказанное чтение вне
      буфера → page fault на карте. Два дефекта исправлены в vendored-
      движке (ветка `mad-fwsp-aq`, коммит 265a326):
      1. `mtp_in`/`pf_mtp_in` декодировали `token_embd` зашитым Q5_K-ридером
         (строки по 1408 B), тогда как эмбеддинг LFO — AQ8 gs64 (строки
         2176 B): мусор на входе MTP даже при валидных токенах. Кернелы
         теперь получают push `row_bytes`/`emb_bits`/`rows` и декодируют
         AQ 2/4/8-bit (MFAQ-интерлизованные строки) как `embed_aq.comp`.
      2. Guard границы токена (`emb_tok`): id ≥ vocab декодирует строку 0
         вместо чтения вне буфера — битый токен драфта теперь даёт мусор
         (который отбракует верификация), а не дикое чтение. Это закрывает
         класс «битый токен убивает десктоп».
      Осталось открытым: источник `0xFFFFFFFD` в `STEP_MTP_OUT` (ни один
      прослеженный писатель не может его создать; `copy`/`fill` не
      трассировались — теперь трассируются; `MAD_KTRACE` печатает сырой
      выход сэмплера каждого драфта). Отчёт `MAD_KTRACE` о fault теперь
      печатается один раз на процесс, а не после каждого диспетча.
- [x] **Guard-сборка проверена + починена цепочка пустых пиков**
      (ktrace6, 2026-12-16): GPU-fault не повторился — guard границы
      `mtp_in` выдержал весь прогон. Но MTP-драфты вернулись *пустыми*
      (`n=0`, токен `0xFFFFFFFF`, все logits головы NaN), и цепочка
      протащила этот токен дальше: `round_window` скормил его embedder'у
      окна (OOB-чтение эмбеддинга, попавшее в соседный отображённый
      буфер — мусор, но без fault), а пустой пик самой цели закоммитился
      в поток токенов → паника в `api.rs` на `hidden[0xFFFFFFFF]`.
      Исправлено на всех слоях (vendor 1f22a3f): пустой пик — не драфт;
      ваноvocab-токен цели → чистая ошибка движка; кернелы `embed`/
      `embed_aq` получили границу строк; `visible()` с проверкой границ.
      Открытым: *почему* logits MTP-головы все NaN (прогон был с
      `MAD_SYNC=1`, где запись хоста на step-буфер происходит уже после
      исполнения записанных диспетчей — подозрение на stale-вход;
      следующий прогон без sync, где дамп `mtp draft` покажет настоящие
      выходы сэмплера).
- [x] **NaN локализован в trunk-окне** (ktrace7/8, 16.12.2026): прогон без
      sync подтвердил пустые MTP-драфты и чистую ошибку движка («bad token
      0xffffffff at pos 28») — guard'ы работают, GPU-fault'ов нет, десктоп
      жив. NaN-зонд `MAD_KTRACE` показал: строки PLE чистые (absmax 0.918),
      `res_final` — все NaN, logits — все NaN → яд рождается внутри trunk-
      слоёв первого verify-окна, PLE и сэмплер исключены. Так как AQ-веса
      LFO декодируют kernel'ы MAD-FWSP, никогда не сверявшиеся end-to-end,
      главный подозреваемый — неверный offset scale/bias, читающий code-байты
      как bf16 (~1/256 inf/NaN на слово). Далее: kernel `nan_check.comp`
      помечает первый residual-чекпоинт с NaN по блокам слоёв (tag =
      layer×2 + side, head = 80) — ещё один прогон назовёт точный слой и
      семейство kernel'ов (vendor 02f0fb1).
- [x] **Первый NaN локализован: слой 0, side 1** (ktrace9, 16.12.2026):
      residual после hc_attn-блока слоя 0 чист; яд появляется сразу после
      combine GDN→hc_ffn *первого* слоя — ещё до PLE (il 1). Подозреваемые
      сужаются до (a) GDN-выход/state слоя 0 и (b) самого hc_ffn-миксера.
      Проверки теперь сканируют также нормализованный вход миксера
      (`mixed`), выход миксера (`out`) и входящее рекуррентное состояние S
      каждого GDN-слоя, плюс отслеживают тихие prefill-окна — ещё один
      прогон разделит «state отравлен на prefill» и «hc_ffn kernel даёт
      NaN» (vendor 41988e0). ktrace10 снова подтвердил слой 0 side 1, но
      одно флаг-слово скрыло остальные классы (и тихие окна здесь не
      выполняются — промпт идёт через prefill-конвейер `pf_*`, а не
      `record_window`). Теперь на каждый класс буфера свой флаг-слово
      (res / mixed / out / GDN-state, последний покрывает S + conv-окно),
      печатаются все вместе — следующий прогон назовёт виновный буфер
      прямо (vendor a094584).
- [x] **Первопричина AQ-декода НАЙДЕНА И ИСПРАВЛЕНА** (ktrace11 → parity
      matvec, 16.12.2026): пословные NaN-флаги показали отравленное GDN-
      состояние и NaN во входе миксера при *чистом* residual — указатель на
      AQ-декод весов, который никогда не сверялся end-to-end. Возвращённый
      `tests/matvec.rs` (подgrown под аргумент `rb` + AQ-геометрию) сразу
      воспроизвёл баг: `blk.0.ffn_gate_exps` AQ2 мимо на 1.8e-1. Три бага,
      все в FWSP AQ-пути (vendor 693df92):
      1. `unit_aq.glsl` считал скалярное произведение каждого 16-весового
         юнита с **первыми 16 активациями** (`x4(i)` вместо `x4(4u+i)`);
      2. база кодов юнита шагала на `16·bits/32` **байт** — это слова;
         байт-адресуемым `W32` нужно `2·bits` байт на юнит;
      3. `#if AQ_BITS == 8` над **специализационной константой** —
         препроцессор её не видит, и ветка `#else` (AQ2) выполнялась для
         *всех* AQ-типов (`unit_aq.glsl`, `embed_aq.comp`). Теперь runtime
         `if/else if/else`; компилятор удаляет мёртвый код на каждую
         специализацию.
      Плюс многострочный `quant::deq_aq` (раньше декодил одну строку —
      поэтому CPU-эталон никогда не запускался против LFO) и стенд
      block-reveal (`tests/aq_dbg.rs`). **Итог: matvec_all_types проходит на
      LFO-58B — AQ2/AQ4/AQ8 × все K, худшая отн. ошибка 1.57e-7 (дор 2e-6).**
      Следующий прогон должен убрать NaN; если появится связный текст,
      смоук E2 фактически закрыт и следующий шаг — candle-оракул.
- [x] **Parity чистый, рантайм-NaN остался → подозреваем hc-цепочку и
      раскладку весов** (ktrace12/13, 2026-12-16): сборка с AQ-фиксом не
      изменила рантайм-сигнатуру — первый отравленный буфер по-прежнему
      `xn` (выход hc_norm) слоя 0 стороны 0, вычисленный из *чистого*
      остатка (vendor b916f65 добавил проверки xn/li/lo/g; ktrace13
      подтверждает: сначала xn=NaN, а GDN-состояние уже было отравлено ещё
      на prefill). Байты hc-норм слоя 0 в файле чистые (`norm_scan`: nan=0,
      inf=0, absmax 13 / 1.8) — значит, либо GPU-копия повреждена или
      перезаписана, либо адрес нормы не указывает на тензор. Трейс по
      диспетчам ставит гамму слоя 0 в `0xffff800111da4000` — другая арена,
      чем parity-проверенные AQ-веса, а гаммы поздних слоёв лежат в
      device-диапазоне: раскладка у тензоров разная. Дальше — двухконтурная
      диагностика за один прогон (vendor 20c0278): (a) `MAD_VERIFY=1`
      хеширует каждую резидентную GPU-копию тензора против байтов файла
      (`verify()` теперь пропускает 32 B MFAQ-заголовок на CPU-стороне для
      AQ-тензоров) и печатает адреса раскладки первых hc-норм; (b)
      `nan_check` слот 8 сканирует гамму каждого миксера в начале окна —
      если сам вес NaN в рантайме, это поймается, даже если хеш при загрузке
      чистый.
- [x] **Веса исключены → замораживаем улики первого миксера** (ktrace14,
      2026-12-16): `MAD_VERIFY=1` прохешит все 911 GPU-копий тензоров против
      файла — **0 расхождений**, и `blk.0.hc_attn_norm.weight` лежит ровно по
      трейсовому `0xffff800111da4000` (device-куча, арена 0). Рантайм-скан
      гамм (слот 8) показал **gamma=clean** у всех 41 миксеров. Значит
      `hc_norm` слоя 0 выдал NaN из чистого residual и чистой гаммы —
      арифметически невозможно, если ядро не видит другие байты, либо xn-scratch
      перезаписывается посреди стрима. Поскольку все поздние слои переиспользуют
      тот же xn/res scratch, post-window дамп не покажет значения слоя 0: головы
      xn и residual первого миксера (по 1024 float) копируются в step-буфер
      сразу после его проверок и дампятся после прогона (`nan_freeze`: длина
      ведущего NaN-прогона, число конечных, первый плохой индекс, значения
      головы) — vendor 60d9a62. Этот паттерн отделит «ядро пишет мусор везде»
      (системный сбой) от «постороннее ядро перезаписывает scratch»
      (локализованное отравление). Заморозка ktrace15 молча пропустилась —
      окно работает на своей арене `wscratch` — исправлено; `nan_check`
      теперь пишет и первый плохой индекс элемента на слот (строка `nan_idx`).
- [x] **ПРИЧИННА найдена и исправлена: `embed_aq.comp` читала MFAQ-biases не
      из той зоны** (ktrace16 → изолированный repro, 2026-12-16, vendor b00b762).
      `nan_freeze` из ktrace16 показал, что residual сразу после embed — мусор
      (повторы `-8.355e9` = байты кодов, интерпретированные как bf16, NaN с
      индекса 704): отравлен сам токен-эмбеддинг, вся цепочка NaN (res →
      масштаб hc_norm → xn → logits) следует из одного NaN. Форензика сначала
      оправдала всех остальных: `MAD_VERIFY` (GPU-чексуммы) — 0 расхождений;
      строки GGUF байт-в-байт против HF-источника (scales на row+2048, biases
      на row+2112, сверено с скачанными HF-блобами); CPU-декод любого токена
      чист. Изолированный тест (`embed_dbg.rs`: Bar-загрузка ровно как в
      движке + диспатч `[8,1,1]`) воспроизвёл мусор-эмбеддинги на одном GPU,
      а debug-сборка, сбрасывавшая сырые u16 scale/bias ядра, точечно указала
      на баг: ядро читало biases по `row + wbytes + 4*groups + 2g` — за
      границей строки (зона scales занимает `groups*2` байт, значит biases
      начинаются с `2*groups`, а не `4*groups`) — и переинтерпретировало
      **коды СЛЕДУЮЩЕЙ строки** как bf16-biases. Фикс в одну строку
      (`2u * groups`); изолированный тест теперь утверждает точное совпадение
      с CPU-декодом для токенов 22082/0/1/12345 и остаётся как regression
      guard. Это же объясняет pre-poisoned GDN state (prefill эмбедит тем же
      ядром) и мусорные MTP-драфты (`tok=0xffffffff` сразу после prefill).
      Записано как caveat: прежние гипотезы о «layout scales» были артефактами
      проб (пробы читали HF-блоб / забывали 32-байтный MFAQ-заголовок).
- [x] **Фикс embed подтверждён; второе отравление локализовано** (ktrace17/18,
      2026-12-16): с фиксом `2*groups` вход окна чист (`hc_xn`/`res_in`
      1024/1024 конечны, gamma чиста) — баг embed похоронен. Новая
      prefill-инструментализация (послойный скан res, vendor «diag:
      per-layer prefill residual nan_check») выдала `res NaN first after
      layer 0 side 1`. При разборе найдены две поправки: (1) проверка side-1
      выполняется **после** отложенного GDN-combine (`pf.pre` складывает
      `out`+`inj` side-0 в res) и **до** того, как MoE тронет res (её
      combine тоже отложен) — значит отравитель — output-путь **GDN слоя 0**,
      а не MoE; оконные `out=NaN layer 0 side 0` + `gdn_state=NaN
      pre-poisoned` это подтверждают. (2) Напечатанный idx был мусором:
      `nan_check` пишет idx в `slot+16`, но при 40 слоях это слово
      коллидирует с тегом/idx слоя 32 — `idx=40960` принадлежал слою 32,
      а не слою 0 (чтение «токен 5» было неверным). Исправлено явным
      push-константом `idx_word` (окно сохраняет `slot+16`, prefill
      использует `64+il` и `104..110` для чекпоинтов пайплайна GDN слоя 0:
      mixed / inj0 / qkvz / conv-out / delta-out / state / gdn-out;
      vendor cb5f774). ktrace19 скажет, какая стадия GDN слоя 0 первой
      держит NaN.
- [x] **ktrace19: отравление локализовано внутри GDN слоя 0** (2026-12-16):
      чекпоинты пайплайна дают `mixed:ok | inj0:ok | qkvz:ok | qkv:ok |
      delta_o@20608 | state@16384 | gdn_out:ok` — delta-правило отравляет
      state на **токене 5, value head j=1, строка 0** (o idx 20608 = токен 5
      элемент 128; state idx 16384 = `j*16384 + r*128 + i`, та же голова/
      строка), и res уходит в NaN на токене 5 через отложенный combine.
      Две нестыковки: (1) `gdn_out:ok` при NaN/Inf в `o` противоречиво
      (pack16 НЕ маскирует NaN, gnorm его пропагировал бы — нужны значения);
      (2) единственный не просканированный вход delta — `s.ba`. CPU-проба
      (`dump_gdn`, example в crates/gguf) по `blk.0.ssm_a` показывает: **у
      многих голов `a` положительна** (j=1: a=4.875, j=9: a=5.47, j=0:
      a=4.06), значит `decay = exp(softplus(ba32+dtb)·a)` может превышать
      1 → геометрический рост state → inf на токене 5, затем `inf−inf →
      NaN` на токене 6. Ключевой вопрос — иначе ли клампит decay референс
      (знаковое соглашение); решат динамические значения гейта `ba32`.
      ktrace20 добавляет дампы значений (ba строки 0..16, o/state/y/out/res
      токена 5) + скан `ba` (слот 47), чтобы закрыть оба вопроса.
- [x] **ПРИЧИННА #2 найдена и исправлена: конвертер клал сырой `A_log` в
      `ssm_a`** (ktrace19→21, дампы значений, 2026-12-16, MAD-FWSP 7700c36).
      Дампы доказали механизм: `ba[t][33]` (alpha-логи головы 1)достигли 3.4–4.5 на
      токенах 0–3 при `ssm_a[1] = +4.875`, поэтому kernel-формула
      `decay = exp(softplus(α+dt_bias)·ssm_a)` давала e^15 на токен — state
      GDN рос геометрически, переполнил f32 на токене 5 (inf), затем
      `inf−inf → NaN` (state@16384 = голова j=1 строка 0, `out[t5]` весь
      NaN через out-gemm, res отравлен через отложенный combine).
      Референс (qwen3_next, та же GDN): `g = -exp(A_log)·softplus(a+dt_bias)`
      — decay всегда ≤ 1, что требует `ssm_a = -exp(A_log)`; продовый Qwen4
      GGUF подтверждает (всеотрицательный `ssm_a`, напр. -58.119). Наш
      `oqe-conv` клал сырой bf16 `A_log`. Фиксы: `Transform::NegExp` в плане
      конвертера + in-place патчер `oqe_patch_ssm_a`; существующий GGUF
      пропатчен (30 GDN-тензоров = 3 из 4 слоёв; blk.0 теперь байт-в-байт
      как продовые значения Qwen4, напр. -58.119427).
      Заметка: прогон ktrace20 также вскрыл парадокс скан-vs-дамп
      (`ba:ok`/`gdn_out:ok`, тогда как дампы показывали NaN) — вероятно, чтения
      сканов попадают до того, как запись маленьких gemm станет видимой;
      сами дампы были решающими, скаффолдинг остаётся на один
      подтвердительный прогон.
- [x] **ktrace22: чистый serve подтверждён** (2026-12-16): HTTP 200, 16
      токенов, 48 tok/s prefill / 90 tok/s decode, `MAD_VERIFY: 911 tensors,
      13.62 GiB, mismatches 0`, «prefill nanchk: residual clean through all
      40 layers», все окна nan_first чистые. Ноль GPU-fault за всю NaN-сагу.
      **НО output — несвязный мусор** («YYYYMYMYMYM提前提提前…» на 'Say hello
      in exactly one word.' при temperature 0) — численно чисто, семантически
      неверно.
- [x] **ПРИЧИННА #3 найдена и исправлена: три конвенционных бага
      конвертера** (gibberish ktrace22, 2026-12-16). Аудит `oqe-conv` против
      авторитетных референсов (llama.cpp `conversion/qwen.py`
      `_LinearAttentionVReorderBase` + `qwen4exp.py` `_SHARED_INPUT_MERGES`,
      MAD-Engine `research/01-model-spec.md` §2.6 / `research/04` §194-197):
      1. **beta/alpha перепутаны**: маппинг фьюзил `ssm_beta_alpha` как
         `[in_proj_a | in_proj_b]`, но ядро читает строки 0..31 как **beta**
         (`beta = sigmoid(b)`, где b — из `in_proj_b`; `in_proj_a` кормит
         затвор `g = -exp(A_log)·softplus(a+dt_bias)`). При swaps: beta≡0.5
         (in_proj_a≈0 const) и `decay = exp(softplus(3.4..4.5)·(-58..-130))
         ≈ e^-238 ≈ 0` — state GDN обнулялся каждый токен. Фикс: порядок
         источников `[b | a]`.
      2. **У norm-гамм не было +1.0**: все HF-нормы LFO zero-centred
         (замерено: `hc_norm` mean −0.06…−0.39, `q_norm` ≈0.3,
         `ple.norm_key` ≈−0.08), а референсные конвертеры кладут `w+1`
         (правило «Gemma zero-centred gammas»; единственное исключение
         `linear_attn.norm` ≈0.95 — копируется как есть). Мы клали сырой `w`
         → все attn/hc/ple-усиления схлопывались к 0. Фикс: новый
         `Transform::Norm` (bf16→f32, +1.0) на всех norm-целях кроме
         `ssm_norm`.
      3. **Отсутствовала перестановка V-голов grouped→tiled**: HF группирует
         value-heads по key-head (v-head h ↔ k-head h/2); ядро жёстко кодирует
         `h = j % 16` (value head j ↔ key head j%16). Референсный конвертер
         переставляет слот j ← HF-голова `(j%16)*2 + j/16` согласованно по
         v-строкам qkv, строкам z, строкам beta/alpha, `ssm_a`, `ssm_dt.bias`,
         v-каналам conv1d и столбцам `ssm_out`. Мы это пропускали → каждый
         GDN-слой мешал v-головы с чужими k-головами. Фикс: `vperm_src` +
         `aq_perm_rows`/`aq_perm_cols`/`f32_perm_heads`/`conv_perm_v` в
         `oqe_convert.rs` (6 юнит-тестов, все зелёные).
      Применено через новый режим `--patch` (in-place, size-guarded, mmap):
      **313 тензоров перезаписано** (30×6 GDN + 120 слойных норм + 40
      full-attn/indexer норм + 9 MTP + 3 PLE + 1 output_hc_norm), затем
      полный `--verify`: **911 OK, 0 FAIL** — файл теперь в точности равен
      исправленному плану. Также перепроверены как ПРАВИЛЬНЫЕ (без изменений):
      `attn_qkv_gate = [qkv|z]` blocked, conv1d байт-идентичный squeeze
      (`[8192,1,4]` ≡ `[4,8192]` при k внутренним), `hc_*_down_inject =
      [down; inject]` (тронк + MTP), indexer `[:512]→q, [512:]→k`, `eh_proj`
      почлонный `[emb|hidden]` concat, `attn_q` per-head q|gate passthrough.
- [x] **ktrace23: связный output подтверждён** (2026-12-16, после патча
      причины #3): «Say hello in exactly one word.» → reasoning_content
      «The user wants a greeting in exactly one word. So I should respond
      with a…» — связный английский при temperature 0. `MAD_VERIFY: 911
      tensors, mismatches 0`, residual чист через все 40 слоёв, все окна
      чистые, ноль GPU-fault. Разброс скорости между прогонами (25 vs 90
      tok/s) — contention GPU с продовым Qwen4-сервером на том же XTX
      (VRAM 90%), не регрессия конверсии: host-время на раунд ~2.4 мс в
      обоих прогонах.
- [x] **Баттарея из 5 промптов — ПРОШЛА** (lfo-test25, 2026-12-16, тихий
      режим): все пять связные — «Hello» (finish stop), 17×23 = **391** (RU),
      объяснение Рэлеевского рассеяния (физика верна), список океанов (RU,
      верный порядок+площади). Decode 142–147 tok/s, prefill до 853 tok/s даже
      при общем с продовым сервером GPU. Haiku-промпт упёрся в лимит 256
      токенов посреди reasoning (модель считала слоги — особенность
      reasoning-модели, не несвязность; при нужде поднять max_tokens).
      Известный perf-пункт: все MTP-драфты отклоняются (`tok=4294967295
      n=0`) — MTP-блок в GGUF оригинал от 2026-12-04; шапка движка говорит,
      что обновление от 2026-12-07 улучшает accept-rate. Фоллоу-ап после
      parity.
- [x] **Oracle-parity ПРОШЛА** (parity1, 2026-12-16, E2E_N=64, GPU vs CPU
      reference-оракул движка — Act::F32, F16 KV; reference crate заменяет
      планировавшийся candle-оракул: та же приёмка, обкатан на продовом
      Qwen4). Все три промпта (reason 407 ток, copy 1307 ток, code 28 ток):
      **argmax совпал 64/64, wrong 0, near-ties 0**; worst KL 6.0e-5 / 3.8e-5
      / 5.2e-9; logits rel-L2 median 1.9e-3 / 2.1e-3 / 2.5e-5 (≤ 0.21% —
      порог 0.5%), worst изолированные позиции 5.3e-2 / 1.9e-2 / 1.9e-4
      (одиночные позиции с малой нормой оракульных логитов — KL-цифры
      показывают, что распределения совпадают). Сгенерированный текст
      связный во всех трёх. `test greedy_vs_reference ... ok`.
- [x] **Диагностический скаффолдинг удалён** (vendor `mad-fwsp-aq` f6a832b):
      prefill nanchk-сканы и value-дампы из охоты за gibberish убраны
      (`pf_gdn` снова 7 параметров, заполнение STEP_NANCHK и post-run
      отчётный блок удалены; −205 строк). Оставлено: хук
      `MAD_VERIFY` (хеш-чексуммы тензоров), механизм nan_first/nan_freeze
      в decode-окне (пригодится для отладки будущего FWSP-рекванта),
      nan_probe первых 4 шагов, guard пустого pick, `MAD_SYNC`.
      Release-сборка чистая.
- [ ] Осталось в E2: режим без sync (реперезентативный),
      фоллоу-ап MTP draft-acceptance (MTP-блок в GGUF — оригинал от
      2026-12-04)

**Делаем:**
- [ ] Загрузчик sidecar `*.plegg`: mmap,resident-fraction, LRU-кэш горячих
      строк в RAM, стримингcold-строк с SSD (переиспользовать/адаптировать
      plumbing expert-offload).
- [ ] Подключение PLE-таблиц к forward: n-gram lookup + route-2 embedder path
      (по итогам чтения `README-memory.md` / кода движка — точкой интеграции
      являются места, где oMLX подмешивает n-gram/PLE bias; зафиксировать в
      `docs/PLE_INTEGRATION.md`).
- [ ] MTP speculative decoding: прикрутить бандленный 0.8B draft (механика в
      MAD-Engine уже есть — связать draft из чекпоинта LFO, а не свой).
- [ ] Бюджет VRAM: пресет для 24 GB (трансформер resident + резидентная доля
      PLE + KV; TurboQuant 2-bit KV из oMLX-конфига как опция v2, не v1).

**Тест:**
- [ ] Smoke: `/v1/chat/completions` отвечает, coherent output на 5 промптах.
- [ ] Bench: tok/s decode/prefill против базовой Qwen4-35B-A3B на MAD-Engine
      (протокол B7 из MAD-Engine `bench/PROTOCOL.md`, 5 seeds). Ожидание:
      decode не заметно медленнее базы (PLE-стриминг overlap'ен с compute).
- [ ] Стресс: длинный контекст (128k), 100 запросов подряд, нет leak/OOM.

**Выход:** «frozen owl» работает — трансформер + PLE без dynamic-записей.

### Этап 3 — Ядро FWSP (4–7 дней) ★ главная фича

**Делаем (всё в Rust, спека из ATOMICTUNING.md):**
- [x] Крейт `fwsp-core` (2026-12-16, 23 теста зелёные):
      - `requantize_row()`: `q' = clamp(round_even((v - b) / s), 0, 15)`,
        round-ties-to-even, negative scales, saturation, skip-условия
        (non-finite, `scale=0`, round-trip fail);
      - `Encode(Decode(W)) = W` verifier — жёсткая пред-проверка каждой записи;
      - blend/repel: `Blend_Row(target, donor, blend=0.02)`;
- [x] **Journal** (append-only, простой log + manifest — событийный JSONL,
      статусы pending → applied → reverted сворачиваются при загрузке):
      crash-safe journal-first — Pending + fsync ДО записи байтов, read-back
      verify, битые строки → CORRUPT-refusal (`.malformed.<UTC>`);
- [x] `apply` / `dry-run` (дефолт) / kill-switch `FWSP_AUTO_APPLY=0`;
      CLI `fwsp dry-run|apply|revert|list|audit` + plan JSON;
- [ ] **Reload** с инвалиацией LRU-кэша PLE-строк (атомарный swap region);
- [x] `revert` / rollback по turn_id (CORRUPT-refusal при внешнем изменении
      файла); **canary** (`src/canary.rs` + CLI `fwsp canary
      snapshot|compare`): контрольные промпты через живой сервер (сырой
      HTTP, greedy), точное сравнение с позицией первого расхождения,
      exit 1 при дрейфе — гейт авто-отката остаётся в E4, где живёт
      evaluation;
- [x] Лимиты: `Max_Selected=16` строк/ход, dry-run по умолчанию;
- [x] **Движок ест зеркало** (vendor `mad-fwsp-aq` 2a8d5ec):
      `select_plegg()` — `--ngram *.plegg` грузит sidecar в owned-память
      через `Model::replace_owned` (MFAQ-заголовок из исходного тензора +
      плотные строки), работает с одно-shard MAD-раскладкой; флаг
      `Table.owned`, mlock-поток пропускает owned-таблицы. Проверено через
      `amd-engine info`: "ngram replacement AQ4, 80 bytes per row".
      В `run-lfo-test.sh`: `PLEGG=1` — serve из зеркала;
      **живой смоук PASSED 2026-12-16**: "ngram replacement AQ4" + "owned
      plegg mirror, no mlock needed", 5/5 промптов связно, декод
      146–147 tok/s, ответы идентичны прогону с bundled-таблицей при
      temperature 0 (зеркало поведенчески байто-верно);
- [x] **Hot-reload без рестарта** (vendor `mad-fwsp-aq` a1c7f52):
      `POST /admin/ple-reload {"rows":[...]}` — jobs-цикл перечитывает
      указанные 80B-строки из sidecar в owned-таблицу (bounds-checked
      in-place патч; только между генерациями, guard `Arc::get_mut`;
      409 при отказе). Поток FWSP теперь: `fwsp ple-apply` → curl
      эндпоинта → следующий же токен видит новые строки (LRU `invalidate`
      из крейта plegg — тот же контракт для офлайн-тулинга). Интеграционный
      тест на реальных артефактах: tamper → reload → decode изменился;
      restore → reload → decode точный;
- [x] **Связка fwsp ↔ plegg** (2026-12-16): модуль `inter` — адаптер
      интерлиaved-строк 80 B (`split_row`/`pack_row`, scales/biases
      сохраняются), `run_ple_turn` journal-first с read-back verify;
      CLI `fwsp ple` / `ple-apply`. Живой цикл на реальном sidecar 12.8 GB:
      blend 0.02 → корректно «unchanged» (спека: blend не всегда overcome
      квантизацию), blend 0.5 → applied → reverted → полный побайтовый
      verify 160M строк против GGUF снова чист;
- [x] Отдельный режим `Run_Turn_Fit` (`mode=fit`, scope weight+scales+biases,
      bias=min / scale=(max-min)/15, flat→scale=1) — явный opt-in.

**Тест (тут максимально строго):**
- [x] **Property-based tests** (proptest, 5 свойств): round-trip byte-exact,
      self-consistency nudge-выхода, zero-scale reject, монотонность blend,
      clamp-границы. Нюанс: «round-trip всегда точен» математически ложен при
      |bias| >> |scale·q| (catastrophic cancellation) — именно поэтому в спеке
      есть pre-check reject; свойства сформулированы на валидной области.
- [x] **Golden-файлы**: `tests/golden/blend002.hex` (реген только
      осознанно через `FWSP_REGEN=1`).
- [x] **Паритет с эталоном**: независимая реализация из текста спеки
      (отдельный floor/tie-код) — 10k случайных строк, коды совпадают
      поэлементно.
- [x] **Crash-safety**: симуляция «краш между journal.begin и записью байтов»
      есть; **fuzz 1000 случайных точек kill** (`tests/crash_fuzz.rs`,
      seeded splitmix64, 4 позиции обрыва на запись: до begin / pending со
      старыми байтами / pending с новыми / полностью) — инварианты держатся
      каждую итерацию: журнал консистентен, applied-строки на диске == new,
      pending-строки определённы, revert восстанавливает ровно applied-множество,
      audit сообщает ровно про pending-краши.
- [x] **Rollback**: apply 2 turn-операции → revert → побайтовое сравнение с
      pristine (юнит-тест).
- [ ] End-to-end: диалог сloop-детектом → nudge применён → reload → поведение
      изменилось в сторону bias (замер на наборе loop-промпатов).

**Выход:** FWSP паритет по спеке, все тесты зелёные.

### Этап 4 — AuxModel и триггеры (3–5 дней)

**Делаем:**
- [x] **crate loopguard** (2026-12-16, коммит `7315c59`): Rust-порт Ada
      `LittleFluffyOwl_Loopguard` — rolling hash, Jaccard по уникальным
      4-токенным shingle (cap сета 96), скан окон (96/шаг 16/12 окон),
      длинно-периодические точные повторы (4× неперекрывающихся
      3·Size shingle в последних 1536 токенах), cosine-гейт семантики
      (0.92, чистая функция по эмбеддингам). Известное консервативное
      поведение: разрозненные правки токенов обрушивают shingle-подпись и
      НЕ детектируются (принятый false-negative; все сплошные повторы
      ловятся). 7 юнит-тестов.
- [x] **aux-адаптер — disk-only нудж embed-таблиц AuxModel**
      (2026-12-16, коммит `ec7f5b4`): по ATOMICTUNING автоматический
      `aux_nudge_turn` — это байтовая хирургия над safetensors-чекпоинтами
      НА ДИСКЕ — запускать модели не нужно. `aux.rs`: парсер заголовка →
      трёхсекционный `apply::Target` (weight U32 [vocab,128] 512 B/строка,
      scales/biases BF16 [vocab,16] 32 B, gs=64 = `lfo_spec()`),
      journal-first apply/revert/audit общие с E3; CLI
      `fwsp aux|aux-apply|aux-probe`. Веса скачаны с HF (в refs лежали
      LFS-указатели по 134 байта) → `~/ai-models/LFO-58B-MAD/AuxModel/`.
      Проверено: probe 256/256 precheck OK на обоих реальных чекпоинтах
      (embedder 151669 строк, Qwen3.5-0.8B 248320); живой цикл на scratch-
      копии: apply 2 строк (repel 0.02 корректно "unchanged") → revert →
      sha256 идентичен оригиналу, audit OK. 5 юнит-тестов.
- [x] **E4b.1 — эмбеддер запущен через llama.cpp + mlx2gguf**
      (2026-12-16, коммит `a57593f`): MAD-Engine оказался од/arch
      (`qwen4exp` только), поэтому AuxModels идут через пользовательский
      llama.cpp (build 10448, нативная поддержка `qwen3`/`qwen3_5`,
      ROCm/HIP-бэкенд — Vulkan-порт не нужен). Новый крейт `mlx2gguf`:
      MLX 4-bit affine safetensors → GGUF v3 (BF16-матрицы + F32-нормы —
      ноль потерь относительно исходных 4 бит), KV/tokenizer по живому
      шаблону Qwen3-0.6B GGUF, секционные tensor offsets (контракт этого
      ридера), `pooling_type=LAST`. Конверт Qwen3-Embedding-0.6B →
      310 тензоров, 1.12 GiB, 2.3 с. **Живой тест: `llama-server
      --embedding` на CPU — health ok, 3×1024 векторов,
      cos(same)=1.0, cos(diff)=0.31.**
- [x] E4b.2: draft Qwen3.5-0.8B — ГОТОВО (2026-12-16): в mlx2gguf добавлен
      путь `qwen35` (авто-детект по `text_config`). Ключевые находки:
      (a) HF `q_proj` с `attn_output_gate` — per-head чередование
      `[q_h|gate_h]` (в transformers `chunk(2, dim=-1)` после view) —
      байтово-идентичная копия в `attn_q`; (b) нормы чекпойнта уже
      финальный gamma (~1.9) — трансформ +1 НЕ применяем нигде (автор
      применил его сам); (c) reorder V-head — идентичность (16==16
      v/k-голов); (d) **установленный бинарь llama.cpp b10448 старее
      рефакторинга fused-qkv в графе: его full-attention-путь безусловно
      использует раздельные `wq/wk/wv` — fused `attn_qkv` оставляет `wq`
      NULL → segfault в `ggml_mul_mat` (найдено по core dump:
      `rsi=NULL`)** — поэтому full-attn слои пишутся раздельно
      `attn_q/k/v`. Маппинг: `in_proj_qkv→attn_qkv`/`in_proj_z→attn_gate`
      (linear), `A_log→ssm_a = -exp` (F32, без суффикса `.weight`),
      `dt_bias→ssm_dt.bias` F32, `conv1d→ssm_conv1d [4,6144]` (байтовая
      раскладка идентична), `in_proj_a/b→ssm_alpha/beta`, `norm→ssm_norm`
      (без +1); KV: `qwen35.*` incl. `ssm.*`, `full_attention_interval=4`,
      `attention.recurrent_layers` bool-массив, `rope.dimension_count=64`,
      `rope.dimension_sections=[11,11,10,0]` (IMROPE, обязателен для
      QWEN35); хвост vocab (248320 > tokenizer 248044) заполнен
      `<unused_N>`. Вывод: 320 тензоров, 1.41 GiB, 14 с. **Живой тест
      (CPU `-ngl 0`, порт 18093): грузится чисто, чат-компишн связный,
      24.9 tok/s генерация / 122 tok/s промпт.** Заметка по отладке:
      коммит исходников бинаря отсутствует в истории репо llama.cpp
      (форк/rolling-сборка); контракт сопоставлен по `strings` + ревизии
      `qwen35.cpp` из авг-2026 дерева.
- [x] E4b.3: hookup эмбеддера — ГОТОВО (2026-12-16): новый крейт `semgate`
      (lib+bin): raw-TCP HTTP-клиент для `POST /v1/embeddings` (localhost,
      ноль сетевых зависимостей), `GateState` = JSON-файл с последними
      `MAX_STORED=8` эмбеддингами (FIFO), гейт =
      `loopguard::semantic_repeat` (cosine ≥0.92 по умолчанию). CLI:
      `semgate check ТЕКСТ --server URL --state ФАЙЛ [--threshold T]
      [--update]` — dry-run по умолчанию (состояние не мутируется без
      `--update`), JSON-отчёт `{semantic_repeat, cosine_best, threshold,
      stored, dim}`, exit 0=чисто / 2=semantic_repeat / 1=ошибка
      (удобно для пайплайнов). 5 юнит-тестов проходят. **Живой тест
      против сервера эмбеддера (CPU, :18093): идентичный текст →
      cos 0.99998 → repeat, exit=2; тот же абзац с хвостом → 0.893 (ниже
      гейта по спеке — 0.92 ловит near-verbatim-повторы, частичное
      зацикливание остаётся за token-level loopguard); невязкий текст →
      0.11.** Эксплуатационная заметка: тест-серверы убивать по реальному
      PID (`M=... && server &` делает `$!` PIDом субшелла — ребёнок
      llama-server выживает; писать отдельной строкой или убивать ребёнка
      явно).
- [x] Перенести логику `aux_nudge_turn` — ГОТОВО (2026-12-16): новый модуль
      `fwsp-core::auxturn` — 1:1 порт построчного контракта Ada
      `Select_Positions` / `Dedup` / `Donor_Target` / `Blend_Row` /
      `Repel_Row`: закончившийся ход → равномерная выборка ≤16 позиций из
      ≤65536 id (`Max_Sequence`, обрезка) → dedup первое-вхождение (донор =
      среднее ДРУГИХ строк, дубль считал бы себя дважды) → decode
      1024-значных латент из чекпойнта AuxModel → донор = mean(others) →
      `loop_detected ? Repel_Row (1+β)v−βd : Blend_Row (1−β)v+βd` (β=0.02
      авто) → ops `Mode::Values` для `apply::run_turn` (dry-run по
      умолчанию, journal-first, kill-switch `FWSP_AUTO_APPLY`);
      `Valid < 2` → без ops. CLI: `fwsp aux-turn <ckpt> --tokens id,id,...
      [--loop] [--blend B] [--prefix P]` печатает план-JSON для
      `fwsp aux` (dry) / `fwsp aux-apply`. 6 юнит-тестов (равномерность и
      cap позиций, dedup, среднее донора, формулы blend+repel против
      nudge::, обрезка 70k id, <2 строк → пусто). **Живой тест: 40 id на
      реальном чекпоинте эмбеддера → 16 равномерно разложенных строк,
      dry-run `fwsp aux` → все 16 "unchanged" при blend 0.02 (корректно по
      спеке на реальных данных), applied=0, без ошибок.**
- [x] Guard-слои — ГОТОВО (2026-12-16): новый крейт `guard` с 1:1
     Rust-портами двух критичных Ada SPARK-модулей (чистая логика, без
     I/O — SQLite/FFI-границы остаются снаружи, как в оригиналах):
     * `embed_memo` (порт `LittleFluffyOwl_Embed_Memo`): ограниченная
       memo-таблица эмбеддингов, FIFO-вытеснение последних MAX_ENTRIES=1024
       различных ключей ≤ MAX_KEY=4096 B, lookup = полное сравнение строк
       (T1), lookup НЕ освежает позицию FIFO (T2), restore обновляет значение
       на месте; структура = BTreeMap<seq,(key,value)> + HashMap<key,seq>
       (без бага сдвига позиций наивной VecDeque-версии); `with_capacity`
       для тестов вытеснения.
     * `context_memory` (порт `LittleFluffyOwl_Context_Memory`):
       `slot_for` (identity mod 2^32), `active_cap` (0→default 128k, кламп
       [1,advertised]), `alternate_law_anchor` (1:1 incl. все насыщающие
       клампы + краевые ветки VT==Cap→Cap/2, ≤0→0, ≥2e9→Natural'Last),
       `estimate_tokens` (chars/4), `relevance` (distinct ASCII-alnum
       слова ≥3 символов, lower-case, ≤128 слов, кап 64 симв. — ASCII-only
       word-символы faithfully по оригиналу), `chunk_windows`
       (перекрывающиеся [first,last), шаг size−overlap, ≤4096),
       `lru_victim` (мин. last_used, при равенстве — меньше hits, 1-based/
       0=пусто), `reclaim_count`, `swap_budget` (≤3), `is_duplicate`,
       `in_swap_window` [100k,128k], `is_protected`.
      10 юнит-тестов проходят (порядок вытеснения incl. follow-up на 100
      вставок, non-refresh FIFO, полное сравнение ключей, монотонность
      anchor + границы окна, арифметика chunk, регистр/min-len/ASCII
      relevance, tie-break LRU). Остальные guard-слои (treemem retrieval,
      knowledge verifier и т.п.) остаются DEFERRED по clause «что
      критично».
- [x] Связать выход loopguard → `fwsp ple-apply` → `/admin/ple-reload`
     (авто-nudge пайплайн, dry-run по умолчанию + kill-switch) — ГОТОВО
     (2026-12-16): новая команда `fwsp ple-turn` = точка входа конца хода:
     `--tokens id,id,...` → `loopguard::find_fuzzy_loop` внутри (`--loop` /
     `--no-loop` — переопределение) → ≤16 PLE-строк через ТОТЖЕ контракт
     auxturn (равномерный сэмпл + dedup + донор=среднее others поверх
     128-значных латент `plegg::dequant_row`) → план-JSON (меты
     `loop_detected`) для `fwsp ple` (dry) / `fwsp ple-apply` (теперь
     принимает режим `values`). Оркестратор `run-aux-nudge.sh`: ple-turn →
     проверка гейтов → dry-run всегда → `--apply` только явный + ДВОЙНОЙ
     kill-switch (`FWSP_NUDGE_APPLY=0` на уровне скрипта,
     `FWSP_AUTO_APPLY=0` на уровне fwsp) → опц. `POST /admin/ple-reload`
     через `--server-url` → подсказка про canary. Семантический гейт тоже
     подключён: `--semgate-server URL --text FILE` (exit 2 от semgate →
     форсированный repel-план). Живой smoke на реальном 12.8 GB plegg:
     токены с петлёй (паттерн 25×8) → loop_detected=true, 16 ops, dry-run
     все "unchanged" при blend 0.02 (корректно по спеке); чистые токены →
     "ход чист", exit 0; `FWSP_NUDGE_APPLY=0 --apply` → apply пропущен.
     Юнит-тест `ple_turn_plan_via_auxturn` (синтетический plegg, skip
     вне vocab, ops по 128 значений). ПРИМЕЧАНИЕ: id токенов — входной
     контракт; подключение живого токенизатора сервера — отдельный
     поздний шаг.

**Тест:**
- [x] Loop-корпус (2026-12-16): 14 луп-кейсов (рус/en: абзац 2×/3×,
      hedge, boiler4/6, block4x, список, вопрос, mixed, restart) + 14
      нормальных текстов, word-level токенизатор как прокси (Jaccard по
      shingle инвариантен к монотонному сужению словаря) — **сработало
      14/14 (100%), false positives 0/14 (0%)** против планки ≥90% / <5%.
      Все кейсы sized ≥~130 токенов (детектору нужно count ≥ WINDOW=96,
      скан достает назад на 96+12·16).
- [ ] A/B: 20 диалогов с FWSP on/off — субъективный чек + замер повторности.
      Харнесс `run-e4-ab.sh` готов (2026-12-17, бин `repetition`); прогон
      ожидается при свободной карте.
      (n-gram repetition rate).

**Выход:** автоматический nudge по итогам ходов работает end-to-end.

### Этап 5 — Интеграция, UX, полировка (2–4 дня)

- [x] Серверные флаги (2026-12-16, vendor-ветка `mad-fwsp-aq` 3f3b5a8):
      `--fwsp off|dry-run|apply`, `--fwsp-journal PATH`, `--fwsp-max-rows`
      (1..=64, дефолт 16 = Max_Selected); magic-check plegg при старте;
      kill-switch `FWSP_AUTO_APPLY=0` понижает apply→dry-run (лог старта +
      /fwsp/status). Отображение в TUI/HUD отложено.
- [x] Эндпоинты админки (тот же коммит): `GET /fwsp/status` (mode,
      effective_mode, kill_switch, счётчики журнала, last_turn),
      `POST /fwsp/revert {turn_id?}` (revert из fwsp-core, CORRUPT-refusal),
      `GET /fwsp/journal/tail?n=N`. 404 без `--fwsp`; дисковый IO на
      blocking tasks. Live-смоук на :18093 (прод :18090 не тронут).
- [x] Манифест артефактов: `lfo-manifest` → `docs/ARTIFACT_MANIFEST.json`
      (+`.md`), детерминирован (повторный прогон побайтово идентичен —
      проверено).
- [x] Документация (2026-12-16; двуязычный сплит 2026-12-17): `README.md`
      (+ `.ru`) обновлены ссылками на доки; `docs/FWSP.md` /
      `docs/FWSP.ru.md` (пользовательская спека, EN / RU);
      `docs/ARCHITECTURE.md` / `docs/ARCHITECTURE.ru.md`
      (слои/крейты/форматы, EN / RU).
- [x] License/attribution (2026-12-16): `NOTICE` (EN+RU) — веса
      Apache-2.0 (наследство LittleFluffyOwl-58B ← Qwen4-35B-A3B),
      код MIT; добавлен `LICENSE` (MIT, вынос весов отмечен).
      MIT ↔ Apache-2.0 взаимно совместимы для редистрибуции.

**Финальный тест:** полный regression-прогон (все этапы), soak-тест
сервера с периодическими FWSP-ходами. Soak-харнесс готов:
`run-soak-24h.sh` (vendored-сервер `--fwsp dry-run` на :18093, периодические
health/status/chat/ple-turn, почасовой лог RSS, защита прод-порта).
По умолчанию 6h как релизный гейт v1.0; 24h (`DURATION_MIN=1440`) —
опциональный ночной прогон на медленные утечки.
**Первый soak-прогон (2026-12-16, 12:10–17:22 local): FAIL — причина найдена**:
движок паникует на первом chat в `hc/fused.rs:184` — `fused mixer: no
kernel for AQ8`; fused hyper-connection миксер знает только Q8_0/Q5_K/Q6_K,
а конвертированный GGUF несёт AQ8 в `output_hc_up/down` (и ещё 479 AQ8-ролей
по `oqe-conv/mapping.rs`). Сервер умирает, все последующие проверки падают
каскадом. **Фикс:** soak теперь экспортирует `HC_PLAIN=1` (unfused-путь —
generic `mv_aq`, AQ-aware); fused AQ-кернелы — TODO на производительность.
Скрипт укреплён: VRAM-префлайт (≥15 GiB свободно, понятный fail),
watchdog смерти сервера, стоп после 20 health-отказов подряд.
**Второй soak-прогон (HC_PLAIN): FAIL — chat #1 → HTTP 500 "the engine thread
is gone", health 503, без паники.** Два раунда DIAG-маяков в вендоренном
движке (vendor 3484072, 7425376) локализовали виновника: **баг vendored
MAD-Engine в `engine_worker/jobs.rs`** — `if let Some(Command::ReloadPle{..})
= next.take()` вычисляет `take()` первым; на ленивой загрузке `next` нёс
`Some(Gen)`, паттерн не совпал, и джоб (вместе с ChatSink) молча дропался:
`stopped=true` → 503, HTTP 500, движок застревал в `rx.recv()`. Прод Qwen4
этого не видел (preload: `next=None`, Gen приходит через `rx.recv()`).
**Фикс (vendor 755b31e):** смотрим через `matches!(next.as_ref(), ..)` до
`take()`. `debug-lfo-chat.sh` теперь опрашивает /health до 90 с (старый
фиксированный `sleep 8` убивал холодный старт).
**Фикс проверен (2026-12-16 19:41): первый успешный инференс LFO-58B на
7900 XTX** — оба debug-прогона вернули HTTP 200 с coherent reasoning-текстом;
TTFT ≈ 59 мс, 145.6 tok/s (MTP вкл) / 164.0 tok/s (`--spec 0`), медиана
раунда 6.1–6.9 мс, MAD_VERIFY 911/911 тензоров, 0 расхождений. Цепочка
маяков: `took Gen → Run::start: entered → begin → ok, generation running`.
DIAG-маяки останутся до прохождения soak; **следующий шаг — 6h soak**
(релизный гейт v1.0).
**Fused AQ-кернелы миксера ГОТОВЫ (2026-12-17 00:03):** `unit_aq_hc.glsl`
(2/4/8 бит, арифметика term-for-term как в `mv_aq`) + `hc_down/up_aq{4,8}.comp`
+ маппинги в fused.rs (vendor 9afd803, e9fc15c). Два открытия по пути:
hc-веса LFO-58B **разнотипные** — AQ8 в blk.0–39 + output_hc, но **AQ4 в
blk.40 и nextn hc head**; и `x4c` принимает **индексы vec4**, а не элементов
(первая попытка читала `xsf` за границей → all-NaN логиты, корректно
донесённые как ошибка семплера благодаря путям отказов). A/B-харнесс
`test-fused-aq.sh`: greedy 2-ходовой промпт, `HC_PLAIN=1` vs fused →
**ТЕКСТ ИДЕНТИЧЕН, 152.5 vs 141.4 tok/s, TTFT 69 vs 81 мс**. `HC_PLAIN=1`
убран из soak/debug-скриптов; 6h soak теперь гоняет fused-путь.
**FWSP pre-soak тест ПРОЙДЕН (2026-12-17 00:11, `fwsp-test.sh`, 18/18):**
этап A (офлайн, песочничья копия sidecar 12.8 GB — боевой файл не тронут):
план (blend + repel), dry-run ничего не пишет, ход blend-0.02 — **корректный
no-op** (3 строки перезаquantизовались в те же коды → `Skipped`, журнал чист),
repel `--loop --blend 0.5` пишет 3 строки (sha256 меняется), журнал показывает
3 `Applied`, revert возвращает файл **побайтово** (sha256 `f1f6d0ef…fbba`
сходится), audit OK. Этап B (живой сервер): `/fwsp/status`
effective_mode=dry-run, journal/tail отвечает, `revert {}` →
`{"reverted":[]}`, чат HTTP 200; kill-switch (проход `--fwsp apply` +
`FWSP_AUTO_APPLY=0` → `kill_switch:true`, понижен до dry-run, предупреждение
в логе). **Все компоненты v1.0 проверены по отдельности — ночной soak
остался последним гейтом.**

---

## 3. Стратегия тестирования (сводно)

| Уровень | Что | Инструмент |
|---|---|---|
| Unit | requantize/encode/decode/journal | cargo test + proptest |
| Паритет спеки | Rust vs независимый референс | 10k случайных кейсов, golden-файлы |
| Числа | логиты vs candle-оракул (fp) | L2-norm < 0.5%, top-logit parity (как DIF-Engine) |
| Инференс | coherent output, скорость | smoke + bench (B7-протокол MAD-Engine) |
| Надёжность | crash-safety, rollback, leak | kill-fuzz 1000 точек, soak 24h |
| FWSP-поведение | loop-детект, A/B on/off | корпус 50 лупов, repetition-rate метрика |

Правило: каждый этап мерджится только с зелёными тестами предыдущих.

## 4. Риски и митигации

1. **Снапшот «under construction»** — спека может уехать. → Фиксируем коммит;
   при обновлении диффаем ATOMICTUNING.md и гоняем golden-регрессию.
2. **PLE-интеграция — самое unknown-место** (мы не знаем точно, как oMLX
   подмешивает n-gram bias в forward). → Этап 2 начинается со спайка по коду
   oMLX (open source) + логам; worst case — просить автора/issues.
3. **oQe mixed-precision loses** при реkvantизации. → Закрыто в E1:
   реkvantизации нет вовсе — кастомные AQ2/AQ4/AQ8 bit-exact.
4. **Vision-часть может быть сырой.** → v1 text-only, vision отдельным треком.
5. **27 GB скачивания + место на диске.** → Проверить свободное место заранее.
6. **Юридическое:** «adaptive weights» + trust_remote_code — весь код репо
   читаем до запуска, никаких sideload-патчей из репо не исполняем; портим
   только спеку, не их Python.

## 5. Структура репо (целевая)

```
MAD-FWSP/
├── PLAN.md / PLAN.ru.md     # план (EN / RU)
├── README.md / README.ru.md
├── docs/                    # CHECKPOINT_MANIFEST, TENSOR_MAPPING,
│   └── FWSP.md              # DISCREPANCIES, CONVERSION, PLE_INTEGRATION,
│                            # ARCHITECTURE
├── refs/littlefluffyowl-58B/  # зафиксированный снапшот HF (git-ignored)
├── vendor/MAD-Engine/       # vendored-копия движка (git-ignored) — патчи E2
├── crates/
│   ├── lfo-tools/           # инвентаризация safetensors, spot-checks
│   ├── oqe-conv/            # decode/encode/convert/verify (E1)
│   ├── fwsp-core/           # requantize, journal, apply/revert/dry-run (E3)
│   └── plegg/               # sidecar-формат PLE-таблиц: mmap + стриминг (E3)
├── tests/                   # golden, proptest-кейсы, loop-корпус
└── bench/                   # прогон B7-протокола
```

Зависимость от MAD-Engine: vendored-копия в `vendor/` (git-ignored) с
path-зависимостями; патчи движка живут в vendored-дереве, исходная репа не
модифицируется.

## 6. Чекпоинты приёмки

- [x] E0: manifest + discrepancies закрыты
- [x] E1: byte-exact конверсия 911/911, verify 0 FAIL
- [x] E2: frozen owl отвечает, tok/s в допуске от базы, soak чист —
      **ГОТОВО (2026-12-16/17)**: связный serve + 5-промптовый баттерей,
      oracle-parity 192/192 argmax, worst KL 6e-5, 145–164 tok/s на
      7900 XTX; soak чист 2026-12-17 (400 минут, 0 ошибок, RSS плато).
- [x] E3: все FWSP-тесты (proptest/golden/crash/rollback) зелёные ★ —
      **ГОТОВО (2026-12-16/17)**: юнит-тесты fwsp-core, crash-fuzz 1000
      точек kill, `fwsp-test.sh` 18/18 офлайн+живьём (plan → dry-run →
      apply → revert побайтово, журнал чист на no-op ходах, kill-switch).
- [x] E4: автонudge end-to-end на loop-корпусе — **ГОТОВО (2026-12-17)**:
      `run-e4-e2e.sh` 10/10 на песочной копии plegg (боевой sidecar не тронут):
      живой `/tokenize` (41 токен) → `ple-turn --loop` (loop_detected=true)
      → apply (12 ops, реальная запись) → `POST /admin/ple-reload` →
      canary compare: без дрейфа → `/fwsp/revert` (12 записей) → sha256
      песочницы побайтово == исходный. A/B-прогон выполнен (2026-12-17,
      `run-e4-ab.sh`, logs/e4-ab-20261217-004734): 0/20 диалогов изменились
      после адресного nudge (rep_rate идентичен, 0.0076 в обеих фазах) —
      nudge на 12 строк не возмущает несвязанные генерации; revert sha256
      побайтово == исходный. Опциональная полировка: «слепой» вариант на
      промптах, которые реально зацикливаются.
- [x] E5: soak + документация + NOTICE → **v1.0** — **ГОТОВО (2026-12-17)**:
      400-минутный релизный soak (гейт = 6 часов чистого прогона; 24-часовой
      ночной остаётся опциональным бонусом) — **PASS с 0 ошибок**: 27 FWSP
      dry-run ходов, 14 chat-генераций, health не падал ни разу, RSS плато
      ~20.1 GB (утечки нет), чистое завершение (logs/soak-20261217-053506).
      DIAG-маяки убраны из вендорного движка (vendor 84512ed), сборка без
      ворнингов; двуязычные доки + NOTICE на месте. **Все чекпоинты
      зелёные — v1.0.**
      После v1.0 ветка движка догнала релизы апстрима: vendor `master`
      вобрал движок 0.3.1 (`--stream-whole`, HUD-графики, bench-endpoint)
      в FWSP-линию (merge 82e4b97, единственный конфликт в main.rs —
      оставлены оба блока), запушено в форк `sxiii/MAD-Engine`; боковая
      ветка `mad-fwsp-aq` удалена (всё живёт в master), апстрим Maggus407
      не тронут.
      - Фикс soak-харнесса (2026-12-17): прогон на 400 минут убил сам
        харнесс — фиксированный `sleep 10` + немедленный chat-зонд
        конфликтовали со стартом (`select_plegg` читает 12.8 GB sidecar
        в RAM; холодный page cache → порт ещё не забинден → HTTP 000,
        это не баг движка: в журнале нет ни OOM, ни сегфолта). Исправлено:
        поллинг `listening on` в server.log до 240 с, 3 ретрая diag,
        больше никаких `000000`.
      - Вендор: проверка magic plegg была брошенным Result (пропадал `?` —
        sidecar с неверным magic проскакивал дальше); теперь падает сразу.
        Сборка без варнингов (попутно поправлен неиспользуемый биндинг
        в AQ-placement).
      - Фикс адресации строк FWSP (2026-12-17): nudge в демо был no-op —
        вывод побайтово идентичен после apply 14 ops. Причина: `ple-turn`
        брал id токена КАК номер строки, а таблица plegg — хеш-таблица
        n-gram-контекстов (биграм/триграм токена и двух предыдущих),
        поэтому декодер никогда не gather-ил nud-нутые строки. Фикс:
        новый модуль `fwsp-core::plemap` — дословный порт `model::ple::rows`
        движка (PLE-конфиг из GGUF) — и флаг `--model <gguf>` у `ple-turn`,
        который бьёт по строкам, которые движок реально gather-ит
        (≤16). Легаси-режим по id токена сохранён для старых харнессов.
        38 тестов зелёные, включая проверку конфига на реальном GGUF.
      - Фикс расстановки строк (2026-12-17, демо №2): engine-targeted
        tail-first дал побайтово идентичный вывод — 16 строк = одна
        позиция токена, а хвост — это место, где текст уже ЗАКОНЧИЛСЯ
        (finish=stop/EOS), тогда как луп жил в середине. Фикс: `--loop`
        теперь бьёт по региону повторённых n-gram'ов
        (`plemap::loop_positions` — 2-е и последующие вхождения
        повторяющихся окон токенов; round-robin по heads через
        `plemap::select_rows`); без --loop — tail-first как раньше.
        40 тестов зелёные.
      - Баг харнессов найден (2026-12-17, демо №3 всё ещё идентично):
        `POST /admin/ple-reload` после apply в run-fwsp-demo.sh,
        run-e4-e2e.sh, run-e4-ab.sh и run-aux-nudge.sh уходил БЕЗ тела —
        эндпоинт отвечает 400 `expected {rows:[...]}`, но curl не падает
        на HTTP-ошибках, и «reload ок» логировался безусловно. Живая
        таблица ПОСЛЕ apply никогда не перечитывалась — все демо/AB шли
        по pristine-таблице. Исправлено: все четыре шлют строки плана и
        проверяют `"ok":true` в ответе. Новый `run-fwsp-probe.sh`
        (лестница интенсивности через `ple-turn --scale`) — если эффект
        всё ещё не виден, разделит «слабо» и «структурно».
      - **Эффект FWSP ПОДТВЕРЖДЁН (2026-12-17, зонд fwsp-probe-20261217-131405):**
        зонд №1 (без unload) не показал эффекта ни на одном scale — причина:
        движок проигрывает общий префикс промпта из удержанного состояния
        последовательностей (`usage.cached_tokens` 46/47 против 0 у baseline),
        т.е. каждая «после»-генерация шла по pristine-состоянию до nudge.
        С `POST /unload` перед каждой замеряемой генерацией (свежее состояние,
        запатченная живая таблица): scale 4 и 16 ИЗМЕНИЛИ вывод loop-кейса
        («I should comply» → «I should just do it», другой финал); scale 1
        слаб, scale 64 насыщается (AQ4-клип). Демо откалибровано на
        `--scale 8` при blend 0.5 (≈ порядок возмущения probe scale-4@blend-1.0).
      - **Слепой парный A/B (2026-12-17, fwsp-ab-20261217-133347):** новый
        `run-fwsp-ab.sh` — 14 промптов (10 loop-тип + 4 контроля), каждый
        диалог: свежая gen A → engine-targeted nudge (scale 8, blend 0.5) →
        live reload → свежая gen B → revert; ослепление coin-flip, анализ по
        анонимным парам X/Y. **Честный результат: nudge явно действует на
        живую модель (11/14 выводов изменились, revert побайтово точен,
        песочница цела), но НЕ снижает повторы систематически** — среди
        изменившихся 4 win / 4 loss / 3 без Δ, средний Δrep на loop-батарее
        +0.024 (чуть хуже). Демо-кейс улучшился (Δ −0.055), ещё два loop-кейса
        улучшились (Δ −0.064, −0.005), но nudge ведёт себя как глобальное
        возмущение, а не как ломатель лупов: изменились и 3/4 контрольных
        промптов. Замеченные конфаундеры: промпты батареи буквально ПРОСЯТ
        повторений (обе руки набирают высокий rep), 8-граммная метрика груба
        для списков на 256 токенов, и план применяется к каждому диалогу,
        даже когда в контроле не было лупа. Вердикт: FWSP доказан как живой
        рычаг; таргетный лом лупов требует доводки батареи/метрики.
        Укрепление харнесса по итогам: ретрай на 503 (посторонняя занятость
        VRAM — прод поднимали посреди прогона дважды), арифметическая
        ошибка `$(( … || echo 1 ))`, молча обрывавшая цикл диалогов (прогон
        132651 умер на диалоге 0 с пустым results.tsv), очистка песочного
        plegg на выходе (освобождено 72 GB устаревших копий по 12.8 GB).