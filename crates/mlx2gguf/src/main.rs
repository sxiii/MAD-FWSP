//! mlx2gguf — E4b: конверт MLX 4-bit affine safetensors (AuxModels) в GGUF
//! для llama.cpp (ROCm/Vulkan-бэкенды). Чистый Rust, ноль Python.
//!
//! Mile stone 1: `Qwen3-Embedding-0.6B-4bit-DWQ` (arch `qwen3`, route-2
//! embedder для semantic-гейта cosine≥0.92).
//!
//! Подход: деквант каждого 4-bit affine ряда (value = scale·q + bias,
//! gs=64, low-nibble-first) в BF16 — потери информации НЕТ (BF16 шире
//! исходных 4 бит); 1D-тензоры (нормы) — в F32. KV-метадата и имена
//! тензоров — по живому шаблону Qwen3-0.6B GGUF (llama.cpp build 10448):
//!   * KV: general.* + qwen3.{block_count,context_length,embedding_length,
//!     feed_forward_length,attention.head_count,attention.head_count_kv,
//!     rope.freq_base,attention.layer_norm_rms_epsilon,attention.key_length,
//!     attention.value_length,pooling_type=LAST(3)};
//!   * tokenizer.ggml.model="gpt2", pre="qwen2", tokens/token_type/merges
//!     из tokenizer.json (+ added_tokens), chat_template из jinja;
//!   * тензоры: token_embd [hidden, vocab]; blk.N.attn_{q,k,v,output},
//!     ffn_{gate,up,down} — dims развёрнуты (GGML dims[0] — внутреннее);
//!     байтовый порядок декванта (in-значения подряд на out-строку) уже
//!     совпадает с GGML-раскладкой [in, out];
//!   * attn_{q,k}_norm, attn_norm, ffn_norm, output_norm — F32;
//!   * output.weight не пишем (tie_word_embeddings → llama дублирует
//!     token_embd, TENSOR_NOT_REQUIRED);
//!   * file_type=24 (GGML_FTYPE_MOSTLY_BF16, 1D-тензоры в F32).

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde_json::Value;

// ---------- GGUF-типы ----------

const TY_F32: u32 = 0;
const TY_BF16: u32 = 30;

const VT_U32: u32 = 4;
const VT_I32: u32 = 5;
const VT_F32: u32 = 6;
const VT_BOOL: u32 = 7;
const VT_STRING: u32 = 8;
const VT_ARRAY: u32 = 9;

const FT_MOSTLY_BF16: u32 = 24;
const ALIGN: usize = 32;

// ---------- KV-писатель ----------

struct Kv {
    buf: Vec<u8>,
    n: u64,
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

impl Kv {
    fn new() -> Self {
        Kv { buf: Vec::new(), n: 0 }
    }
    fn raw(&mut self, key: &str, ty: u32) {
        put_str(&mut self.buf, key);
        self.buf.extend_from_slice(&ty.to_le_bytes());
        self.n += 1;
    }
    fn s(&mut self, key: &str, val: &str) {
        self.raw(key, VT_STRING);
        put_str(&mut self.buf, val);
    }
    fn u32(&mut self, key: &str, val: u32) {
        self.raw(key, VT_U32);
        self.buf.extend_from_slice(&val.to_le_bytes());
    }
    fn i32(&mut self, key: &str, val: i32) {
        self.raw(key, VT_I32);
        self.buf.extend_from_slice(&val.to_le_bytes());
    }
    fn f32(&mut self, key: &str, val: f32) {
        self.raw(key, VT_F32);
        self.buf.extend_from_slice(&val.to_le_bytes());
    }
    fn boolean(&mut self, key: &str, val: bool) {
        self.raw(key, VT_BOOL);
        self.buf.push(val as u8);
    }
    fn arr_str(&mut self, key: &str, vals: &[String]) {
        self.raw(key, VT_ARRAY);
        self.buf.extend_from_slice(&VT_STRING.to_le_bytes());
        self.buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            put_str(&mut self.buf, v);
        }
    }
    fn arr_i32(&mut self, key: &str, vals: &[i32]) {
        self.raw(key, VT_ARRAY);
        self.buf.extend_from_slice(&VT_I32.to_le_bytes());
        self.buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }
}

// ---------- GGUF-писатель ----------

struct Tensor {
    name: String,
    /// GGML-порядок: dims[0] — внутреннее измерение.
    dims: Vec<u64>,
    ty: u32,
    data: Vec<u8>,
}

fn write_gguf(out: &Path, kv: &Kv, tensors: &[Tensor]) -> Result<()> {
    // 1) пре-данные: magic + counts + kv + directory (offset'ы — заглушки)
    let mut pre: Vec<u8> = Vec::new();
    pre.extend_from_slice(b"GGUF");
    pre.extend_from_slice(&3u32.to_le_bytes());
    pre.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    pre.extend_from_slice(&kv.n.to_le_bytes());
    pre.extend_from_slice(&kv.buf);

    let mut offset_positions: Vec<usize> = Vec::with_capacity(tensors.len());
    for t in tensors {
        put_str(&mut pre, &t.name);
        pre.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            pre.extend_from_slice(&d.to_le_bytes());
        }
        pre.extend_from_slice(&t.ty.to_le_bytes());
        offset_positions.push(pre.len());
        pre.extend_from_slice(&0u64.to_le_bytes());
    }

    // 2) выравнивание data-секции
    let pad = (ALIGN - pre.len() % ALIGN) % ALIGN;
    pre.extend(std::iter::repeat(0u8).take(pad));
    // offsets В RIIDER'е llama.cpp — относительно начала data-секции
    // (ggml/src/gguf.cpp: ti.offset != ctx->size, первый тензор ждёт 0)
    let mut off = 0u64;
    for (i, t) in tensors.iter().enumerate() {
        let p = offset_positions[i];
        pre[p..p + 8].copy_from_slice(&off.to_le_bytes());
        let padded = (t.data.len() + ALIGN - 1) / ALIGN * ALIGN;
        off += padded as u64;
    }

    // 3) запись
    let mut f = std::fs::File::create(out)?;
    f.write_all(&pre)?;
    let mut padbuf = vec![0u8; pad];
    for t in tensors {
        f.write_all(&t.data)?;
        let rem = t.data.len() % ALIGN;
        if rem != 0 {
            padbuf[..ALIGN - rem].fill(0);
            f.write_all(&padbuf[..ALIGN - rem])?;
        }
    }
    f.sync_all()?;
    Ok(())
}

// ---------- деквант ----------

fn spec() -> oqe_conv::QuantSpec {
    oqe_conv::QuantSpec {
        bits: 4,
        group_size: 64,
        mode: oqe_conv::QuantMode::Affine,
    }
}

/// Kвант-тензор U32 [R, C] (+ scales/biases BF16 [R, G]) → BF16-байты в
/// GGML-раскладке dims [C·8, R] (in-значения подряд на каждую out-строку).
fn dequant_to_bf16(shard: &oqe_conv::Shard, prefix: &str) -> Result<(Vec<u64>, Vec<u8>)> {
    let wkey = format!("{prefix}.weight");
    let e = shard
        .header
        .get(&wkey)
        .with_context(|| format!("weight нет: {wkey} (в заголовке {} ключей)", shard.header.len()))?;
    if e.dtype != "U32" || e.shape.len() != 2 {
        bail!("{wkey}: ожидался U32 [R, C], есть {} {:?}", e.dtype, e.shape);
    }
    let (rows, cols) = (e.shape[0], e.shape[1]);
    let in_dim = cols * 8;
    let wraw = shard.tensor_bytes(&wkey)?;
    let sraw = shard.tensor_bytes(&format!("{prefix}.scales"))?;
    let braw = shard.tensor_bytes(&format!("{prefix}.biases"))?;
    let groups = in_dim / 64;
    if sraw.len() != rows * groups * 2 || braw.len() != rows * groups * 2 {
        bail!("{prefix}: длина scales/biases не сходится ({groups} групп)");
    }
    let sp = spec();
    let row_wbytes = cols * 4;
    let mut data = Vec::with_capacity(rows * in_dim * 2);
    for r in 0..rows {
        let words: Vec<u32> = wraw[r * row_wbytes..(r + 1) * row_wbytes]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let scales: Vec<u16> = sraw[r * groups * 2..(r + 1) * groups * 2]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let biases: Vec<u16> = braw[r * groups * 2..(r + 1) * groups * 2]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let vals = oqe_conv::dequant_row(&words, &scales, &biases, &sp);
        for v in vals {
            data.extend_from_slice(&oqe_conv::f32_to_bf16(v as f32).to_le_bytes());
        }
    }
    Ok((vec![in_dim as u64, rows as u64], data))
}

/// BF16-тензор (нормы и т.п.) → F32-байты, dims как есть (развёрнут для 2D).
fn bf16_to_f32_tensor(shard: &oqe_conv::Shard, key: &str) -> Result<(Vec<u64>, Vec<u8>)> {
    let e = shard.header.get(key).with_context(|| format!("{key} нет"))?;
    if e.dtype != "BF16" {
        bail!("{key}: ожидался BF16, есть {}", e.dtype);
    }
    let raw = shard.tensor_bytes(key)?;
    let mut data = Vec::with_capacity(raw.len() * 2);
    for c in raw.chunks_exact(2) {
        let w = u16::from_le_bytes(c.try_into().unwrap());
        data.extend_from_slice(&oqe_conv::bf16_to_f32(w).to_le_bytes());
    }
    let mut dims: Vec<u64> = e.shape.iter().map(|&s| s as u64).collect();
    dims.reverse(); // 1D — без изменений; 2D — разворот
    Ok((dims, data))
}

// ---------- tokenizer.json → GGUF ----------

fn tokenizer_kv(
    kv: &mut Kv,
    dir: &Path,
    vocab_size: usize,
) -> Result<()> {
    let tj: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer.json"))?)?;
    let vocab_map = tj["model"]["vocab"]
        .as_object()
        .context("tokenizer.json: model.vocab")?;

    // tokens по id
    let mut tokens: Vec<Option<String>> = vec![None; vocab_size];
    for (tok, id) in vocab_map {
        let id = id.as_u64().context("id токена")? as usize;
        if id >= vocab_size {
            bail!("vocab id {id} >= vocab_size {vocab_size}");
        }
        if tokens[id].is_some() {
            bail!("дубль id {id}");
        }
        tokens[id] = Some(tok.clone());
    }
    // added_tokens заполняют дыры
    let mut types = vec![1i32; vocab_size]; // NORMAL
    if let Some(at) = tj["added_tokens"].as_array() {
        for a in at {
            let id = a["id"].as_u64().context("added id")? as usize;
            let content = a["content"].as_str().context("added content")?;
            let special = a["special"].as_bool().unwrap_or(false);
            if id >= vocab_size {
                bail!("added id {id} >= vocab_size");
            }
            tokens[id] = Some(content.to_string());
            types[id] = if special { 3 } else { 4 }; // CONTROL / USER_DEFINED
        }
    }
    let mut out_tokens: Vec<String> = Vec::with_capacity(vocab_size);
    for (i, t) in tokens.into_iter().enumerate() {
        out_tokens.push(
            t.with_context(|| format!("token id {i} не определён"))?,
        );
    }
    let tokens = out_tokens;

    // merges: [[a, b], ...] → "a b"
    let mut merges = Vec::new();
    if let Some(m) = tj["model"]["merges"].as_array() {
        for pair in m {
            let arr = pair.as_array().context("merge не пара")?;
            if arr.len() != 2 {
                bail!("merge: не пара");
            }
            let a = arr[0].as_str().context("merge[0]")?;
            let b = arr[1].as_str().context("merge[1]")?;
            merges.push(format!("{a} {b}"));
        }
    }

    kv.s("tokenizer.ggml.model", "gpt2");
    kv.s("tokenizer.ggml.pre", "qwen2");
    kv.arr_str("tokenizer.ggml.tokens", &tokens);
    kv.arr_i32("tokenizer.ggml.token_type", &types);
    kv.arr_str("tokenizer.ggml.merges", &merges);

    // chat template
    let ct_path = dir.join("chat_template.jinja");
    if ct_path.is_file() {
        kv.s("tokenizer.chat_template", &std::fs::read_to_string(ct_path)?);
    }
    Ok(())
}

// ---------- main ----------

fn jf(cfg: &Value, key: &str) -> Result<f64> {
    cfg[key].as_f64().with_context(|| format!("config.{key}"))
}
fn ji(cfg: &Value, key: &str) -> Result<usize> {
    Ok(cfg[key].as_u64().with_context(|| format!("config.{key}"))? as usize)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("mlx2gguf <model.safetensors> <out.gguf> [--name NAME] [--ctx N]");
        std::process::exit(2);
    }
    let st_path = PathBuf::from(&args[1]);
    let out_path = PathBuf::from(&args[2]);
    let dir = st_path.parent().context("путь к safetensors")?.to_path_buf();

    let arg = |name: &str| -> Option<String> {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
    };
    let name = arg("--name").unwrap_or_else(|| "Qwen3-Embedding-0.6B".into());
    let ctx_override = arg("--ctx").and_then(|s| s.parse::<usize>().ok());

    let cfg: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)
            .context("config.json рядом с safetensors не прочитан")?;
    let shard = oqe_conv::Shard::open(&st_path)?;

    let hidden = ji(&cfg, "hidden_size")?;
    let layers = ji(&cfg, "num_hidden_layers")?;
    let ff = ji(&cfg, "intermediate_size")?;
    let n_head = ji(&cfg, "num_attention_heads")?;
    let n_kv = ji(&cfg, "num_key_value_heads")?;
    let head_dim = cfg
        .get("head_dim")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(hidden / n_head);
    let rope_theta = jf(&cfg, "rope_theta")? as f32;
    let rms_eps = jf(&cfg, "rms_norm_eps")? as f32;
    let ctx = ctx_override.unwrap_or(ji(&cfg, "max_position_embeddings")?);
    let vocab = ji(&cfg, "vocab_size")?;
    let q_out = n_head * head_dim;
    let kv_out = n_kv * head_dim;

    eprintln!(
        "mlx2gguf: hidden={hidden} layers={layers} ff={ff} heads={n_head}/{n_kv} head_dim={head_dim} vocab={vocab} ctx={ctx}"
    );

    // ---------- KV ----------
    let mut kv = Kv::new();
    kv.s("general.architecture", "qwen3");
    kv.s("general.name", &name);
    kv.s("general.type", "model");
    kv.u32("general.file_type", FT_MOSTLY_BF16);
    kv.u32("general.quantization_version", 2);
    kv.u32("qwen3.block_count", layers as u32);
    kv.u32("qwen3.context_length", ctx as u32);
    kv.u32("qwen3.embedding_length", hidden as u32);
    kv.u32("qwen3.feed_forward_length", ff as u32);
    kv.u32("qwen3.attention.head_count", n_head as u32);
    kv.u32("qwen3.attention.head_count_kv", n_kv as u32);
    kv.f32("qwen3.rope.freq_base", rope_theta);
    kv.f32("qwen3.attention.layer_norm_rms_epsilon", rms_eps);
    kv.u32("qwen3.attention.key_length", head_dim as u32);
    kv.u32("qwen3.attention.value_length", head_dim as u32);
    // Qwen3-Embedding: last-token pooling (llama_pooling_type LAST=3);
    // ридер ждёт UINT32
    kv.u32("qwen3.pooling_type", 3);
    tokenizer_kv(&mut kv, &dir, vocab)?;
    let bos = cfg.get("bos_token_id").and_then(Value::as_u64).unwrap_or(151643) as u32;
    let eos = cfg.get("eos_token_id").and_then(Value::as_u64).unwrap_or(bos as u64) as u32;
    kv.u32("tokenizer.ggml.bos_token_id", bos);
    kv.u32("tokenizer.ggml.eos_token_id", eos);
    kv.u32("tokenizer.ggml.padding_token_id", bos);
    kv.boolean("tokenizer.ggml.add_bos_token", false);

    // ---------- тензоры ----------
    let mut tensors: Vec<Tensor> = Vec::with_capacity(layers * 11 + 2);

    // token_embd.weight: model.embed_tokens (U32 [vocab, hidden/8])
    let (dims, data) = dequant_to_bf16(&shard, "model.embed_tokens")?;
    tensors.push(Tensor { name: "token_embd.weight".into(), dims, ty: TY_BF16, data });

    // output_norm.weight: model.norm.weight (BF16 1D → F32)
    let (dims, data) = bf16_to_f32_tensor(&shard, "model.norm.weight")?;
    tensors.push(Tensor { name: "output_norm.weight".into(), dims, ty: TY_F32, data });

    for i in 0..layers {
        let l = format!("model.layers.{i}");
        let b = format!("blk.{i}");

        let (dims, data) = bf16_to_f32_tensor(&shard, &format!("{l}.input_layernorm.weight"))?;
        tensors.push(Tensor { name: format!("{b}.attn_norm.weight"), dims, ty: TY_F32, data });
        let (dims, data) = bf16_to_f32_tensor(&shard, &format!("{l}.post_attention_layernorm.weight"))?;
        tensors.push(Tensor { name: format!("{b}.ffn_norm.weight"), dims, ty: TY_F32, data });

        for (hf, gguf) in [
            ("self_attn.q_proj", "attn_q"),
            ("self_attn.k_proj", "attn_k"),
            ("self_attn.v_proj", "attn_v"),
            ("self_attn.o_proj", "attn_output"),
            ("mlp.gate_proj", "ffn_gate"),
            ("mlp.up_proj", "ffn_up"),
            ("mlp.down_proj", "ffn_down"),
        ] {
            let (dims, data) = dequant_to_bf16(&shard, &format!("{l}.{hf}"))?;
            tensors.push(Tensor { name: format!("{b}.{gguf}.weight"), dims, ty: TY_BF16, data });
        }

        let (dims, data) = bf16_to_f32_tensor(&shard, &format!("{l}.self_attn.q_norm.weight"))?;
        tensors.push(Tensor { name: format!("{b}.attn_q_norm.weight"), dims, ty: TY_F32, data });
        let (dims, data) = bf16_to_f32_tensor(&shard, &format!("{l}.self_attn.k_norm.weight"))?;
        tensors.push(Tensor { name: format!("{b}.attn_k_norm.weight"), dims, ty: TY_F32, data });
    }

    // sanity: blk.0.attn_q = [in=hidden, out=q_out] (порядок в слое:
    // attn_norm, ffn_norm, attn_q, ...)
    let attn_q = tensors
        .iter()
        .find(|t| t.name == "blk.0.attn_q.weight")
        .context("blk.0.attn_q.weight нет")?;
    if attn_q.dims != vec![hidden as u64, q_out as u64] {
        bail!("attn_q dims {:?} != [hidden, q_out]", attn_q.dims);
    }

    eprintln!("mlx2gguf: {} тензоров, KV {} ключей", tensors.len(), kv.n);
    write_gguf(&out_path, &kv, &tensors)?;
    let sz = std::fs::metadata(&out_path)?.len();
    eprintln!("mlx2gguf: записано {} ({:.2} GiB)", out_path.display(), sz as f64 / 2f64.powi(30));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip_of_dequant_value() {
        // значение, точно представимое в BF16 (scale 0.5, code 3, bias 1.0);
        // 8 слов = 64 значения = ровно одна группа (gs=64)
        let w = [0x3u32; 8];
        let s = [oqe_conv::f32_to_bf16(0.5)];
        let b = [oqe_conv::f32_to_bf16(1.0)];
        let sp = spec();
        let vals = oqe_conv::dequant_row(&w, &s, &b, &sp);
        assert_eq!(vals.len(), 64);
        let v = vals[0];
        let bf = oqe_conv::f32_to_bf16(v as f32);
        let back = oqe_conv::bf16_to_f32(bf);
        assert!((back as f64 - v).abs() < 1e-3, "{back} vs {v}");
    }

    #[test]
    fn merge_pair_format() {
        // [[a, b]] → "a b" — проверка формата без файловой системы
        let v = serde_json::json!([["Ġ", "Ġ"]]);
        let m = v.as_array().unwrap();
        let s = format!("{} {}", m[0][0].as_str().unwrap(), m[0][1].as_str().unwrap());
        assert_eq!(s, "Ġ Ġ");
    }
}
// debug
