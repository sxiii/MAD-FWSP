//! oqe-convert — байтовый конвертер LFO-58B → GGUF (AQ-типы) по плану mapping.rs.
//!
//! Ключевой факт (проверено, docs/TENSOR_MAPPING.md): физический layout
//! квантованных тензоров LFO уже совпадает с GGUF (k — внутреннее измерение,
//! e — внешнее), поэтому конверсия = relabel dims + composite-упаковка
//! (MFAQ-header + построчно [codes|scales|biases]; секционные промежуточные
//! блобы интерлизованы в aq_interleave), fusion по внешним осям = concat,
//! де-fuse = slice. Единственный межстрочный interleave — eh_proj (MTP).
//!
//! Запуск:
//!   oqe_convert <lfo-dir> --ref <qwen4.gguf> --config <lfo config.json> \
//!               --out <out.gguf> [--limit N] [--only PREFIX]

use anyhow::{bail, Context, Result};
use oqe_conv::gguf_write::{aq_header, aq_type_id, write_gguf, OutTensor};
use oqe_conv::mapping::{plan_all, PlanEntry, Transform};
use oqe_conv::{Shard, QuantSpec};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

struct Ctx {
    shards: Vec<Shard>,
    index: BTreeMap<String, String>,
    /// stem → QuantSpec (override или defaults из config.json)
    specs: BTreeMap<String, QuantSpec>,
}

fn load_specs(config_path: &Path) -> Result<BTreeMap<String, QuantSpec>> {
    let config: Value = serde_json::from_str(&std::fs::read_to_string(config_path)?)?;
    let qc = config.get("quantization_config").context("quantization_config")?;
    let defaults = QuantSpec {
        bits: qc.get("bits").and_then(|v| v.as_u64()).unwrap_or(4) as u8,
        group_size: qc.get("group_size").and_then(|v| v.as_u64()).unwrap_or(64) as usize,
        mode: oqe_conv::QuantMode::Affine,
    };
    let mut specs = BTreeMap::new();
    for (k, v) in qc.as_object().context("qc object")? {
        if let (Some(b), Some(g)) = (v.get("bits"), v.get("group_size")) {
            specs.insert(
                k.clone(),
                QuantSpec {
                    bits: b.as_u64().unwrap() as u8,
                    group_size: g.as_u64().unwrap() as usize,
                    mode: oqe_conv::QuantMode::Affine,
                },
            );
        }
    }
    // defaults сохраняем отдельно через маркерный ключ
    specs.insert("__defaults__".into(), defaults);
    Ok(specs)
}

impl Ctx {
    fn spec(&self, stem: &str) -> Result<QuantSpec> {
        if let Some(s) = self.specs.get(stem) {
            return Ok(*s);
        }
        Ok(*self.specs.get("__defaults__").context("defaults")?)
    }

    fn shard_for(&self, key: &str) -> Result<&Shard> {
        let file = self.index.get(key).with_context(|| format!("{key}: нет в index"))?;
        self.shards
            .iter()
            .find(|s| s.path.file_name().unwrap() == file.as_str())
            .with_context(|| format!("шард {file}"))
    }

    fn blob(&self, key: &str) -> Result<Vec<u8>> {
        Ok(self.shard_for(key)?.tensor_bytes(key)?.to_vec())
    }

    /// Composite AQ blob одного источника: секционно [hdr][weight][scales][biases]
    /// (интерлизовка по строкам — в aq_interleave на финальной сборке).
    fn aq_blob(&self, key: &str) -> Result<(Vec<u8>, QuantSpec, u32, u64)> {
        let stem = key.strip_suffix(".weight").unwrap_or(key);
        let spec = self.spec(stem)?;
        let shard = self.shard_for(key)?;
        let entry = shard.header.get(key).context("weight в header")?;
        let row_count: u64 = entry.shape[..entry.shape.len() - 1]
            .iter()
            .map(|x| *x as u64)
            .product();
        let row_words = *entry.shape.last().unwrap() as u32;
        let w = self.blob(key)?;
        let s = self.blob(&format!("{stem}.scales"))?;
        let b = self.blob(&format!("{stem}.biases"))?;
        let groups = s.len() / 2 / row_count as usize;
        anyhow::ensure!(
            groups * spec.group_size as usize == row_words as usize * (32 / spec.bits as usize),
            "{key}: geometry"
        );
        let hdr = aq_header(spec.bits as u32, spec.group_size as u32, row_words, row_count);
        let mut data = hdr.to_vec();
        data.extend_from_slice(&w);
        data.extend_from_slice(&s);
        data.extend_from_slice(&b);
        Ok((data, spec, row_words, row_count))
    }
}

fn bf16_bytes_to_f32(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len() * 2);
    for c in b.chunks(2) {
        let w = u16::from_le_bytes([c[0], c[1]]);
        out.extend_from_slice(&f32::from_bits((w as u32) << 16).to_le_bytes());
    }
    out
}

/// bf16 → f16 (round-nearest-even; точен, когда экспонента в диапазоне f16).
fn bf16_to_f16(b: u16) -> u16 {
    let f = f32::from_bits((b as u32) << 16);
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x7fffff;
    if exp == 255 {
        return sign | 0x7c00 | u16::from(man != 0) * 0x200;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00; // overflow → inf
    }
    if e > 0 {
        let mut m = man >> 13;
        let rem = man & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (m & 1) != 0) {
            m += 1;
        }
        let mut ee = e;
        if m == 0x400 {
            m = 0;
            ee += 1;
        }
        return sign | ((ee as u16) << 10) | (m as u16);
    }
    if e < -10 {
        return sign; // слишком мало → ±0
    }
    let full = man | 0x800000;
    let shift = (1 - e) as u32 + 13;
    let mut m = full >> shift;
    let rem = full & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    if rem > half || (rem == half && (m & 1) != 0) {
        m += 1;
    }
    sign | m as u16
}

fn bf16_bytes_to_f16(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len());
    for c in b.chunks(2) {
        let w = u16::from_le_bytes([c[0], c[1]]);
        out.extend_from_slice(&bf16_to_f16(w).to_le_bytes());
    }
    out
}

/// Сборка blob для записи плана.
fn build_blob(ctx: &Ctx, e: &PlanEntry) -> Result<Vec<u8>> {
    match &e.transform {
        Transform::NegExp => {
            // A_log → ssm_a = -exp(A_log) (конвенция ядра MAD-Engine, см. mapping.rs)
            let raw = ctx.blob(&e.sources[0])?;
            let f32b = bf16_bytes_to_f32(&raw);
            let mut out = Vec::with_capacity(f32b.len());
            for c in f32b.chunks(4) {
                let x = f32::from_le_bytes(c.try_into().unwrap());
                out.extend_from_slice(&(-x.exp()).to_le_bytes());
            }
            Ok(out)
        }
        Transform::Direct { .. } => {
            match e.quant {
                "aq2" | "aq4" | "aq8" => Ok(ctx.aq_blob(&e.sources[0])?.0),
                "f32" => {
                    let raw = ctx.blob(&e.sources[0])?;
                    // источники f32-целей в LFO — BF16
                    Ok(bf16_bytes_to_f32(&raw))
                }
                "f16" => {
                    let raw = ctx.blob(&e.sources[0])?;
                    Ok(bf16_bytes_to_f16(&raw))
                }
                other => bail!("{}: квант {other} не реализован", e.target),
            }
        }
        Transform::FuseRows { .. } => {
            // eh_proj — special case: interleave по внутреннему (k) измерению
            if e.target.contains("eh_proj") {
                anyhow::ensure!(e.sources.len() == 2);
                let (d1, spec1, rw1, rc1) = ctx.aq_blob(&e.sources[0])?;
                let (d2, spec2, rw2, rc2) = ctx.aq_blob(&e.sources[1])?;
                anyhow::ensure!(spec1.bits == spec2.bits && spec1.group_size == spec2.group_size && rw1 == rw2 && rc1 == rc2);
                let new_rw = rw1 * 2;
                let hdr = aq_header(spec1.bits as u32, spec1.group_size as u32, new_rw, rc1);
                let hw = d1.len() - 32; // размер weight-секции одного источника
                let hs = hw / 4; // scales+biases байт на строку / 4? нет:
                // строки: weight row = rw1*4 B; scales row = groups*2; biases row = groups*2
                let groups = spec1.group_size; // groups на строку = row_values/gs
                let row_values = rw1 as usize * (32 / spec1.bits as usize);
                let g_per_row = row_values / groups;
                let srow = g_per_row * 2;
                let wrow = rw1 as usize * 4;
                let w_total = wrow * rc1 as usize;
                let s_total = srow * rc1 as usize;
                let mut out = hdr.to_vec();
                for r in 0..rc1 as usize {
                    out.extend_from_slice(&d1[32 + r * wrow..32 + (r + 1) * wrow]);
                    out.extend_from_slice(&d2[32 + r * wrow..32 + (r + 1) * wrow]);
                }
                for r in 0..rc1 as usize {
                    let base = 32 + w_total;
                    out.extend_from_slice(&d1[base + r * srow..base + (r + 1) * srow]);
                    out.extend_from_slice(&d2[base + r * srow..base + (r + 1) * srow]);
                }
                for r in 0..rc1 as usize {
                    let base = 32 + w_total + s_total;
                    out.extend_from_slice(&d1[base + r * srow..base + (r + 1) * srow]);
                    out.extend_from_slice(&d2[base + r * srow..base + (r + 1) * srow]);
                }
                let _ = hs;
                return Ok(out);
            }
            // обычный fusion по внешним осям: weight-секции конкатом,
            // затем scales, затем biases
            let mut weights = Vec::new();
            let mut scales = Vec::new();
            let mut biases = Vec::new();
            let mut first = true;
            let mut row_count = 0u64;
            let mut spec = QuantSpec { bits: 4, group_size: 64, mode: oqe_conv::QuantMode::Affine };
            let mut row_words = 0u32;
            for src in &e.sources {
                let (d, sp, rw, rc) = ctx.aq_blob(src)?;
                if first {
                    spec = sp;
                    row_words = rw;
                    row_count = rc;
                    first = false;
                } else {
                    anyhow::ensure!(sp.bits == spec.bits && sp.group_size == spec.group_size && rw == row_words, "{}: fusion несовместим", e.target);
                    row_count += rc;
                }
                let hw = d.len() - 32;
                let wbytes = row_words as usize * 4 * rc as usize;
                weights.extend_from_slice(&d[32..32 + wbytes]);
                let rest = &d[32 + wbytes..];
                let half = rest.len() / 2;
                scales.extend_from_slice(&rest[..half]);
                biases.extend_from_slice(&rest[half..]);
            }
            let hdr = aq_header(spec.bits as u32, spec.group_size as u32, row_words, row_count);
            let mut out = hdr.to_vec();
            out.extend_from_slice(&weights);
            out.extend_from_slice(&scales);
            out.extend_from_slice(&biases);
            Ok(out)
        }
        Transform::Defuse { parts, .. } => {
            let (d, spec, row_words, row_count) = ctx.aq_blob(&e.sources[0])?;
            let (part_name, part_rows) = parts.first().context("part")?;
            let part_rows = *part_rows as u64;
            let _ = part_name;
            // q = строки 0..512, k = 512..640: определяем по target
            let start = if e.target.contains("indexer.k_proj") || e.target.contains("indexer.k_norm") {
                512u64
            } else {
                0
            };
            anyhow::ensure!(start + part_rows <= row_count, "{}: defuse范围", e.target);
            let hw = row_words as usize * 4;
            let groups = row_values_groups(&d, spec, row_words)?;
            let srow = groups * 2;
            let wbase = 32;
            let sbase = 32 + hw * row_count as usize;
            let bbase = sbase + srow * row_count as usize;
            let mut out = aq_header(spec.bits as u32, spec.group_size as u32, row_words, part_rows).to_vec();
            for r in start..start + part_rows {
                out.extend_from_slice(&d[wbase + r as usize * hw..wbase + (r + 1) as usize * hw]);
            }
            for r in start..start + part_rows {
                out.extend_from_slice(&d[sbase + r as usize * srow..sbase + (r + 1) as usize * srow]);
            }
            for r in start..start + part_rows {
                out.extend_from_slice(&d[bbase + r as usize * srow..bbase + (r + 1) as usize * srow]);
            }
            Ok(out)
        }
    }
}

fn row_values_groups(d: &[u8], spec: QuantSpec, row_words: u32) -> Result<usize> {
    let row_values = row_words as usize * (32 / spec.bits as usize);
    Ok(row_values / spec.group_size)
}

/// Flat-секционный MFAQ-блоб `[hdr][codes: rc·wrow][scales: rc·srow][biases: rc·srow]`
/// → построчно интерлизованный `[hdr] + rc × (wrow‖srow‖srow)`.
/// Контракт движка (vendor MAD-Engine): gguf::Model::rows даёт строку как
/// `header + r·row_bytes`, ядра w16_aq/unit_aq и CPU deq_aq читают
/// `[codes|scales|biases]` внутри строки. Все transform-ветки build_blob
/// собирают секционно — интерлизовка применяется один раз здесь.
fn aq_interleave(blob: &[u8]) -> Result<Vec<u8>> {
    let (bits, gs, row_words, row_count) = oqe_conv::gguf_write::parse_aq_header(&blob[..32])?;
    anyhow::ensure!(bits == 2 || bits == 4 || bits == 8, "MFAQ bits {bits}");
    let values_per_row = row_words as usize * (32 / bits as usize);
    anyhow::ensure!(
        values_per_row % gs as usize == 0,
        "MFAQ: {values_per_row} values не делится на gs {gs}"
    );
    let wrow = row_words as usize * 4;
    let srow = (values_per_row / gs as usize) * 2;
    let rc = row_count as usize;
    let w_total = wrow * rc;
    let s_total = srow * rc;
    anyhow::ensure!(
        blob.len() == 32 + w_total + 2 * s_total,
        "MFAQ: секции {} B, а блоб {} B",
        32 + w_total + 2 * s_total,
        blob.len()
    );
    let mut out = Vec::with_capacity(blob.len());
    out.extend_from_slice(&blob[..32]);
    for r in 0..rc {
        out.extend_from_slice(&blob[32 + r * wrow..32 + (r + 1) * wrow]);
        out.extend_from_slice(&blob[32 + w_total + r * srow..32 + w_total + (r + 1) * srow]);
        out.extend_from_slice(&blob[32 + w_total + s_total + r * srow..32 + w_total + s_total + (r + 1) * srow]);
    }
    Ok(out)
}

/// build_blob + обязательная интерлизовка AQ-блобов (см. aq_interleave).
fn build_blob_mq(ctx: &Ctx, e: &PlanEntry) -> Result<Vec<u8>> {
    let b = build_blob(ctx, e).with_context(|| format!("{}: build", e.target))?;
    if matches!(e.quant, "aq2" | "aq4" | "aq8") {
        aq_interleave(&b)
    } else {
        Ok(b)
    }
}

/// cursor по байтовому буферу для парсинга GGUF (verify-режим)
struct Cur<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn new(d: &'a [u8]) -> Self {
        Cur { d, p: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        anyhow::ensure!(self.p + n <= self.d.len(), "KV/directory: выход за буфер на {}", self.p);
        let s = &self.d[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        Ok(String::from_utf8_lossy(self.take(n as usize)?.try_into()?).to_string())
    }
    fn skip_value(&mut self) -> Result<()> {
        let t = self.u32()?;
        match t {
            0 | 1 | 7 => { self.take(1)?; }
            2 | 3 => { self.take(2)?; }
            4 | 5 | 6 => { self.take(4)?; }
            10 | 11 | 12 => { self.take(8)?; }
            8 => { let n = self.u64()?; self.take(n as usize)?; }
            9 => { let at = self.u32()?; let n = self.u64()?; for _ in 0..n { self.p0(at)?; } }
            other => anyhow::bail!("verify: неизвестный тип KV {other}"),
        }
        Ok(())
    }
    fn p0(&mut self, at: u32) -> Result<()> {
        // вложенный array: тип сохранён во внешнем вызове skip_value;
        // здесь at передаётся как тип элемента
        let t = at;
        match t {
            0 | 1 | 7 => { self.take(1)?; }
            2 | 3 => { self.take(2)?; }
            4 | 5 | 6 => { self.take(4)?; }
            10 | 11 | 12 => { self.take(8)?; }
            8 => { let n = self.u64()?; self.take(n as usize)?; }
            9 => { let n2 = self.u32()?; let n = self.u64()?; for _ in 0..n { self.p0(n2)?; } }
            other => anyhow::bail!("verify: неизвестный тип элемента {other}"),
        }
        Ok(())
    }
}

struct GgTensor {
    name: String,
    dims: Vec<u64>,
    ty: u32,
    data_off: u64,
}

fn parse_gguf(data: &[u8]) -> Result<(Vec<GgTensor>, u64)> {
    let mut c = Cur::new(data);
    anyhow::ensure!(c.take(4)? == b"GGUF", "не GGUF");
    let ver = c.u32()?;
    anyhow::ensure!(ver == 3, "ожидался GGUF v3, got {ver}");
    let n_tensors = c.u64()?;
    let n_kv = c.u64()?;
    let mut alignment = 32u64;
    for _ in 0..n_kv {
        let k = c.string()?;
        let t = c.u32()?;
        if k == "general.alignment" {
            alignment = match t {
                4 => c.u32()? as u64,
                10 | 12 => c.u64()?,
                _ => 32,
            };
            continue;
        }
        c.p0(t)?;
    }
    let mut out = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = c.string()?;
        let nd = c.u32()?;
        let mut dims = Vec::with_capacity(nd as usize);
        for _ in 0..nd {
            dims.push(c.u64()?);
        }
        let ty = c.u32()?;
        let off = c.u64()?;
        out.push(GgTensor { name, dims, ty, data_off: off });
    }
    let data_start = (c.p as u64).next_multiple_of(alignment);
    Ok((out, data_start))
}

fn verify(out_path: &Path, plan: &[PlanEntry], ctx: &Ctx) -> Result<()> {
    // mmap, а не read: файл ~26 GB, в RAM копировать его нельзя.
    let f = std::fs::File::open(out_path)?;
    let mm = unsafe { memmap2::Mmap::map(&f)? };
    let raw: &[u8] = &mm;
    let (tensors, data_start) = parse_gguf(&raw)?;
    let mut by_name: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for (i, t) in tensors.iter().enumerate() {
        by_name.insert(&t.name, i);
    }
    let mut ok = 0usize;
    let mut fail = 0usize;
    for e in plan {
        let Some(&i) = by_name.get(e.target.as_str()) else {
            println!("  MISSING {}", e.target);
            fail += 1;
            continue;
        };
        let off = (data_start + tensors[i].data_off) as usize;
        // конец = начало следующего тензора (данные идут подряд)
        let end = if i + 1 < tensors.len() {
            data_start + tensors[i + 1].data_off
        } else {
            raw.len() as u64
        } as usize;
        let got = &raw[off..end];
        let want = build_blob_mq(ctx, e).with_context(|| format!("{}: build", e.target))?;
        // сверяем префикс want (got обрезан выравниванием/следующим)
        let n = want.len().min(got.len());
        if got[..n] == want[..n] && got.len() >= want.len() {
            if matches!(e.quant, "aq2" | "aq4" | "aq8") {
                let (bits, gs, rw, rc) = oqe_conv::gguf_write::parse_aq_header(&got[..32])?;
                println!("  OK {} [{} gs={} rw={} rc={}]", e.target, bits, gs, rw, rc);
            } else {
                println!("  OK {} ({} B)", e.target, got.len());
            }
            ok += 1;
        } else {
            println!("  FAIL {} (got {} B, want {} B)", e.target, got.len(), want.len());
            fail += 1;
        }
    }
    println!("verify: {} OK, {} FAIL", ok, fail);
    anyhow::ensure!(fail == 0, "verify провален");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(args.first().context("usage: oqe_convert <lfo-dir> ...")?);
    let mut ref_gguf = None;
    let mut config = None;
    let mut out = None;
    let mut limit: Option<usize> = None;
    let mut only: Option<String> = None;
    let mut verify_only = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ref" => { ref_gguf = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--config" => { config = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--out" => { out = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--limit" => { limit = Some(args[i + 1].parse()?); i += 2; }
            "--only" => { only = Some(args[i + 1].clone()); i += 2; }
            "--verify" => { verify_only = true; i += 1; }
            _ => i += 1,
        }
    }
    if !verify_only {
        ref_gguf = Some(ref_gguf.context("--ref")?);
    }
    let config = config.context("--config")?;
    let out = out.context("--out")?;

    // контекст
    let index_v: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("model.safetensors.index.json"))?)?;
    let mut index = BTreeMap::new();
    for (k, v) in index_v["weight_map"].as_object().context("wm")? {
        index.insert(k.clone(), v.as_str().unwrap().to_string());
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().map(|n| n.to_string_lossy().ends_with(".safetensors") && n.to_string_lossy().starts_with("model-")).unwrap_or(false))
        .collect();
    files.sort();
    let shards: Vec<Shard> = files.iter().map(|f| Shard::open(f).unwrap()).collect();
    let specs = load_specs(&config)?;
    let ctx = Ctx { shards, index, specs };

    // план
    let plan: Vec<PlanEntry> = plan_all()
        .into_iter()
        .filter(|e| only.as_ref().map(|o| e.target.starts_with(o.as_str())).unwrap_or(true))
        .collect();
    let plan: Vec<PlanEntry> = match limit {
        Some(n) => plan.into_iter().take(n).collect(),
        None => plan,
    };

    println!("конвертируем записей: {}", plan.len());
    if verify_only {
        return verify(&out, &plan, &ctx);
    }
    let mut tensors = Vec::with_capacity(plan.len());
    let t0 = std::time::Instant::now();
    for (n, e) in plan.iter().enumerate() {
        let data = build_blob_mq(&ctx, e)
            .with_context(|| format!("{}: {}", e.target, e.sources[0]))?;
        // тип каталога — из ФАКТИЧНОЙ спеки конфига (MFAQ внутри blob атонарный);
        // строка кванта в плане — только подсказка/проверка
        let ty = if matches!(e.quant, "aq2" | "aq4" | "aq8") {
            let stem = e.sources[0].strip_suffix(".weight").unwrap_or(&e.sources[0]);
            let sp = ctx.spec(stem)?;
            let t = match sp.bits {
                2 => oqe_conv::gguf_write::AQ2,
                4 => oqe_conv::gguf_write::AQ4,
                8 => oqe_conv::gguf_write::AQ8,
                b => bail!("{}: unexpected bits {b}", e.target),
            };
            let want = match e.quant {
                "aq2" => 2,
                "aq4" => 4,
                _ => 8,
            };
            if want != sp.bits as u32 {
                println!("  NOTE {}: план говорит {}, конфиг — {} бит", e.target, e.quant, sp.bits);
            }
            t
        } else {
            aq_type_id(e.quant)?
        };
        tensors.push(OutTensor {
            name: e.target.clone(),
            dims: e.dims.iter().map(|x| *x as u64).collect(),
            ty,
            data,
        });
        if (n + 1) % 100 == 0 {
            println!("  {}/{}, {:.1}s", n + 1, plan.len(), t0.elapsed().as_secs_f32());
        }
    }

    // MAD-FWSP E2 ч.3: PLE-параметры LFO в KV вместо базовых + глобальный
    // масштаб n-gram таблицы.
    let ple = "language_model.model.layers.1.ple.ple_embedding";
    let mut kv_patch = Vec::new();
    for (src, kvkey) in [
        ("layer_multipliers", "qwen4exp.ple.layer_multipliers"),
        ("ngram_heads_offsets", "qwen4exp.ple.head_offsets"),
        ("ngram_heads_vocab_sizes", "qwen4exp.ple.head_vocab_sizes"),
    ] {
        let key = format!("{ple}.{src}");
        let sh = ctx.shard_for(&key)?;
        let raw = sh.tensor_bytes(&key)?;
        anyhow::ensure!(
            sh.header[&key].dtype == "I64",
            "{key}: ожидаем I64, а вот {} ",
            sh.header[&key].dtype
        );
        let vals: Vec<i64> = raw
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        kv_patch.push(oqe_conv::gguf_write::KvPatch::I64Array(kvkey.into(), vals));
    }
    let wsc = format!("{ple}.ngram_embedding.weight_scale");
    let wsc_raw = ctx.blob(&wsc)?;
    let global_scale = oqe_conv::bf16_to_f64(u16::from_le_bytes(
        wsc_raw[0..2].try_into().unwrap(),
    )) as f32;
    kv_patch.push(oqe_conv::gguf_write::KvPatch::F32(
        "mad.ple.global_scale".into(),
        global_scale,
    ));
    println!("  PLE KV: multipliers/offsets/vocab из чекпоинта, global_scale={global_scale}");

    // Бандленная n-gram таблица: 128 шардов → плоские 160 003 584 строки × 80 B
    // (AQ4 gs=32). Порядок = порядок шардов (map_row: head = row / 1_250_028).
    // Данные НЕ копятся в RAM: запись стримом по 100 MB после main-прохода.
    const NG_PARTS: u64 = 128;
    const NG_ROWS: u64 = 1_250_028;
    let ng_rows = NG_PARTS * NG_ROWS;
    let ng_bytes = ng_rows * 80 + 32;
    let ng_extra = Some((
        "per_layer_token_embd.weight",
        vec![128, ng_rows],
        oqe_conv::gguf_write::AQ4,
        ng_bytes,
    ));

    let ng_off = write_gguf(
        &out,
        ref_gguf.as_ref().unwrap().as_path(),
        &[
            ("general.name".into(), "LittleFluffyOwl-58B (MAD-FWSP conversion)".into()),
            ("general.file_type".into(), "1".into()),
            // переопределяем split-ключи эталона: наш файл — один шард
            ("split.count".into(), "1".into()),
            ("split.no".into(), "0".into()),
            ("split.tensors.count".into(), (tensors.len() + 1).to_string()),
        ],
        &kv_patch,
        &tensors,
        32,
        ng_extra,
    )?;
    let total: u64 = tensors.iter().map(|t| t.data.len() as u64).sum::<u64>() + ng_bytes;
    println!("записано {} (+ n-gram) ({} GB) → {}", tensors.len() + 1, total / 1_000_000_000, out.display());
    println!("время: {:.1}s", t0.elapsed().as_secs_f32());

    // Стрим n-gram таблицы по смещению из directory (пиковый RAM — буферы
    // одного шарда: 80 + 10 + 10 MB плюс interleave-буфер 100 MB).
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut wf = std::fs::OpenOptions::new().write(true).open(&out)?;
        wf.seek(SeekFrom::Start(ng_off))?;
        wf.write_all(&aq_header(4, 32, 16, ng_rows))?;
        let mut buf: Vec<u8> = Vec::with_capacity(NG_ROWS as usize * 80);
        for p in 0..NG_PARTS {
            let wk = format!("{ple}.ngram_embedding.shards.{p}.weight");
            let sk = format!("{ple}.ngram_embedding.shards.{p}.scales");
            let bk = format!("{ple}.ngram_embedding.shards.{p}.biases");
            let (w, s, b) = (ctx.blob(&wk)?, ctx.blob(&sk)?, ctx.blob(&bk)?);
            anyhow::ensure!(
                w.len() as u64 == NG_ROWS * 64
                    && s.len() as u64 == NG_ROWS * 8
                    && b.len() as u64 == NG_ROWS * 8,
                "n-gram шард {p}: неожиданные размеры {}/{}/{}",
                w.len(),
                s.len(),
                b.len()
            );
            buf.clear();
            for r in 0..NG_ROWS {
                let (a, c) = ((r * 64) as usize, ((r + 1) * 64) as usize);
                let (d, e) = ((r * 8) as usize, ((r + 1) * 8) as usize);
                buf.extend_from_slice(&w[a..c]);
                buf.extend_from_slice(&s[d..e]);
                buf.extend_from_slice(&b[d..e]);
            }
            wf.write_all(&buf)?;
            if (p + 1) % 32 == 0 {
                println!("  n-gram: {}/128 шардов, {:.1}s", p + 1, t0.elapsed().as_secs_f32());
            }
        }
        wf.flush()?;
    }
    println!("n-gram таблица: [128, {ng_rows}] AQ4 gs=32 ({} GB)", ng_bytes / 1_000_000_000);
    Ok(())
}