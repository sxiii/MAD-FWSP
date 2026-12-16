//! oqe-check — E1-верификация декванта на РЕАЛЬНОМ чекпоинте.
//!
//! Демонизирует:
//!   * чтение safetensors (header + data-секция) через mmap;
//!   * decode выборочных тензоров (transformer 4/8-бит, n-gram 4-бит)
//!     с подтяткой QuantSpec из config.json;
//!   * статистику значений (min/max/mean/finite) — sanity против мусора;
//!   * round-trip byte-exact на N случайных строках каждого тензора.
//!
//! Запуск:
//!   oqe-check <dir-с-шардами> --config config.json [--rows 200] [--seed 7]

use anyhow::{bail, Context, Result};
use oqe_conv::{
    bf16_to_f64, dequant_row, encode_row, roundtrip_exact, Shard, u16s_from_bytes,
    words_from_bytes, QuantMode, QuantSpec,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// xorshift-PRNG (без зависимостей; seed фиксирован → детерминированный отчёт)
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn spec_from(e: &Value) -> Option<QuantSpec> {
    let bits = e.get("bits")?.as_u64()? as u8;
    let group_size = e.get("group_size")?.as_u64()? as usize;
    let mode = match e.get("mode").and_then(|m| m.as_str()) {
        Some("affine") | None => QuantMode::Affine,
        _ => return None,
    };
    Some(QuantSpec { bits, group_size, mode })
}

/// Спек тензора: per-key override ИЛИ defaults верхнего уровня quantization_config.
/// (Эксперты switch_mlp в LFO-58B покрыты только defaults: bits=2, gs=64 —
/// верифицировано(shape+статистикой) 2026-12-16.)
fn spec_for(config: &Value, key: &str) -> Option<QuantSpec> {
    let qc = config.get("quantization_config")?;
    let stem = key.strip_suffix(".weight").unwrap_or(key);
    if let Some(e) = qc.get(stem) {
        if let Some(sp) = spec_from(e) {
            return Some(sp);
        }
    }
    spec_from(qc) // defaults: bits/group_size/mode на верхнем уровне
}

fn check_tensor(
    shards: &[Shard],
    index: &BTreeMap<String, String>,
    key: &str,
    spec: &QuantSpec,
    rng: &mut Rng,
    n_rows: usize,
) -> Result<()> {
    let file = index.get(key).with_context(|| format!("{key} не в index"))?;
    let shard = shards
        .iter()
        .find(|s| s.path.file_name().unwrap() == file.as_str())
        .with_context(|| format!("шард {file} не открыт"))?;
    let entry = shard.header.get(key).context("тензор в header")?;
    assert_eq!(entry.dtype, "U32", "{key}: dtype {}", entry.dtype);
    // строки = prod(shape[:-1]); supported 2D и 3D ([experts, out, in_words])
    let row_count: usize = entry.shape[..entry.shape.len() - 1].iter().product();
    let words_per_row = *entry.shape.last().unwrap();
    let row_values = spec.row_values(words_per_row);

    // ключ scales/biases: "<stem>.scales"/"<stem>.biases"
    let stem = key.strip_suffix(".weight").unwrap_or(key);
    let scales_key = format!("{stem}.scales");
    let biases_key = format!("{stem}.biases");
    let scales_entry = shard.header.get(&scales_key).context("scales нет")?;
    assert_eq!(scales_entry.dtype, "BF16");
    let groups_per_row = *scales_entry.shape.last().unwrap();
    assert_eq!(
        groups_per_row * spec.group_size,
        row_values,
        "{key}: geometry mismatch (groups={groups_per_row}, gs={}, row_values={row_values})",
        spec.group_size
    );

    let mut stats = [f64::INFINITY, f64::NEG_INFINITY, 0.0, 0.0]; // min,max,sum,sumsq
    let mut rt_ok = 0usize;
    let mut rt_fail = 0usize;
    let mut nan_count = 0usize;

    for _ in 0..n_rows {
        let row = rng.below(row_count);
        let wb = shard.tensor_row_bytes(key, row)?;
        let sb = shard.tensor_row_bytes(&scales_key, row)?;
        let bb = shard.tensor_row_bytes(&biases_key, row)?;
        let words = words_from_bytes(wb);
        let scales = u16s_from_bytes(sb);
        let biases = u16s_from_bytes(bb);

        let decoded = dequant_row(&words, &scales, &biases, spec);
        for v in &decoded {
            if v.is_nan() {
                nan_count += 1;
                continue;
            }
            stats[0] = stats[0].min(*v);
            stats[1] = stats[1].max(*v);
            stats[2] += *v;
            stats[3] += v * v;
        }
        if roundtrip_exact(&words, &scales, &biases, spec) {
            rt_ok += 1;
        } else {
            rt_fail += 1;
        }
        // бонус: encode→decode повторного прохода стабилен?
        let re = encode_row(&decoded, &scales, &biases, spec);
        let dec2 = dequant_row(&re, &scales, &biases, spec);
        debug_assert!(dec2 == decoded || rt_fail > 0);
    }

    let mean = stats[2] / (n_rows as f64 * row_values as f64 - nan_count as f64);
    let var = (stats[3] / (n_rows as f64 * row_values as f64) - mean * mean).max(0.0);
    println!(
        "{key}\n  spec: {}-bit gs={} | rows={row_count} words/row={words_per_row} \
         groups/row={groups_per_row}\n  stats: min={:.4} max={:.4} mean={:.6} std={:.4} \
         nan={nan_count}\n  roundtrip: {rt_ok} ok / {rt_fail} fail из {n_rows}",
        spec.bits, spec.group_size, stats[0], stats[1], mean, var.sqrt()
    );
    if rt_fail > 0 {
        bail!("round-trip провален на {key}: {rt_fail} строк");
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut dir: Option<PathBuf> = None;
    let mut config_path: Option<PathBuf> = None;
    let mut n_rows = 200usize;
    let mut seed = 7u64;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                config_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--rows" => {
                n_rows = args[i + 1].parse()?;
                i += 2;
            }
            "--seed" => {
                seed = args[i + 1].parse()?;
                i += 2;
            }
            other => {
                dir = Some(PathBuf::from(other));
                i += 1;
            }
        }
    }
    let dir = dir.context("укажи папку с шардами")?;
    let config_path = config_path.context("--config")?;
    let config: Value =
        serde_json::from_str(&std::fs::read_to_string(config_path)?)?;

    // index
    let index_text =
        std::fs::read_to_string(dir.join("model.safetensors.index.json"))?;
    let index_v: Value = serde_json::from_str(&index_text)?;
    let mut index: BTreeMap<String, String> = BTreeMap::new();
    for (k, v) in index_v["weight_map"].as_object().context("weight_map")? {
        index.insert(k.clone(), v.as_str().unwrap().to_string());
    }

    // открываем шарды
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .map(|n| n.to_string_lossy().starts_with("model-") && n.to_string_lossy().ends_with(".safetensors"))
                .unwrap_or(false)
        })
        .collect();
    files.sort();
    let mut shards = Vec::new();
    for f in &files {
        shards.push(Shard::open(f)?);
    }
    println!("открыто шардов: {}", shards.len());

    // выборочные тензоры: 4-бит expert, 8-бит shared, attn, n-gram
    let picks = [
        // experts: defaults 2/64 (3D [256,512,128])
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight",
        "language_model.model.layers.39.mlp.switch_mlp.down_proj.weight",
        // shared expert: override 8/128
        "language_model.model.layers.0.mlp.shared_expert.gate_proj.weight",
        // full attention: override 8/64
        "language_model.model.layers.3.self_attn.o_proj.weight",
        // n-gram: override 4/32
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight",
        // MTP: override 4/64
        "mtp.layers.0.mlp.switch_mlp.gate_proj.weight",
    ];

    let mut rng = Rng(seed);
    let mut failures = Vec::new();
    for key in picks {
        if !index.contains_key(key) {
            println!("SKIP (нет в index): {key}");
            continue;
        }
        match spec_for(&config, key) {
            Some(spec) => {
                if let Err(e) = check_tensor(&shards, &index, key, &spec, &mut rng, n_rows) {
                    println!("FAIL: {e:#}");
                    failures.push(key.to_string());
                }
            }
            None => println!("SKIP (нет спека в config): {key}"),
        }
    }

    // глобальный sanity: bf16 scale из n-gram (ожидается 1.0)
    let gkey = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
    if let Some(sh) = shards.iter().find(|s| s.header.contains_key(gkey)) {
        let b = sh.tensor_bytes(gkey)?;
        let gs = bf16_to_f64(u16::from_le_bytes([b[0], b[1]]));
        println!("n-gram global_scale = {gs} (ожидается 1.0)");
        if gs != 1.0 {
            failures.push("global_scale".into());
        }
    }

    if failures.is_empty() {
        println!("\n=== oqe-check: ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ ===");
        Ok(())
    } else {
        bail!("провалы: {failures:?}");
    }
}