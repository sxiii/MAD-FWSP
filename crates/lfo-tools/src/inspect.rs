//! lfo-inspect — инвентаризация safetensors-чекпоинта LittleFluffyOwl-58B (Этап 0).
//!
//! Rust-порт tools/inspect_st.py (policy: весь код проекта на Rust).
//! Разбирает заголовки safetensors (локальные файлы, включая *.incomplete),
//! сверяет n-gram геометрию с config.json и печатает JSON-манифест.
//!
//! Запуск:
//!   lfo-inspect --config config.json <файл|папка|список-файлов>...
//!   lfo-inspect --config config.json --from-download-log <log>
//!     (берёт пути *.incomplete из лога `hf download` и читает их заголовки)

use anyhow::{bail, Context, Result};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

const HEADER_CAP: usize = 8 << 20; // заголовки шардов до ~4 MB, берём с запасом

fn parse_header(buf: &[u8]) -> Result<(Map<String, Value>, usize)> {
    if buf.len() < 8 {
        bail!("файл короче 8 байт");
    }
    let hlen = u64::from_le_bytes(buf[0..8].try_into()?) as usize;
    if buf.len() < 8 + hlen {
        bail!("заголовок safetensors обрезан (hlen={hlen}, файл={} B)", buf.len());
    }
    let header: Value = serde_json::from_slice(&buf[8..8 + hlen])
        .context("парсинг JSON-заголовка")?;
    let map = header.as_object().context("заголовок не object")?.clone();
    Ok((map, 8 + hlen))
}

fn read_head(path: &Path) -> Result<(Map<String, Value>, usize)> {
    let mut f = File::open(path)
        .with_context(|| format!("открыть {}", path.display()))?;
    let mut buf = vec![0u8; HEADER_CAP];
    let n = f.read(&mut buf)?;
    buf.truncate(n);
    parse_header(&buf)
}

fn dtype_bytes(dt: &str) -> usize {
    match dt {
        "F64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "I64" => 8,
        _ => 1, // U8, I8, BOOL, F8_*
    }
}

fn classify(key: &str) -> &'static str {
    if key.contains(".shards.") && key.contains("ngram") {
        if key.ends_with(".weight") {
            "ngram_weight"
        } else if key.ends_with(".scales") {
            "ngram_scales"
        } else if key.ends_with(".biases") {
            "ngram_biases"
        } else {
            "ngram_other"
        }
    } else if key.contains("weight_scale") {
        "global_scale"
    } else if key.contains("ngram_heads_vocab_sizes") || key.contains("ngram_heads_offsets") {
        "ngram_meta"
    } else if key.starts_with("mtp.") {
        "mtp"
    } else if key.contains("model.layers.") {
        "transformer"
    } else if key.contains("embed") || key.contains("lm_head") {
        "embed/head"
    } else {
        "other"
    }
}

fn analyze(headers: &[(String, Map<String, Value>)], config: Option<&Value>) -> Value {
    let tc = config
        .and_then(|c| c.get("text_config"))
        .or(config.map(|c| c.get("config")).flatten())
        .unwrap_or(&Value::Null);

    let mut cats: BTreeMap<&str, usize> = BTreeMap::new();
    let mut dtypes: BTreeMap<&str, usize> = BTreeMap::new();
    let mut nbytes: BTreeMap<&str, u64> = BTreeMap::new();
    let mut ngram_shapes: BTreeMap<&str, Vec<(usize, usize)>> = BTreeMap::new();

    for (_, header) in headers {
        for (key, entry) in header {
            if key == "__metadata__" {
                continue;
            }
            let cat = classify(key);
            *cats.entry(cat).or_default() += 1;
            let dt = entry.get("dtype").and_then(|v| v.as_str()).unwrap_or("?");
            *dtypes.entry(dt).or_default() += 1;
            let shape: Vec<usize> = entry
                .get("shape")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect())
                .unwrap_or_default();
            let n: usize = shape.iter().product();
            *nbytes.entry(cat).or_default() += (n as u64) * (dtype_bytes(dt) as u64);
            if cat.starts_with("ngram") && shape.len() == 2 {
                ngram_shapes
                    .entry(if key.ends_with(".weight") {
                        "weight"
                    } else if key.ends_with(".scales") {
                        "scales"
                    } else {
                        "biases"
                    })
                    .or_default()
                    .push((shape[0], shape[1]));
            }
        }
    }

    let total: usize = cats.values().sum();

    fn obj(items: impl IntoIterator<Item = (String, Value)>) -> Map<String, Value> {
        let mut m = Map::new();
        for (k, v) in items {
            m.insert(k, v);
        }
        m
    }

    let mut out = json!({
        "tensors_total": total,
        "categories": cats,
        "dtypes": dtypes,
        "bytes_by_category_GB": obj(nbytes
            .iter()
            .map(|(k, v)| (k.to_string(), json!((*v as f64 / 1e9 * 1000.0).round() / 1000.0)))),
        "ngram_shapes": obj(ngram_shapes
            .iter()
            .map(|(k, v)| {
                let mut uniq: Vec<_> = v.clone();
                uniq.sort();
                uniq.dedup();
                (k.to_string(), json!(uniq))
            })),
    });

    // сверка n-gram геометрии с config
    if !tc.is_null() {
        if let (Some(w), Some(s)) = (
            ngram_shapes.get("weight").and_then(|v| v.first()),
            ngram_shapes.get("scales").and_then(|v| v.first()),
        ) {
            let num = |k: &str| tc.get(k).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let ple = num("ple_embed_dim");
            let ngram_size = num("ngram_size");
            let hpn = num("heads_per_ngram");
            let ngram_heads = (ngram_size.saturating_sub(1)) * hpn;
            let (row_count, weight_words) = (w.0, w.1);
            let row_values = ple / ngram_heads.max(1);
            let group = row_values / s.1.max(1);
            let ok = row_values == weight_words * 8
                && s.0 == row_count
                && row_values % s.1 == 0;
            out["ngram_geometry"] = json!({
                "row_count": row_count,
                "weight_words": weight_words,
                "row_values": row_values,
                "groups_per_row": s.1,
                "group_size": group,
                "ngram_heads": ngram_heads,
                "expected_bytes_per_row": weight_words * 4 + s.1 * 2 * 2,
                "OK": ok,
            });
        }
    }
    out
}

/// Ищет `name` под `root` (не глубже 3 уровней, игнорирует .cache).
fn find_under(root: &Path, name: &str) -> Option<PathBuf> {
    fn walk(dir: &Path, depth: usize, name: &str) -> Option<PathBuf> {
        if depth > 3 {
            return None;
        }
        let rd = std::fs::read_dir(dir).ok()?;
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                if e.file_name() == ".cache" {
                    continue;
                }
                if let Some(hit) = walk(&p, depth + 1, name) {
                    return Some(hit);
                }
            } else if p.file_name()?.to_string_lossy() == name {
                return Some(p);
            }
        }
        None
    }
    walk(root, 0, name)
}

fn paths_from_download_log(log: &Path) -> Result<Vec<(String, PathBuf)>> {
    let text = std::fs::read_to_string(log)?;
    let mut out = Vec::new();
    for line in text.lines() {
        if !line.contains("Downloading 'model-") {
            continue;
        }
        // 'model-0000N-of-00006.safetensors' to '/abs/path'
        let parts: Vec<&str> = line.split('\'').collect();
        if parts.len() < 4 {
            continue;
        }
        out.push((parts[1].to_string(), PathBuf::from(parts[3])));
    }
    if out.is_empty() {
        bail!("в логе нет строк 'Downloading ...'");
    }
    Ok(out)
}

// ---- spot-check: decode → re-encode round-trip n-gram строк (byte-exact) ----

fn bf16_to_f32(w: u16) -> f32 {
    f32::from_bits((w as u32) << 16)
}

/// round-half-to-even до ближайшего целого (spec: roundTiesToEven).
fn round_ties_to_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && (r as i64) % 2 != 0 {
        r - x.signum()
    } else {
        r
    }
}

fn spot_check(dir: &Path, config: &Value) -> Result<()> {
    let tc = config.get("text_config").unwrap_or(config);
    let _ = tc;
    // index: key -> файл
    let index_text = std::fs::read_to_string(dir.join("model.safetensors.index.json"))?;
    let index: Value = serde_json::from_str(&index_text)?;
    let wmap = index.get("weight_map").context("нет weight_map")?;

    // заголовки всех шардов
    let mut headers: Vec<(PathBuf, Map<String, Value>)> = Vec::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .map(|n| n.to_string_lossy().starts_with("model-") && n.to_string_lossy().ends_with(".safetensors"))
                .unwrap_or(false)
        })
        .collect();
    files.sort();
    let mut bases: Vec<(PathBuf, usize)> = Vec::new();
    for f in files {
        let (h, base) = read_head(&f)?;
        bases.push((f.clone(), base));
        headers.push((f.clone(), h));
    }

    // найти prefix n-gram и head 0
    let mut prefix: Option<String> = None;
    for (_, h) in &headers {
        for k in h.keys() {
            if k.contains("ngram") && k.contains(".shards.0.") && k.ends_with(".weight") {
                prefix = Some(k.split(".shards.0.").next().unwrap().to_string());
                break;
            }
        }
        if prefix.is_some() {
            break;
        }
    }
    let prefix = prefix.context("n-gram prefix не найден")?;
    eprintln!("prefix: {prefix}");

    // global scale
    let gkey = headers
        .iter()
        .flat_map(|(_, h)| h.keys())
        .find(|k| k.contains("ngram") && k.ends_with("weight_scale"))
        .cloned()
        .or_else(|| {
            headers
                .iter()
                .flat_map(|(_, h)| h.keys())
                .find(|k| k.ends_with("weight_scale"))
                .cloned()
        })
        .context("global weight_scale не найден")?;
    let (gfile, gheader) = headers
        .iter()
        .find(|(_, h)| h.contains_key(&gkey))
        .context("шард global scale")?;
    let (gstart, gend) = range_of(gheader, &gkey)?;
    let gbase = bases.iter().find(|(p, _)| p == gfile).map(|(_, b)| *b).unwrap_or(0);
    let gbuf = read_range(gfile, gbase + gstart, gbase + gend)?;
    eprintln!("gfile={}", gfile.display());
    eprintln!("gbuf={} bytes: {:02x?} (range {gstart}..{gend})", gbuf.len(), &gbuf[..gbuf.len().min(8)]);
    let global_scale = bf16_to_f32(u16::from_le_bytes([gbuf[0], gbuf[1]])) as f64;
    eprintln!("global_scale: {global_scale}");

    // строки: head 0, row 0 / row_count-2 / row_count-1
    let row_count = {
        let k = format!("{prefix}.shards.0.weight");
        let shape = headers[0].1.get(&k).and_then(|e| e.get("shape"))
            .context("shape weight")?;
        shape[0].as_u64().unwrap() as usize
    };
    let mut all_ok = true;
    for (head, row) in [(0usize, 0usize), (0, row_count - 2), (0, row_count - 1)] {
        // читаем weight/scales/biases строки `row` по data_offsets
        let mut wbytes = Vec::new();
        let mut sbytes = Vec::new();
        let mut bbytes = Vec::new();
        for (suffix, out, per_row) in [
            ("weight", &mut wbytes, 64usize),
            ("scales", &mut sbytes, 8),
            ("biases", &mut bbytes, 8),
        ] {
            let key = format!("{prefix}.shards.{head}.{suffix}");
            let file = wmap.get(&key).and_then(|v| v.as_str())
                .with_context(|| format!("{key} не в weight_map"))?;
            let (_, header) = headers.iter()
                .find(|(p, _)| p.file_name().unwrap().to_string_lossy() == file)
                .context("шард по ключу")?;
            let (s, e) = range_of(header, &key)?;
            let base = bases.iter().find(|(p, _)| p.file_name().unwrap().to_string_lossy() == file)
                .map(|(_, b)| *b).unwrap_or(0);
            let buf = read_range(&dir.join(file), base + s, base + e)?;
            // строка fixed-size: смещение = row * (len / row_count)
            let row_bytes = buf.len() / row_count;
            assert_eq!(row_bytes, per_row, "{suffix}: row_bytes={row_bytes}");
            out.extend_from_slice(&buf[row * row_bytes..(row + 1) * row_bytes]);
        }
        // decode: 16 u32 слов; 4 группы по 4 слова (32 значения); nibble low-first
        let words: Vec<u32> = wbytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut decoded = Vec::with_capacity(128);
        for g in 0..4 {
            let sc = bf16_to_f32(u16::from_le_bytes([sbytes[g * 2], sbytes[g * 2 + 1]])) as f64;
            let bi = bf16_to_f32(u16::from_le_bytes([bbytes[g * 2], bbytes[g * 2 + 1]])) as f64;
            for w in &words[g * 4..g * 4 + 4] {
                for nib in 0..8 {
                    let q = ((w >> (nib * 4)) & 0xF) as f64;
                    decoded.push(sc * q + bi);
                }
            }
        }
        // re-encode: q' = clamp(round_even((v - b)/s), 0, 15), nibble low-first
        let mut reencoded = [0u32; 16];
        for g in 0..4 {
            let sc = bf16_to_f32(u16::from_le_bytes([sbytes[g * 2], sbytes[g * 2 + 1]])) as f64;
            let bi = bf16_to_f32(u16::from_le_bytes([bbytes[g * 2], bbytes[g * 2 + 1]])) as f64;
            for wi in 0..4 {
                let mut acc = 0u32;
                for nib in 0..8 {
                    let v = decoded[g * 32 + wi * 8 + nib];
                    let q = round_ties_to_even((v - bi) / sc).clamp(0.0, 15.0) as u32;
                    acc |= q << (nib * 4);
                }
                reencoded[g * 4 + wi] = acc;
            }
        }
        let reencoded_bytes: Vec<u8> = reencoded.iter().flat_map(|w| w.to_le_bytes()).collect();
        let ok = reencoded_bytes == wbytes;
        println!("head {head} row {row}: decode→re-encode {}", if ok { "BYTE-EXACT ✓" } else { "MISMATCH ✗" });
        if !ok {
            all_ok = false;
        }
    }
    if !all_ok {
        bail!("spot-check провален");
    }
    Ok(())
}

fn range_of(header: &Map<String, Value>, key: &str) -> Result<(usize, usize)> {
    let e = header.get(key).context("ключ в заголовке")?;
    let offs = e.get("data_offsets").and_then(|v| v.as_array()).context("data_offsets")?;
    Ok((offs[0].as_u64().unwrap() as usize, offs[1].as_u64().unwrap() as usize))
}

fn read_range(path: &Path, start: usize, end: usize) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(start as u64))?;
    let mut buf = vec![0u8; end - start];
    f.read_exact(&mut buf)?;
    Ok(buf)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut config_path: Option<PathBuf> = None;
    let mut from_log: Option<PathBuf> = None;
    let mut targets: Vec<PathBuf> = Vec::new();
    let mut do_spot_check = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                config_path = Some(PathBuf::from(args[i + 1].clone()));
                i += 2;
            }
            "--from-download-log" => {
                from_log = Some(PathBuf::from(args[i + 1].clone()));
                i += 2;
            }
            "--spot-check" => {
                do_spot_check = true;
                i += 1;
            }
            other => {
                targets.push(PathBuf::from(other));
                i += 1;
            }
        }
    }

    if do_spot_check {
        let dir = targets.first().cloned().context("--spot-check требует папку")?;
        let cfg_path = config_path.context("--spot-check требует --config")?;
        let cfg: Value = serde_json::from_str(&std::fs::read_to_string(cfg_path)?)?;
        return spot_check(&dir, &cfg);
    }

    let config = match &config_path {
        Some(p) => Some(serde_json::from_str(&std::fs::read_to_string(p)?)?),
        None => None,
    };

    let mut headers: Vec<(String, Map<String, Value>)> = Vec::new();
    if let Some(log) = &from_log {
        // локальная директория выгрузки: финальные файлы лежат там же, где log
        let local_dir = log.parent().unwrap_or(Path::new("."));
        for (shard, path) in paths_from_download_log(log)? {
            // докачавшийся шард переименован — ищем финальный файл рядом
            let path = if !path.exists() {
                find_under(local_dir, &shard).unwrap_or(path)
            } else {
                path
            };
            eprintln!("header: {}", path.display());
            headers.push((shard.clone(), read_head(&path)?.0));
        }
    } else if targets.is_empty() {
        bail!("укажите файлы/папки или --from-download-log");
    } else {
        for t in &targets {
            if t.is_dir() {
                let mut files: Vec<_> = std::fs::read_dir(t)?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| {
                        p.file_name()
                            .map(|n| n.to_string_lossy().starts_with("model-"))
                            .unwrap_or(false)
                    })
                    .collect();
                files.sort();
                for f in files {
                    headers.push((f.display().to_string(), read_head(&f)?.0));
                }
            } else {
                headers.push((t.display().to_string(), read_head(t)?.0));
            }
        }
    }

    let res = analyze(&headers, config.as_ref());
    println!("{}", serde_json::to_string_pretty(&res)?);
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parse_log_line() {
        let line = "Fetching: 0%|Downloading 'model-00002-of-00006.safetensors' to '/tmp/x.incomplete'";
        assert!(line.contains("Downloading 'model-"));
        let parts: Vec<&str> = line.split('\'').collect();
        assert_eq!(parts[1], "model-00002-of-00006.safetensors");
        assert_eq!(parts[3], "/tmp/x.incomplete");
    }
}
