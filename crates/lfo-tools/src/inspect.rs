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

fn read_head(path: &Path) -> Result<Map<String, Value>> {
    let mut f = File::open(path)
        .with_context(|| format!("открыть {}", path.display()))?;
    let mut buf = vec![0u8; HEADER_CAP];
    let n = f.read(&mut buf)?;
    buf.truncate(n);
    parse_header(&buf).map(|(h, _)| h)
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

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut config_path: Option<PathBuf> = None;
    let mut from_log: Option<PathBuf> = None;
    let mut targets: Vec<PathBuf> = Vec::new();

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
            other => {
                targets.push(PathBuf::from(other));
                i += 1;
            }
        }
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
            headers.push((shard.clone(), read_head(&path)?));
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
                    headers.push((f.display().to_string(), read_head(&f)?));
                }
            } else {
                headers.push((t.display().to_string(), read_head(t)?));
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
