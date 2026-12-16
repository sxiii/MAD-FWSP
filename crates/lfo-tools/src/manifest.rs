//! lfo-manifest — E5: детерминированный манифест SHA-256 конвертированных
//! артефактов.
//!
//!   lfo-manifest ФАЙЛ... [--out JSON] [--md ФАЙЛ] [--note ТЕКСТ]
//!
//! Свойства детерминизма:
//!   * записи отсортированы по пути;
//!   * нет временных меток (одни и те же артефакты → байт-в-байт тот же
//!     манифест);
//!   * sha256 потоково (8 MiB чанки) — произвольный размер файла.
//!
//! JSON-схема (стабильная):
//!   { "format": 1, "generator": "lfo-manifest", "note": "...",
//!     "artifacts": [ { "path": "...", "bytes": N, "sha256": "..." }, ... ] }
//!
//! Путь нормализуется: `$HOME/...` → `~/...` (переносимость между
//! машинами при одинаковом layout).

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};

const CHUNK: usize = 8 * 1024 * 1024;

fn sha256_file(path: &Path) -> Result<(String, u64)> {
    let mut f = std::fs::File::open(path)
        .with_context(|| format!("открыть {}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; CHUNK];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        total += n as u64;
    }
    let mut hex = String::with_capacity(64);
    for b in h.finalize() {
        use std::fmt::Write;
        let _ = write!(hex, "{b:02x}");
    }
    Ok((hex, total))
}

fn normalize(path: &Path) -> String {
    if let Ok(home) = std::env::var("HOME") {
        if let Ok(rel) = path.strip_prefix(&home) {
            return format!("~/{}", rel.display());
        }
    }
    path.display().to_string()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // индексный разбор: опции --out/--md/--note съедают своё значение,
    // остальное (без "--") — файлы.
    const OPTS: [&str; 3] = ["--out", "--md", "--note"];
    let mut files: Vec<PathBuf> = Vec::new();
    let mut opts: Vec<(String, String)> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if OPTS.contains(&a.as_str()) {
            let v = args.get(i + 1).with_context(|| format!("{a} требует значение"))?;
            opts.push((a.clone(), v.clone()));
            i += 2;
        } else {
            anyhow::ensure!(
                !a.starts_with("--"),
                "неизвестная опция {a}"
            );
            files.push(PathBuf::from(a));
            i += 1;
        }
    }
    anyhow::ensure!(!files.is_empty(), "укажите хотя бы один файл");
    let arg = |name: &str| -> Option<String> {
        opts.iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.clone())
    };

    let mut entries: Vec<serde_json::Value> = Vec::new();
    for p in &files {
        let (sha, bytes) = sha256_file(p)?;
        eprintln!("{} {} {}", normalize(p), bytes, sha);
        entries.push(serde_json::json!({
            "path": normalize(p),
            "bytes": bytes,
            "sha256": sha,
        }));
    }
    // детерминизм: сортировка по пути
    entries.sort_by(|a, b| {
        a["path"].as_str().unwrap_or("").cmp(b["path"].as_str().unwrap_or(""))
    });

    let manifest = serde_json::json!({
        "format": 1,
        "generator": "lfo-manifest",
        "note": arg("--note").unwrap_or_default(),
        "artifacts": entries,
    });

    if let Some(out) = arg("--out") {
        let s = serde_json::to_string_pretty(&manifest)?;
        std::fs::write(&out, s + "\n")
            .with_context(|| format!("записать {out}"))?;
        eprintln!("JSON → {out}");
    }
    if let Some(md) = arg("--md") {
        let mut s = String::new();
        s.push_str("# ARTIFACT MANIFEST — конвертированные артефакты\n\n");
        if let Some(note) = arg("--note") {
            s.push_str(&format!("> {note}\n\n"));
        }
        s.push_str("| Артефакт | Байты | SHA-256 |\n|---|---:|---|\n");
        let total: u64 = entries.iter().map(|e| e["bytes"].as_u64().unwrap_or(0)).sum();
        for e in &entries {
            s.push_str(&format!(
                "| `{}` | {} | `{}` |\n",
                e["path"].as_str().unwrap_or("?"),
                e["bytes"].as_u64().unwrap_or(0),
                e["sha256"].as_str().unwrap_or("?"),
            ));
        }
        s.push_str(&format!("\n**Итого:** {} артефактов, {} байт ({:.2} GiB)\n",
            entries.len(), total, total as f64 / 2f64.powi(30)));
        let mut f = std::fs::File::create(&md)?;
        f.write_all(s.as_bytes())?;
        eprintln!("MD → {md}");
    }
    // без --out/--md — просто печать JSON в stdout
    if arg("--out").is_none() && arg("--md").is_none() {
        println!("{}", serde_json::to_string_pretty(&manifest)?);
    }
    Ok(())
}