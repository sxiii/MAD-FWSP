//! plegg — CLI: extract / info / verify / row.
//!
//!   plegg extract <model.gguf> <out.plegg> [--chunk-mb N]
//!   plegg info    <table.plegg>
//!   plegg verify  <model.gguf> <table.plegg> [--sample N]
//!   plegg row     <table.plegg> <id> [--hex | --f32]

use anyhow::{Context, Result};
use plegg::{Sidecar, ROWS};
use std::path::Path;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("");
    match cmd {
        "extract" => {
            let (gguf, out) = (arg(&args, 1)?, arg(&args, 2)?);
            let chunk = arg_opt(&args, "--chunk-mb").and_then(|s| s.parse().ok()).unwrap_or(64);
            let h = plegg::extract(Path::new(&gguf), Path::new(&out), chunk)?;
            println!(
                "extracted {} rows × {} B -> {} (источник {} @ {})",
                h.row_count, h.row_bytes, out, h.source, h.src_row_offset
            );
        }
        "info" => {
            let path = arg(&args, 1)?;
            let sc = Sidecar::open(&path)?;
            println!(
                "plegg v{}: {} rows × {} B, источник {} @ {} ({} B)",
                sc.header.version, sc.header.row_count, sc.header.row_bytes,
                sc.header.source, sc.header.src_row_offset, sc.header.src_region_bytes
            );
        }
        "verify" => {
            let (gguf, sidecar) = (arg(&args, 1)?, arg(&args, 2)?);
            let sample = arg_opt(&args, "--sample").and_then(|s| s.parse().ok());
            verify(Path::new(&gguf), Path::new(&sidecar), sample)?;
        }
        "row" => {
            let (path, id) = (arg(&args, 1)?, arg(&args, 2)?);
            let id: u64 = id.parse().context("id строки")?;
            let sc = Sidecar::open(&path)?;
            let row = sc.row(id)?;
            if args.contains(&"--hex".to_string()) {
                println!("{}", row.iter().map(|b| format!("{b:02x}")).collect::<String>());
            } else {
                let v = plegg::dequant_row(row);
                let head: Vec<String> = v.iter().take(8).map(|x| format!("{x:.6}")).collect();
                println!("row {id}: {} значений, head = [{}]", v.len(), head.join(", "));
            }
        }
        other => anyhow::bail!("команда {other:?} (extract|info|verify|row)"),
    }
    Ok(())
}

fn arg(args: &[String], i: usize) -> Result<String> {
    args.get(i).cloned().with_context(|| format!("аргумент #{i} отсутствует"))
}

fn arg_opt(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

/// Полное побайтовое сравнение sidecar с областью строк GGUF;
/// `--sample N` — сверять каждую N-ю строку (быстрый аудит).
fn verify(gguf: &Path, sidecar_path: &Path, sample: Option<u64>) -> Result<()> {
    let model = gguf::Model::open(gguf)?;
    let t = model
        .tensor(plegg::TENSOR)
        .ok_or_else(|| anyhow::anyhow!("нет {} в GGUF", plegg::TENSOR))?;
    let sc = Sidecar::open(sidecar_path)?;
    anyhow::ensure!(
        sc.header.row_count == ROWS && sc.header.row_bytes == 80,
        "sidecar: {} rows × {} B — ожидалось {ROWS} × 80",
        sc.header.row_count,
        sc.header.row_bytes
    );
    let data = model.data(t); // mmap, страницы читаются при первом касании
    let row_bytes = t.row_byte_len();
    anyhow::ensure!(row_bytes == 80, "GGUF row_bytes={row_bytes}");
    let base = 32usize; // MFAQ-заголовок перед строками

    let step = sample.unwrap_or(1).max(1);
    let mut compared = 0u64;
    for r in (0..sc.header.row_count).step_by(step as usize) {
        let s = base + r as usize * 80;
        anyhow::ensure!(
            sc.row(r)? == &data[s..s + 80],
            "row {r}: sidecar != GGUF"
        );
        compared += 1;
    }
    println!("verify OK: {compared} строк сверены (шаг {step})");
    Ok(())
}