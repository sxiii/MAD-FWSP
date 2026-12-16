//! gguf-dump — дамп списка тензоров GGUF через парсер MAD-Engine.
//! Запуск: gguf-dump <model.gguf> [--filter PREFIX] [--json out.json]

use anyhow::Result;
use serde_json::json;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().cloned().ok_or_else(|| {
        anyhow::anyhow!("usage: gguf-dump <model.gguf> [--filter P] [--json OUT]")
    })?;
    let mut filter = String::new();
    let mut json_out = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--filter" => {
                filter = args[i + 1].clone();
                i += 2;
            }
            "--json" => {
                json_out = Some(args[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }

    let model = gguf::Model::open(&path)?;
    let mut rows = Vec::new();
    for t in model.tensors() {
        if !filter.is_empty() && !t.name.starts_with(&filter) {
            continue;
        }
        rows.push(json!({
            "name": t.name,
            "dims": t.dims,          // dims[0] — внутреннее (строки)
            "ty": format!("{:?}", t.ty),
            "shard": t.shard,
        }));
    }
    let arch = model.kv("general.architecture").and_then(|v| match v {
        gguf::Value::Str(s) => Some(s.clone()),
        _ => None,
    });
    println!("arch: {:?}, tensors shown: {} / {}", arch, rows.len(), model.tensors().len());
    let out = json!({ "arch": arch, "tensors": rows });
    match json_out {
        Some(p) => {
            std::fs::write(&p, serde_json::to_string_pretty(&out)?)?;
            println!("written: {p}");
        }
        None => {
            for r in &rows {
                println!(
                    "{:<60.60} dims={:?} {:?} shard={}",
                    r["name"].as_str().unwrap(),
                    r["dims"],
                    r["ty"],
                    r["shard"]
                );
            }
        }
    }
    Ok(())
}