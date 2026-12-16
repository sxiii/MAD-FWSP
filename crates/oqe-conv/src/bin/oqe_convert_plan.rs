//! oqe-convert-plan — генерация и верификация плана конверсии LFO→GGUF.
//!
//! Запуск:
//!   oqe-convert-plan <lfo-dir> [--gguf <qwen4.gguf>] [--out plan.json]
//! Проверяет: (1) все источники плана существуют в LFO index;
//! (2) при --gguf: все цели покрывают реальные тензоры целевой модели.

use anyhow::{Context, Result};
use oqe_conv::mapping::{plan_all, plan_json};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(args.first().context("usage: oqe-convert-plan <lfo-dir>")?);
    let mut gguf_path: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--gguf" => { gguf_path = Some(PathBuf::from(&args[i+1])); i += 2; }
            "--out" => { out = Some(PathBuf::from(&args[i+1])); i += 2; }
            _ => i += 1,
        }
    }

    let index: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("model.safetensors.index.json"))?)?;
    let wm = index.get("weight_map").context("weight_map")?;
    let lfo_keys: BTreeSet<String> = wm.as_object().context("wm object")?
        .keys().cloned().collect();

    let plan = plan_all();
    let mut missing_sources = Vec::new();
    let mut targets: BTreeSet<String> = BTreeSet::new();
    for e in &plan {
        targets.insert(e.target.clone());
        for s in &e.sources {
            if !lfo_keys.contains(s) {
                missing_sources.push(s.clone());
            }
        }
    }

    println!("записей плана: {}", plan.len());
    println!("целей: {}", targets.len());
    if !missing_sources.is_empty() {
        println!("⚠️ источники не найдены в LFO ({}):", missing_sources.len());
        for m in missing_sources.iter().take(10) { println!("  {m}"); }
    } else {
        println!("✓ все источники существуют в LFO index");
    }

    if let Some(g) = &gguf_path {
        let model = gguf::Model::open(g)?;
        let gguf_names: BTreeSet<&str> = model.tensors().iter()
            .map(|t| t.name.as_str()).collect();
        let target_refs: BTreeSet<&str> = targets.iter().map(|t| t.as_str()).collect();
        let uncovered: Vec<&&str> = gguf_names.iter()
            .filter(|n| !target_refs.contains(*n) && !n.contains("per_layer_token_embd"))
            .collect();
        let extra: Vec<&String> = targets.iter()
            .filter(|t| !gguf_names.contains(&t.as_str())).collect();
        println!("GGUF-целей: {}, покрыто: {}", gguf_names.len(),
                 gguf_names.len() - uncovered.len());
        if !uncovered.is_empty() {
            println!("⚠️ непокрытые GGUF-тензоры ({}):", uncovered.len());
            for u in uncovered.iter().take(15) { println!("  {u}"); }
        }
        if !extra.is_empty() {
            println!("⚠️ цели вне GGUF ({}):", extra.len());
            for e in extra.iter().take(15) { println!("  {e}"); }
        }
        if uncovered.is_empty() && extra.is_empty() && missing_sources.is_empty() {
            println!("=== ПОЛНОЕ ПОКРЫТИЕ 1:1 ===");
        }
    }

    if let Some(o) = &out {
        std::fs::write(o, serde_json::to_string_pretty(&plan_json(&plan))?)?;
        println!("план записан: {}", o.display());
    }
    Ok(())
}
