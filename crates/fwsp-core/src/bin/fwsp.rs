//! fwsp — CLI: dry-run / apply / revert / list / audit над plan-файлом.
//!
//! Plan JSON (его позже генерирует E4 AuxModel-триггер; руками тоже можно):
//! ```json
//! {
//!   "target": {
//!     "path": "aux-embed.bin",
//!     "weight_offset": 0, "weight_stride": 512,
//!     "scales_offset": 20480, "scales_stride": 32,
//!     "biases_offset": 40960, "biases_stride": 32,
//!     "row_count": 151936
//!   },
//!   "turn_id": "turn-0001",
//!   "ops": [
//!     { "row": 123, "donor_row": 456, "blend": 0.02, "mode": "blend" },
//!     { "row": 789, "mode": "repel", "donor_row": 321, "blend": 0.02 },
//!     { "row": 1000, "mode": "fit" }
//!   ]
//! }
//! ```
//!
//! Apply по умолчанию выключен (dry-run): нужно явное `--apply` и не
//! `FWSP_AUTO_APPLY=0`.

use anyhow::{Context, Result};
use fwsp_core::apply::{self, Mode, Op, Target};
use fwsp_core::journal::Journal;
use serde::Deserialize;
use std::path::PathBuf;

#[derive(Deserialize)]
struct PlanOp {
    row: u64,
    #[serde(default)]
    donor_row: Option<u64>,
    #[serde(default = "def_blend")]
    blend: f64,
    #[serde(default = "def_mode")]
    mode: String,
    #[serde(default)]
    values: Option<Vec<f64>>,
}

fn def_blend() -> f64 {
    0.02
}
fn def_mode() -> String {
    "blend".into()
}

#[derive(Deserialize)]
struct PlanTarget {
    path: String,
    // для aux-планов смещения не нужны — вычисляются из safetensors-заголовка
    #[serde(default)]
    weight_offset: u64,
    #[serde(default)]
    weight_stride: u64,
    #[serde(default)]
    scales_offset: u64,
    #[serde(default)]
    scales_stride: u64,
    #[serde(default)]
    biases_offset: u64,
    #[serde(default)]
    biases_stride: u64,
    #[serde(default)]
    row_count: u64,
}

#[derive(Deserialize)]
struct Plan {
    target: PlanTarget,
    turn_id: String,
    ops: Vec<PlanOp>,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("fwsp <dry-run|apply|revert|list|audit> <plan-or-journal> [--journal <path>]");
        std::process::exit(2);
    }
    let cmd = args[1].as_str();
    let arg = args.get(2).cloned().context("аргумент")?;
    let jarg = args
        .iter()
        .position(|a| a == "--journal")
        .and_then(|i| args.get(i + 1).cloned())
        .unwrap_or_else(|| default_journal(&arg));

    match cmd {
        // aux-turn: конец хода → ≤16 ops (Blend/Repel через Donor_Target mean)
        // → план-JSON для `fwsp aux` (dry) / `fwsp aux-apply`.
        "aux-turn" => {
            let tokens_s = arg_opt(&args, "--tokens").context("--tokens id,id,...")?;
            let token_ids: Vec<u32> = tokens_s
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<u32>().context("token id не число"))
                .collect::<Result<Vec<_>>>()?;
            anyhow::ensure!(!token_ids.is_empty(), "--tokens пуст");
            let prefix = arg_opt(&args, "--prefix");
            let blend: f64 = arg_opt(&args, "--blend")
                .map(|s| s.parse().context("blend не число"))
                .transpose()?
                .unwrap_or(fwsp_core::auxturn::BLEND_AUTO);
            let loop_detected = args.iter().any(|a| a == "--loop");
            let turn = fwsp_core::auxturn::plan_aux_turn(
                std::path::Path::new(&arg),
                prefix.as_deref(),
                &token_ids,
                loop_detected,
                blend,
            )?;
            eprintln!(
                "aux-turn: selected={}, ops={}, loop={loop_detected}, blend={blend}, skipped={}",
                turn.selected, turn.ops.len(), turn.skipped.len()
            );
            for (id, why) in &turn.skipped {
                eprintln!("  skip id {id}: {why}");
            }
            let plan = serde_json::json!({
                "target": { "path": arg },
                "turn_id": format!("aux-turn-{}", std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)),
                "loop_detected": loop_detected,
                "ops": turn.ops.iter().map(|o| serde_json::json!({
                    "row": o.row,
                    "donor_row": o.donor_row,
                    "blend": o.blend,
                    "mode": "values",
                    "values": o.values,
                })).collect::<Vec<_>>(),
            });
            println!("{}", serde_json::to_string_pretty(&plan)?);
        }
        // canary: snapshot/compare контрольных промптов до и после FWSP
        "canary" => {
            let sub = args.get(2).cloned().context("canary <snapshot|compare>")?;
            let url = arg_opt(&args, "--url").unwrap_or("http://127.0.0.1:18091".into());
            let prompts_f = arg_opt(&args, "--prompts").context("--prompts FILE")?;
            let prompts: Vec<String> = std::fs::read_to_string(&prompts_f)?
                .lines()
                .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
                .map(String::from)
                .collect();
            anyhow::ensure!(!prompts.is_empty(), "пустой список промптов");
            let max_tokens: u32 = arg_opt(&args, "--max-tokens")
                .and_then(|s| s.parse().ok())
                .unwrap_or(64);
            match sub.as_str() {
                "snapshot" => {
                    let out = arg_opt(&args, "--out").context("--out FILE")?;
                    let snaps = fwsp_core::canary::snapshot(&url, &prompts, max_tokens)?;
                    std::fs::write(&out, serde_json::to_string_pretty(&snaps)?)?;
                    println!("canary snapshot: {} промптов -> {out}", snaps.len());
                }
                "compare" => {
                    let base_f = arg_opt(&args, "--base").context("--base FILE")?;
                    let base: Vec<String> = serde_json::from_str(&std::fs::read_to_string(&base_f)?)?;
                    anyhow::ensure!(base.len() == prompts.len(), "длина baseline != списку промптов");
                    let cur = fwsp_core::canary::snapshot(&url, &prompts, max_tokens)?;
                    let diffs = fwsp_core::canary::compare(&base, &cur);
                    let mut drift = 0;
                    for (i, same, pos) in &diffs {
                        if *same {
                            println!("prompt {i}: identical");
                        } else {
                            drift += 1;
                            println!("prompt {i}: DRIFT at char {:?}", pos);
                        }
                    }
                    println!("canary: {}/{} промптов совпало", diffs.len() - drift, diffs.len());
                    if drift > 0 {
                        std::process::exit(1);
                    }
                }
        other => anyhow::bail!("canary {other} (snapshot|compare)"),
            }
        }
        // plegg-адаптер: plan.target.path — файл *.plegg, ops те же
        "ple" | "ple-apply" => {
            let plan: Plan = serde_json::from_str(&std::fs::read_to_string(&arg)?)?;
            let t = fwsp_core::inter::plegg_target(std::path::Path::new(&plan.target.path))?;
            let j = Journal::open(&jarg)?;
            let ops = plan
                .ops
                .iter()
                .map(|o| fwsp_core::apply::Op {
                    row: o.row,
                    donor_row: o.donor_row,
                    blend: o.blend,
                    mode: match o.mode.as_str() {
                        "blend" => fwsp_core::apply::Mode::Blend,
                        "repel" => fwsp_core::apply::Mode::Repel,
                        "values" => fwsp_core::apply::Mode::Values,
                        m => {
                            eprintln!("ple: режим {m} не поддерживается (blend|repel|values)");
                            std::process::exit(2);
                        }
                    },
                    values: o.values.clone(),
                })
                .collect::<Vec<_>>();
            let rep = fwsp_core::inter::run_ple_turn(
                &t,
                &j,
                &ops,
                &plan.turn_id,
                cmd == "ple-apply",
            )?;
            for out in &rep.outcomes {
                println!("{out:?}");
            }
            println!(
                "ple {}: {} ops, journal={}",
                plan.turn_id,
                rep.outcomes.len(),
                jarg
            );
        }
        // ple-turn (E4-оркестрация): токены закончившегося хода →
        // loopguard::find_fuzzy_loop → ≤16 PLE-строк (auxturn-контракт:
        // равномерный сэмпл + dedup + донор=среднее others) → план-JSON
        // для `fwsp ple` (dry) / `fwsp ple-apply`.
        "ple-turn" => {
            let tokens_s = arg_opt(&args, "--tokens").context("--tokens id,id,...")?;
            let token_ids: Vec<u32> = tokens_s
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<u32>().context("token id не число"))
                .collect::<Result<Vec<_>>>()?;
            anyhow::ensure!(!token_ids.is_empty(), "--tokens пуст");
            let blend: f64 = arg_opt(&args, "--blend")
                .map(|s| s.parse().context("blend не число"))
                .transpose()?
                .unwrap_or(fwsp_core::auxturn::BLEND_AUTO);
            // Детект: по умолчанию loopguard по токенам; --loop форсирует
            // repel; --no-loop отключает детект (blend-режим).
            let loop_detected = if args.iter().any(|a| a == "--loop") {
                true
            } else if args.iter().any(|a| a == "--no-loop") {
                false
            } else {
                loopguard::find_fuzzy_loop(&token_ids)
            };
            let plegg = std::path::Path::new(&arg);
            let sc = plegg::Sidecar::open(plegg)
                .with_context(|| format!("plegg {}", plegg.display()))?;
            let row_count = sc.header.row_count as usize;
            let row_bytes = sc.header.row_bytes as usize;
            let decode = |row: u32| -> Result<Vec<f64>> {
                let bytes = sc.row(row as u64)?;
                Ok(plegg::dequant_row(&bytes[..row_bytes])
                    .into_iter()
                    .map(|v| v as f64)
                    .collect())
            };
            // Выбор строк: --model <gguf> — отображение PLE движка
            // (plemap: хеш пары/тройки токенов → 16 строк на позицию).
            //   --loop: позиции повторённых n-gram-окон («территория лупа»,
            //     2-е и последующие вхождения), round-robin по heads —
            //     tail-first не берём: хвост = конец текста, луп живёт в
            //     середине (демо №2 2026-12-17: 16 ops по хвосту → вывод
            //     побайтово идентичен).
            //   без --loop: tail-first по хвосту контекста.
            // Без флага — легаси «id токена = номер строки»: такие строки
            // декодер не собирает (таблица — хеш n-gram-контекстов), nudge
            // мимо; см. docs модуля plemap.
            let (rows_sel, skipped_sel): (Vec<u32>, Vec<(u32, String)>) =
                if let Some(mp) = arg_opt(&args, "--model") {
                    let pcfg = fwsp_core::plemap::PleCfg::from_gguf(std::path::Path::new(&mp))
                        .context("--model: PLE-конфиг")?;
                    let per_pos = fwsp_core::plemap::rows_for_sequence(&pcfg, &token_ids);
                    let positions = if loop_detected {
                        fwsp_core::plemap::loop_positions(&token_ids, 4)
                    } else {
                        Vec::new()
                    };
                    let sel = fwsp_core::plemap::select_rows(
                        &per_pos,
                        &positions,
                        fwsp_core::auxturn::MAX_SELECTED,
                    );
                    let mut rows_sel: Vec<u32> = Vec::new();
                    let mut skipped: Vec<(u32, String)> = Vec::new();
                    for r in sel {
                        if (r as usize) < row_count {
                            let r32 = r as u32;
                            if !rows_sel.contains(&r32) {
                                rows_sel.push(r32);
                            }
                        } else if skipped.len() < 16 {
                            skipped.push((r as u32, format!("row >= row_count {row_count}")));
                        }
                    }
                    (rows_sel, skipped)
                } else {
                    let ids: Vec<u32> = token_ids
                        .iter()
                        .copied()
                        .take(fwsp_core::auxturn::MAX_SEQUENCE)
                        .collect();
                    let mut rows_sel: Vec<u32> = Vec::new();
                    let mut skipped: Vec<(u32, String)> = Vec::new();
                    for &p in &fwsp_core::auxturn::select_positions(ids.len()) {
                        let id = ids[p];
                        if (id as usize) < row_count {
                            if !rows_sel.contains(&id) {
                                rows_sel.push(id);
                            }
                        } else if skipped.len() < 16 {
                            skipped.push((id, format!("id >= row_count {row_count}")));
                        }
                    }
                    (rows_sel, skipped)
                };
            let mut turn =
                fwsp_core::auxturn::plan_from_rows(&decode, &rows_sel, loop_detected, blend)?;
            turn.skipped = skipped_sel;
            // Экспериментальный усижитель: value *= scale (для тестов
            // «доходит ли возмущение до logits»; по умолчанию 1.0).
            let scale: f64 = arg_opt(&args, "--scale")
                .map(|s| s.parse().context("--scale не число"))
                .transpose()?
                .unwrap_or(1.0);
            if scale != 1.0 {
                for op in &mut turn.ops {
                    if let Some(v) = &mut op.values {
                        for x in v.iter_mut() {
                            *x *= scale;
                        }
                    }
                }
            }
            eprintln!(
                "ple-turn: loop_detected={loop_detected}, selected={}, ops={}, blend={blend}, skipped={}",
                turn.selected, turn.ops.len(), turn.skipped.len()
            );
            let plan = serde_json::json!({
                "target": { "path": arg },
                "turn_id": format!("ple-turn-{}", std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)),
                "loop_detected": loop_detected,
                "ops": turn.ops.iter().map(|o| serde_json::json!({
                    "row": o.row,
                    "donor_row": o.donor_row,
                    "blend": o.blend,
                    "mode": "values",
                    "values": o.values,
                })).collect::<Vec<_>>(),
            });
            println!("{}", serde_json::to_string_pretty(&plan)?);
        }
        // AuxModel-адаптер (E4a): safetensors embed-таблицы, plan.target.path
        // — путь к model.safetensors; смещения вычисляются из заголовка
        "aux" | "aux-apply" => {
            let plan: Plan = serde_json::from_str(&std::fs::read_to_string(&arg)?)?;
            let (t, prefix) =
                fwsp_core::aux::aux_target(std::path::Path::new(&plan.target.path), None)?;
            eprintln!(
                "aux: {prefix}.weight U32 [{} x 128], 512 B/строка, gs=64",
                t.row_count
            );
            let j = Journal::open(&jarg)?;
            let ops = plan
                .ops
                .iter()
                .map(|o| Op {
                    row: o.row,
                    donor_row: o.donor_row,
                    blend: o.blend,
                    mode: match o.mode.as_str() {
                        "blend" => Mode::Blend,
                        "repel" => Mode::Repel,
                        "values" => Mode::Values,
                        "fit" => Mode::Fit,
                        m => {
                            eprintln!("aux: неизвестный режим: {m}");
                            std::process::exit(2);
                        }
                    },
                    values: o.values.clone(),
                })
                .collect::<Vec<_>>();
            let auto = cmd == "aux-apply";
            let rep = apply::run_turn(
                &t,
                &j,
                &ops,
                &plan.turn_id,
                auto,
                &fwsp_core::nudge::lfo_spec(),
            )?;
            for out in &rep.outcomes {
                println!("{out:?}");
            }
            let applied = rep
                .outcomes
                .iter()
                .filter(|o| matches!(o, apply::Outcome::Applied(_)))
                .count();
            println!(
                "aux {}: applied={applied} ({} ops, {}={})",
                plan.turn_id,
                rep.outcomes.len(),
                if auto { "apply" } else { "dry-run" },
                jarg
            );
        }
        // read-only проба чекпоинта: fwsp aux-probe <model.safetensors> [--prefix P] [--sample N]
        "aux-probe" => {
            let sample: usize = arg_opt(&args, "--sample")
                .and_then(|s| s.parse().ok())
                .unwrap_or(64);
            let prefix = arg_opt(&args, "--prefix");
            let rep = fwsp_core::aux::probe(std::path::Path::new(&arg), prefix.as_deref(), sample)?;
            println!(
                "{}: prefix={} rows={} precheck {}/{} ok",
                arg, rep.prefix, rep.row_count, rep.ok, rep.checked
            );
            for (row, why) in &rep.skips {
                println!("  skip row {row}: {why}");
            }
        }
        "dry-run" | "apply" => {
            let plan: Plan = serde_json::from_str(&std::fs::read_to_string(&arg)?)?;
            let t = target(&plan.target);
            let j = Journal::open(&jarg)?;
            let ops = plan
                .ops
                .iter()
                .map(|o| Op {
                    row: o.row,
                    donor_row: o.donor_row,
                    blend: o.blend,
                    mode: match o.mode.as_str() {
                        "blend" => Mode::Blend,
                        "repel" => Mode::Repel,
                        "values" => Mode::Values,
                        "fit" => Mode::Fit,
                        m => {
                            eprintln!("неизвестный режим: {m}");
                            std::process::exit(2);
                        }
                    },
                    values: o.values.clone(),
                })
                .collect::<Vec<_>>();
            let auto = cmd == "apply";
            let rep = apply::run_turn(&t, &j, &ops, &plan.turn_id, auto, &fwsp_core::nudge::lfo_spec())?;
            for out in &rep.outcomes {
                println!("{out:?}");
            }
            let applied = rep.outcomes.iter().filter(|o| matches!(o, apply::Outcome::Applied(_))).count();
            println!(
                "turn {}: applied={applied} ({} ops, {}={})",
                rep.turn_id,
                rep.outcomes.len(),
                if auto { "apply" } else { "dry-run" },
                jarg
            );
        }
        "revert" => {
            // аргумент — любой файл цели; фильтры через --turn
            let turn = args
                .iter()
                .position(|a| a == "--turn")
                .and_then(|i| args.get(i + 1).cloned());
            // target читаем из plan-файла рядом? revert живёт от журнала:
            // нужен target-путь — берём из первой applied-записи журнала.
            let j = Journal::open(&jarg)?;
            let loaded = j.load()?;
            let path = loaded
                .records
                .values()
                .next()
                .map(|(r, _)| PathBuf::from(&r.file))
                .context("журнал пуст — нечего откатывать")?;
            let t = Target {
                path: path.to_string_lossy().into(),
                weight_offset: 0,
                weight_stride: 0,
                scales_offset: 0,
                scales_stride: 0,
                biases_offset: 0,
                biases_stride: 0,
                row_count: 0,
            };
            // записи несут свои смещения — Target здесь только для фильтра по пути
            let ids = apply::revert(&t, &j, turn.as_deref())?;
            println!("reverted {} records", ids.len());
        }
        "list" => {
            let j = Journal::open(&arg)?;
            let loaded = j.load()?;
            if loaded.bad_lines > 0 {
                eprintln!("MALFORMED: {} bad lines —fwsp quarantine {}", loaded.bad_lines, arg);
            }
            for (id, (r, st)) in &loaded.records {
                println!(
                    "#{id} {:?} row={} turn={} scope={:?} blend={} {}",
                    st, r.row, r.turn_id, r.scope, r.blend, r.created_at
                );
            }
        }
        "audit" => {
            let j = Journal::open(&arg)?;
            let problems = apply::audit(std::path::Path::new(&arg), &j)?;
            if problems.is_empty() {
                println!("audit: OK");
            } else {
                for p in problems {
                    println!("PROBLEM: {p}");
                }
                std::process::exit(1);
            }
        }
        other => anyhow::bail!("команда {other}"),
    }
    Ok(())
}

fn default_journal(plan_path: &str) -> String {
    let p = PathBuf::from(plan_path);
    p.parent()
        .map(|d| d.join("fwsp-journal.jsonl"))
        .unwrap_or_else(|| PathBuf::from("fwsp-journal.jsonl"))
        .to_string_lossy()
        .into()
}

fn arg_opt(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn target(pt: &PlanTarget) -> Target {
    Target {
        path: pt.path.clone(),
        weight_offset: pt.weight_offset,
        weight_stride: pt.weight_stride,
        scales_offset: pt.scales_offset,
        scales_stride: pt.scales_stride,
        biases_offset: pt.biases_offset,
        biases_stride: pt.biases_stride,
        row_count: pt.row_count,
    }
}