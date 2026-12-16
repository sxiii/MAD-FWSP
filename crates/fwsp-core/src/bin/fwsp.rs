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
    weight_offset: u64,
    weight_stride: u64,
    scales_offset: u64,
    scales_stride: u64,
    biases_offset: u64,
    biases_stride: u64,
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
                        m => {
                            eprintln!("ple: режим {m} не поддерживается (blend|repel)");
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