//! Адаптер FWSP ↔ plegg: nudge интерлиaved-строк `*.plegg` (80 B).
//!
//! Строка plegg = `[codes 64][scales 8][biases 8]` (AQ4, gs=32, 4 группы);
//! scales/biases при Run_Turn СОХРАНЯЮТСЯ — переписывается вся строка
//! побайтово (одним pwrite), journal-запись использует scope=weight с
//! weight_offset=HEADER, stride=80. Поэтому `apply::revert` и `apply::audit`
//! работают над plegg без изменений: они восстанавливают `old_weight` по
//! (offset, stride) — это ровно тот же 80-байтовый pwrite.

use crate::apply::{Outcome, MAX_SELECTED};
use crate::journal::{Journal, Record, Scope};
use crate::nudge;
use anyhow::{Context, Result};
use oqe_conv::QuantSpec;
use plegg::{Sidecar, HEADER_BYTES};
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Спек строк plegg LFO: 4 бита, группа 32 (4 группы по 32 = 128 значений).
pub fn plegg_spec() -> QuantSpec {
    QuantSpec {
        bits: 4,
        group_size: 32,
        mode: oqe_conv::QuantMode::Affine,
    }
}

/// Target для plegg-файла: одна секция строк по 80 B.
pub fn plegg_target(path: &Path) -> Result<crate::apply::Target> {
    let sc = Sidecar::open(path)?;
    Ok(crate::apply::Target {
        path: path.to_string_lossy().into(),
        weight_offset: HEADER_BYTES,
        weight_stride: sc.header.row_bytes as u64,
        scales_offset: HEADER_BYTES,
        scales_stride: 0,
        biases_offset: HEADER_BYTES,
        biases_stride: 0,
        row_count: sc.header.row_count,
    })
}

/// Разложить 80-байтовую строку: (16 слов кодов, 8 scales, 8 biases).
pub fn split_row(row: &[u8]) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
    let words: Vec<u32> = row[..64]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let u16s = |r: std::ops::Range<usize>| -> Vec<u16> {
        row[r]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    (words, u16s(64..72), u16s(72..80))
}

/// Собрать 80-байтовую строку из кодов и scale/bias ( scales/biases как есть).
pub fn pack_row(words: &[u32], scales: &[u16], biases: &[u16]) -> Vec<u8> {
    let mut row = Vec::with_capacity(80);
    for w in words {
        row.extend_from_slice(&w.to_le_bytes());
    }
    for s in scales {
        row.extend_from_slice(&s.to_le_bytes());
    }
    for b in biases {
        row.extend_from_slice(&b.to_le_bytes());
    }
    row
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Result<Vec<u8>> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).context("hex"))
        .collect()
}

/// Nudge одной plegg-строки: старая строка → новые байты (или Err(Skip)).
pub fn nudge_ple_row(
    old: &[u8],
    donor: Option<&[u8]>,
    blend: f64,
    mode: crate::apply::Mode,
    values: Option<&[f64]>,
) -> std::result::Result<Vec<u8>, nudge::Skip> {
    let spec = plegg_spec();
    let (words, scales, biases) = split_row(old);
    let target = nudge::precheck(&words, &scales, &biases, &spec)?;
    let new_values = match (mode, values) {
        (crate::apply::Mode::Values, Some(v)) => {
            if v.len() != target.len() {
                return Err(nudge::Skip::RoundTrip);
            }
            v.to_vec()
        }
        _ => {
            let donor = donor.ok_or(nudge::Skip::RoundTrip)?;
            let (dw, ds, db) = split_row(donor);
            let dv = nudge::precheck(&dw, &ds, &db, &spec)?;
            match mode {
                crate::apply::Mode::Blend => nudge::blend_values(&target, &dv, blend),
                crate::apply::Mode::Repel => nudge::repel_values(&target, &dv, blend),
                _ => nudge::blend_values(&target, &dv, blend),
            }
        }
    };
    let out = nudge::nudge_row(&words, &scales, &biases, &new_values, &spec)?;
    Ok(pack_row(&out.words, &scales, &biases))
}

/// Turn над plegg-файлом: journal-first, dry-run по умолчанию, kill-switch
/// `FWSP_AUTO_APPLY=0`, лимит Max_Selected. Возвращает Report (id записей —
/// индексы для revert/audit через apply-модули).
pub fn run_ple_turn(
    t: &crate::apply::Target,
    journal: &Journal,
    ops: &[crate::apply::Op],
    turn_id: &str,
    auto_apply: bool,
) -> Result<crate::apply::Report> {
    if ops.len() > MAX_SELECTED {
        anyhow::bail!("Max_Selected exceeded: {} > {MAX_SELECTED}", ops.len());
    }
    let auto = auto_apply && std::env::var("FWSP_AUTO_APPLY").as_deref() != Ok("0");
    let sc = Sidecar::open(&t.path)?;
    let mut outcomes = Vec::new();
    let mut next_id = journal.next_id()?;
    for op in ops {
        let donor = match op.donor_row {
            Some(d) => Some(sc.row(d)?.to_vec()),
            None => None,
        };
        let old = sc.row(op.row)?.to_vec();
        let new = match nudge_ple_row(&old, donor.as_deref(), op.blend, op.mode, op.values.as_deref())
        {
            Ok(n) => n,
            Err(e) => {
                outcomes.push(Outcome::Rejected(format!("row {}: {e:?}", op.row)));
                continue;
            }
        };
        if new == old {
            outcomes.push(Outcome::Skipped(format!("row {}: unchanged", op.row)));
            continue;
        }
        let rec = Record {
            id: next_id,
            file: t.path.clone(),
            row: op.row,
            weight_offset: HEADER_BYTES,
            weight_stride: sc.header.row_bytes as u64,
            scales_offset: HEADER_BYTES,
            scales_stride: 0,
            biases_offset: HEADER_BYTES,
            biases_stride: 0,
            scope: Scope::Weight,
            turn_id: turn_id.to_string(),
            blend: op.blend,
            created_at: crate::now_utc(),
            old_weight: hex(&old),
            new_weight: hex(&new),
            old_scales: None,
            new_scales: None,
            old_biases: None,
            new_biases: None,
        };
        if !auto {
            outcomes.push(Outcome::DryRun(op.row));
            next_id += 1;
            continue;
        }
        journal.begin(&rec)?;
        Sidecar::write_row_at(
            Path::new(&t.path),
            op.row,
            sc.header.row_bytes,
            sc.header.row_count,
            &new,
        )?;
        // verify read-back
        let mut f = OpenOptions::new().read(true).open(&t.path)?;
        let mut buf = vec![0u8; new.len()];
        f.seek(SeekFrom::Start(HEADER_BYTES + op.row * sc.header.row_bytes as u64))?;
        f.read_exact(&mut buf)?;
        anyhow::ensure!(buf == new, "verify: read-back mismatch row {}", op.row);
        journal.finish(rec.id)?;
        outcomes.push(Outcome::Applied(rec.id));
        next_id += 1;
    }
    Ok(crate::apply::Report {
        outcomes,
        turn_id: turn_id.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::apply::{audit, revert, Mode, Op};
    use plegg::Header;

    fn synth_row(scales: [f32; 4], biases: [f32; 4], base_code: u8) -> Vec<u8> {
        let f2b = |x: f32| ((x.to_bits() >> 16) as u16).to_le_bytes().to_vec();
        let codes: Vec<u8> = (0..128u8).map(|i| (base_code + i) % 16).collect();
        let mut row = vec![0u8; 80];
        for (i, &q) in codes.iter().enumerate() {
            if i % 2 == 0 {
                row[i / 2] |= q;
            } else {
                row[i / 2] |= q << 4;
            }
        }
        for g in 0..4 {
            row[64 + g * 2..66 + g * 2].copy_from_slice(&f2b(scales[g]));
            row[72 + g * 2..74 + g * 2].copy_from_slice(&f2b(biases[g]));
        }
        row
    }

    struct Tmp(std::path::PathBuf);
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn mk_sidecar(name: &str, rows: &[Vec<u8>]) -> (Tmp, std::path::PathBuf) {
        let path = std::env::temp_dir().join(format!("fwsp-inter-{name}-{}.plegg", std::process::id()));
        let h = Header {
            version: 1,
            row_bytes: 80,
            row_count: rows.len() as u64,
            src_row_offset: 0,
            src_region_bytes: (rows.len() * 80) as u64,
            source: "synth".into(),
        };
        let mut buf = h.to_bytes().unwrap();
        for r in rows {
            buf.extend_from_slice(r);
        }
        std::fs::write(&path, &buf).unwrap();
        (Tmp(path.clone()), path)
    }

    #[test]
    fn ple_turn_plan_via_auxturn() {
        // E4-оркестрация: auxturn::plan_from_ids поверх plegg-декода
        let rows: Vec<Vec<u8>> = (0..8)
            .map(|i| synth_row([0.5 + i as f32 * 0.1; 4], [0.1; 4], i as u8))
            .collect();
        let (_tmp, path) = mk_sidecar("auxturn", &rows);
        let sc = plegg::Sidecar::open(&path).unwrap();
        let decode = |row: u32| -> anyhow::Result<Vec<f64>> {
            let bytes = sc.row(row as u64)?;
            Ok(plegg::dequant_row(&bytes[..80]).into_iter().map(|v| v as f64).collect())
        };
        let turn = crate::auxturn::plan_from_ids(&decode, 8, &[1, 2, 3, 1, 9], false, 0.02).unwrap();
        // id 9 вне строки... row_count=8 → 9 skip; {1,2,3} → 3 ops
        assert_eq!(turn.ops.len(), 3);
        assert!(turn.ops.iter().all(|o| o.row < 8));
        assert!(turn.skipped.iter().any(|(id, _)| *id == 9));
        for op in &turn.ops {
            assert!(matches!(op.mode, Mode::Values));
            assert_eq!(op.values.as_ref().unwrap().len(), 128);
        }
    }

    #[test]
    fn split_pack_roundtrip() {
        let row = synth_row([1.0; 4], [0.5; 4], 3);
        let (w, s, b) = split_row(&row);
        assert_eq!(w.len(), 16);
        assert_eq!(s.len(), 4); // 8 байт = 4 группы
        assert_eq!(b.len(), 4);
        assert_eq!(pack_row(&w, &s, &b), row);
    }

    #[test]
    fn nudge_changes_codes_only() {
        let old = synth_row([1.0; 4], [0.5; 4], 3);
        let donor = synth_row([1.0; 4], [0.5; 4], 11);
        let new = nudge_ple_row(&old, Some(&donor), 0.5, Mode::Blend, None).unwrap();
        assert_eq!(new.len(), 80);
        // scales/biases секции не тронуты
        assert_eq!(&new[64..80], &old[64..80]);
        // коды изменились
        assert_ne!(&new[..64], &old[..64]);
    }

    #[test]
    fn apply_dry_revert_cycle() {
        let rows = vec![
            synth_row([1.0; 4], [0.5; 4], 3),
            synth_row([1.0; 4], [0.5; 4], 7),
            synth_row([1.0; 4], [0.5; 4], 11),
        ];
        let (_tmp, path) = mk_sidecar("cycle", &rows);
        let before = std::fs::read(&path).unwrap();
        let t = plegg_target(&path).unwrap();
        let jpath = path.with_extension("jsonl");
        let j = Journal::open(&jpath).unwrap();
        let ops = vec![Op {
            row: 0,
            donor_row: Some(2),
            blend: 0.5,
            mode: Mode::Blend,
            values: None,
        }];
        // dry-run: ничего не пишет
        let rep = run_ple_turn(&t, &j, &ops, "t1", false).unwrap();
        assert!(matches!(rep.outcomes[0], Outcome::DryRun(0)));
        assert_eq!(std::fs::read(&path).unwrap(), before);
        // apply
        let rep = run_ple_turn(&t, &j, &ops, "t1", true).unwrap();
        assert!(matches!(rep.outcomes[0], Outcome::Applied(_)), "{:?}", rep.outcomes[0]);
        assert_ne!(std::fs::read(&path).unwrap(), before);
        assert!(audit(Path::new(&path), &j).unwrap().is_empty());
        // revert через общий apply-модуль
        let ids = revert(&t, &j, Some("t1")).unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert!(audit(Path::new(&path), &j).unwrap().is_empty());
        std::fs::remove_file(&jpath).unwrap();
    }

    #[test]
    fn max_selected_and_kill_switch() {
        let rows: Vec<Vec<u8>> = (0..20).map(|i| synth_row([1.0; 4], [0.5; 4], i as u8)).collect();
        let (_tmp, path) = mk_sidecar("limits", &rows);
        let t = plegg_target(&path).unwrap();
        let jpath = path.with_extension("jsonl");
        let j = Journal::open(&jpath).unwrap();
        let ops: Vec<Op> = (0..17)
            .map(|r| Op {
                row: r,
                donor_row: Some(19),
                blend: 0.5,
                mode: Mode::Blend,
                values: None,
            })
            .collect();
        assert!(run_ple_turn(&t, &j, &ops, "t", false).is_err());
        std::fs::remove_file(&jpath).ok();
    }
}