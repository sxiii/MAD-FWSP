//! Apply / revert: disk-only in-place запись выбранных байтовых диапазонов.
//!
//! Контракт (ATOMICTUNING.md «Disk-only streaming»): никакого полного чтения
//! чекпоинта — только `seek + read/write` выбранных строк; journal-first;
//! read-back verify после записи; kill-switch `FWSP_AUTO_APPLY`; dry-run по
//! умолчанию; лимит `Max_Selected=16` строк на turn.

use crate::journal::{Journal, Loaded, Record, Scope, Status};
use crate::nudge;
use anyhow::{bail, Context, Result};
use oqe_conv::QuantSpec;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

/// Максимум строк на один turn (спека: `Max_Selected=16`).
pub const MAX_SELECTED: usize = 16;

/// Целевой файл строк: три секции (weight/scales/biases) со своими
/// смещениями и построчными stride'ами.
#[derive(Debug, Clone)]
pub struct Target {
    pub path: String,
    pub weight_offset: u64,
    pub weight_stride: u64,
    pub scales_offset: u64,
    pub scales_stride: u64,
    pub biases_offset: u64,
    pub biases_stride: u64,
    pub row_count: u64,
}

/// Один nudge в turn'е.
#[derive(Debug, Clone)]
pub struct Op {
    /// Номер строки в Target.
    pub row: u64,
    /// Донор (Blend_Row/Repel_Row) или None — абсолютная цель в значении.
    pub donor_row: Option<u64>,
    pub blend: f64,
    pub mode: Mode,
    /// Только для Mode::Values: целевые значения (иначе blend/repel донора).
    pub values: Option<Vec<f64>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Blend_Row: v' = (1-β)·t + β·d, scope=weight.
    Blend,
    /// Repel_Row: v' = t + β·(t−d), scope=weight.
    Repel,
    /// Абсолютные значения из Op.values, scope=weight.
    Values,
    /// Run_Turn_Fit: re-fit scale/bias, scope=weight+scales+biases (opt-in).
    Fit,
}

/// Итог одной строки turn'а.
#[derive(Debug, Clone)]
pub enum Outcome {
    Applied(u64),
    DryRun(u64),
    Skipped(String),
    Rejected(String),
}

pub struct Report {
    pub outcomes: Vec<Outcome>,
    pub turn_id: String,
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Result<Vec<u8>> {
    if s.len() % 2 != 0 {
        bail!("hex: нечётная длина");
    }
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).context("hex byte"))
        .collect()
}

fn w32_bytes(words: &[u32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(words.len() * 4);
    for w in words {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b
}

fn w16_bytes(xs: &[u16]) -> Vec<u8> {
    let mut b = Vec::with_capacity(xs.len() * 2);
    for x in xs {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

/// Прочитать строку (weight/scales/biases) из файла — bounded read.
fn read_row(t: &Target, row: u64) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let mut f = OpenOptions::new().read(true).open(&t.path)?;
    let mut rd = |off: u64, len: u64| -> Result<Vec<u8>> {
        let mut buf = vec![0u8; len as usize];
        f.seek(SeekFrom::Start(off))?;
        f.read_exact(&mut buf)?;
        Ok(buf)
    };
    let w = rd(t.weight_offset + row * t.weight_stride, t.weight_stride)?;
    let s = rd(t.scales_offset + row * t.scales_stride, t.scales_stride)?;
    let b = rd(t.biases_offset + row * t.biases_stride, t.biases_stride)?;
    Ok((w, s, b))
}

fn write_ranges(path: &str, ranges: &[(u64, Vec<u8>)]) -> Result<()> {
    let mut f = OpenOptions::new().write(true).open(path)?;
    for (off, bytes) in ranges {
        f.seek(SeekFrom::Start(*off))?;
        f.write_all(bytes)?;
    }
    f.sync_all()?;
    Ok(())
}

/// Verify read-back: байты на диске == ожидаемые.
fn verify_ranges(path: &str, ranges: &[(u64, Vec<u8>)]) -> Result<()> {
    let mut f = OpenOptions::new().read(true).open(path)?;
    for (off, expect) in ranges {
        let mut buf = vec![0u8; expect.len()];
        f.seek(SeekFrom::Start(*off))?;
        f.read_exact(&mut buf)?;
        if buf != *expect {
            bail!("verify: read-back mismatch at offset {off}");
        }
    }
    Ok(())
}

/// Вычислить (new_weight, new_scales, new_biases, scope) для одной операции.
fn compute_op(
    t: &Target,
    op: &Op,
    spec: &QuantSpec,
) -> Result<(Scope, Vec<u32>, Option<Vec<u16>>, Option<Vec<u16>>)> {
    if op.row >= t.row_count {
        bail!("row {} >= row_count {}", op.row, t.row_count);
    }
    let (wbytes, sbytes, bbytes) = read_row(t, op.row)?;
    let words: Vec<u32> = wbytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let to16 = |b: &[u8]| -> Vec<u16> {
        b.chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let scales = to16(&sbytes);
    let biases = to16(&bbytes);

    if op.mode == Mode::Fit {
        let out = nudge::run_turn_fit(&words, &scales, &biases, spec)
            .map_err(|e| anyhow::anyhow!("fit skipped: {e:?}"))?;
        return Ok((Scope::WeightScalesBiases, out.words, Some(out.scales), Some(out.biases)));
    }

    // Целевые значения: absolute или blend/repel относительно донора.
    let target = nudge::precheck(&words, &scales, &biases, spec)
        .map_err(|e| anyhow::anyhow!("precheck: {e:?}"))?;
    let values = match (&op.mode, &op.values) {
        (Mode::Values, Some(v)) => {
            if v.len() != target.len() {
                bail!("values len {} != row {}", v.len(), target.len());
            }
            v.clone()
        }
        _ => {
            let dr = op.donor_row.context("blend/repel требует donor_row")?;
            if dr >= t.row_count {
                bail!("donor {} >= row_count", dr);
            }
            let (dw, ds, db) = read_row(t, dr)?;
            let dwords: Vec<u32> = dw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let donor = nudge::precheck(&dwords, &to16(&ds), &to16(&db), spec)
                .map_err(|e| anyhow::anyhow!("donor precheck: {e:?}"))?;
            match op.mode {
                Mode::Blend => nudge::blend_values(&target, &donor, op.blend),
                Mode::Repel => nudge::repel_values(&target, &donor, op.blend),
                Mode::Values => unreachable!(),
                Mode::Fit => unreachable!(),
            }
        }
    };
    let out = nudge::nudge_row(&words, &scales, &biases, &values, spec)
        .map_err(|e| anyhow::anyhow!("nudge: {e:?}"))?;
    if !out.changed {
        bail!("unchanged");
    }
    Ok((Scope::Weight, out.words, None, None))
}

/// Выполнить turn: для каждой операции — record → journal.begin (fsync) →
/// запись байтов → verify → journal.finish. При auto_apply=false — только
/// dry-run (ничего не пишем, outcomes = DryRun/Rejected/Skipped).
pub fn run_turn(
    t: &Target,
    journal: &Journal,
    ops: &[Op],
    turn_id: &str,
    auto_apply: bool,
    spec: &QuantSpec,
) -> Result<Report> {
    if ops.len() > MAX_SELECTED {
        bail!("Max_Selected exceeded: {} ops > {MAX_SELECTED}", ops.len());
    }
    // Kill-switch: FWSP_AUTO_APPLY=0 отключает запись, даже если auto_apply=true.
    let auto = auto_apply && std::env::var("FWSP_AUTO_APPLY").as_deref() != Ok("0");

    let mut outcomes = Vec::new();
    let mut next_id = journal.next_id()?;
    for op in ops {
        let computed = match compute_op(t, op, spec) {
            Ok(c) => c,
            Err(e) => {
                let msg = format!("{e:#}");
                outcomes.push(if msg == "unchanged" {
                    Outcome::Skipped(format!("row {}: unchanged", op.row))
                } else {
                    Outcome::Rejected(format!("row {}: {msg}", op.row))
                });
                continue;
            }
        };
        let (scope, new_words, new_scales, new_biases) = computed;
        let (old_w, old_s, old_b) = read_row(t, op.row)?;

        let rec = Record {
            id: next_id,
            file: t.path.clone(),
            row: op.row,
            weight_offset: t.weight_offset,
            weight_stride: t.weight_stride,
            scales_offset: t.scales_offset,
            scales_stride: t.scales_stride,
            biases_offset: t.biases_offset,
            biases_stride: t.biases_stride,
            scope,
            turn_id: turn_id.to_string(),
            blend: op.blend,
            created_at: crate::now_utc(),
            old_weight: hex(&old_w),
            new_weight: hex(&w32_bytes(&new_words)),
            old_scales: (scope == Scope::WeightScalesBiases).then(|| hex(&old_s)),
            new_scales: new_scales.as_ref().map(|s| hex(&w16_bytes(s))),
            old_biases: (scope == Scope::WeightScalesBiases).then(|| hex(&old_b)),
            new_biases: new_biases.as_ref().map(|b| hex(&w16_bytes(b))),
        };

        if !auto {
            outcomes.push(Outcome::DryRun(op.row));
            next_id += 1;
            continue;
        }

        // Journal-first: Pending + fsync ДО записи байтов.
        journal.begin(&rec)?;
        let mut ranges: Vec<(u64, Vec<u8>)> =
            vec![(t.weight_offset + op.row * t.weight_stride, unhex(&rec.new_weight)?)];
        if let (Some(ns), Some(nb)) = (&rec.new_scales, &rec.new_biases) {
            ranges.push((t.scales_offset + op.row * t.scales_stride, unhex(ns)?));
            ranges.push((t.biases_offset + op.row * t.biases_stride, unhex(nb)?));
        }
        write_ranges(&t.path, &ranges)
            .with_context(|| format!("write row {}", op.row))?;
        verify_ranges(&t.path, &ranges).with_context(|| {
            format!("verify row {} — CORRUPT, журнал содержит Pending", op.row)
        })?;
        journal.finish(rec.id)?;
        outcomes.push(Outcome::Applied(rec.id));
        next_id += 1;
    }
    Ok(Report {
        outcomes,
        turn_id: turn_id.to_string(),
    })
}

/// Revert: восстановить old-байты записей, отфильтрованных по turn_id
/// (Some) или по всем применённым (None). Порядок — обратный (reverse
/// insertion), как в спеке. CORRUPT-refusal: текущие байты != new → ошибка.
pub fn revert(
    t: &Target,
    journal: &Journal,
    turn_id: Option<&str>,
) -> Result<Vec<u64>> {
    let loaded = journal.load()?;
    if loaded.bad_lines > 0 {
        bail!("journal malformed: {} bad lines — refuse (CORRUPT)", loaded.bad_lines);
    }
    let mut ids: Vec<u64> = loaded
        .records
        .iter()
        .filter(|(_, (rec, st))| {
            *st == Status::Applied
                && turn_id.is_none_or(|t| rec.turn_id == t)
                && rec.file == t.path
        })
        .map(|(id, _)| *id)
        .collect();
    ids.sort_unstable();
    ids.reverse();

    let mut reverted = Vec::new();
    for id in ids {
        let (rec, _) = &loaded.records[&id];
        let mut ranges: Vec<(u64, Vec<u8>)> =
            vec![(rec.weight_offset + rec.row * rec.weight_stride, unhex(&rec.old_weight)?)];
        if rec.scope == Scope::WeightScalesBiases {
            ranges.push((
                rec.scales_offset + rec.row * rec.scales_stride,
                unhex(rec.old_scales.as_deref().context("scope без old_scales")?)?,
            ));
            ranges.push((
                rec.biases_offset + rec.row * rec.biases_stride,
                unhex(rec.old_biases.as_deref().context("scope без old_biases")?)?,
            ));
        }
        // CORRUPT-refusal: перед восстановлением проверяем, что на диске
        // стоит именно new (иначе файл кем-то изменён вне журнала).
        let mut expect = Vec::new();
        {
            let w = unhex(&rec.new_weight)?;
            expect.extend(w);
        }
        let mut cur = vec![0u8; expect.len()];
        {
            let mut f = OpenOptions::new().read(true).open(&t.path)?;
            f.seek(SeekFrom::Start(rec.weight_offset + rec.row * rec.weight_stride))?;
            f.read_exact(&mut cur)?;
        }
        if cur != expect {
            bail!("record {id}: диск != new — CORRUPT, refuse");
        }
        write_ranges(&t.path, &ranges)?;
        verify_ranges(&t.path, &ranges)?;
        journal.reverted(id)?;
        reverted.push(id);
    }
    Ok(reverted)
}

/// Audit: для каждой Applied-записи сверить, что на диске стоит new
/// (или old, если запись позже reverted). Возвращает список расхождений.
pub fn audit(_path: &Path, journal: &Journal) -> Result<Vec<String>> {
    let loaded: Loaded = journal.load()?;
    let mut problems = Vec::new();
    for (id, (rec, st)) in &loaded.records {
        if *st == Status::Pending {
            problems.push(format!("record {id}: pending (crash between journal and write)"));
            continue;
        }
        let want = match st {
            Status::Applied => &rec.new_weight,
            Status::Reverted => &rec.old_weight,
            Status::Pending => unreachable!(),
        };
        let want = unhex(want)?;
        let mut f = OpenOptions::new().read(true).open(&rec.file)?;
        let mut cur = vec![0u8; want.len()];
        f.seek(SeekFrom::Start(rec.weight_offset + rec.row * rec.weight_stride))?;
        f.read_exact(&mut cur)?;
        if cur != want {
            problems.push(format!("record {id}: disk != expected ({st:?})"));
        }
    }
    Ok(problems)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Синтетический файл строк: [weight 512B × rows][scales 32B][biases 32B].
    /// Строка r заполнена кодом r (значения 1.0·r + 1.0) — строки различаются,
    /// blend/repel гарантированно меняют коды.
    fn synth(rows: usize) -> (TempDir2, Target) {
        let dir = TempDir2::new();
        let path = dir.path().join("rows.bin");
        let mut words = Vec::with_capacity(rows * 128);
        for r in 0..rows {
            let code = (r as u32) & 0xF;
            let w = code | code << 4 | code << 8 | code << 12 | code << 16 | code << 20 | code << 24 | code << 28;
            words.extend(std::iter::repeat(w).take(128));
        }
        let scales = vec![0x3F80u16; rows * 16]; // bf16 1.0
        let biases = vec![0x3F80u16; rows * 16];
        let mut bytes = w32_bytes(&words);
        bytes.extend(w16_bytes(&scales));
        bytes.extend(w16_bytes(&biases));
        std::fs::write(&path, &bytes).unwrap();
        let t = Target {
            path: path.to_string_lossy().into(),
            weight_offset: 0,
            weight_stride: 512,
            scales_offset: (rows * 512) as u64,
            scales_stride: 32,
            biases_offset: (rows * 512 + rows * 32) as u64,
            biases_stride: 32,
            row_count: rows as u64,
        };
        (dir, t)
    }

    struct TempDir2(std::path::PathBuf);
    impl TempDir2 {
        fn new() -> TempDir2 {
            let p = std::env::temp_dir().join(format!(
                "fwsp-test-{}-{}",
                std::process::id(),
                rand_suffix()
            ));
            std::fs::create_dir_all(&p).unwrap();
            TempDir2(p)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDir2 {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn rand_suffix() -> u64 {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64
    }

    #[test]
    fn dry_run_writes_nothing() {
        let (dir, t) = synth(4);
        let jpath = dir.path().join("j.jsonl");
        let j = Journal::open(&jpath).unwrap();
        let before = std::fs::read(&t.path).unwrap();
        let ops = vec![Op {
            row: 1,
            donor_row: Some(2),
            blend: 0.5,
            mode: Mode::Blend,
            values: None,
        }];
        let rep = run_turn(&t, &j, &ops, "turn-1", false, &nudge::lfo_spec()).unwrap();
        assert!(matches!(rep.outcomes[0], Outcome::DryRun(1)));
        assert_eq!(std::fs::read(&t.path).unwrap(), before);
    }

    #[test]
    fn apply_then_revert_byte_identical() {
        let (dir, t) = synth(4);
        let jpath = dir.path().join("j.jsonl");
        let j = Journal::open(&jpath).unwrap();
        let before = std::fs::read(&t.path).unwrap();
        let ops = vec![
            Op {
                row: 1,
                donor_row: Some(3),
                blend: 0.5,
                mode: Mode::Blend,
                values: None,
            },
            Op {
                row: 3,
                donor_row: None,
                blend: 0.0,
                mode: Mode::Values,
                values: Some(vec![-1.0; 1024]),
            },
        ];
        let rep = run_turn(&t, &j, &ops, "turn-1", true, &nudge::lfo_spec()).unwrap();
        assert!(matches!(rep.outcomes[0], Outcome::Applied(_)));
        assert!(matches!(rep.outcomes[1], Outcome::Applied(_)));
        let after = std::fs::read(&t.path).unwrap();
        assert_ne!(after, before);
        assert!(audit(Path::new(&t.path), &j).unwrap().is_empty());
        // revert по turn_id
        let ids = revert(&t, &j, Some("turn-1")).unwrap();
        assert_eq!(ids.len(), 2);
        assert_eq!(std::fs::read(&t.path).unwrap(), before);
        assert!(audit(Path::new(&t.path), &j).unwrap().is_empty());
    }

    #[test]
    fn corrupt_refusal_on_external_change() {
        let (dir, t) = synth(3);
        let jpath = dir.path().join("j.jsonl");
        let j = Journal::open(&jpath).unwrap();
        let ops = vec![Op {
            row: 0,
            donor_row: Some(2),
            blend: 0.5,
            mode: Mode::Blend,
            values: None,
        }];
        let rep = run_turn(&t, &j, &ops, "turn-1", true, &nudge::lfo_spec()).unwrap();
        assert!(matches!(rep.outcomes[0], Outcome::Applied(_)), "{:?}", rep.outcomes[0]);
        // внешнее изменение файла вне журнала
        let mut bytes = std::fs::read(&t.path).unwrap();
        bytes[10] ^= 0xFF;
        std::fs::write(&t.path, &bytes).unwrap();
        assert!(revert(&t, &j, Some("turn-1")).is_err());
    }

    #[test]
    fn pending_survives_crash_and_blocks_revert() {
        let (dir, t) = synth(2);
        let jpath = dir.path().join("j.jsonl");
        let j = Journal::open(&jpath).unwrap();
        let before = std::fs::read(&t.path).unwrap();
        // имитация падения между journal.begin и записью байтов:
        let rec = Record {
            id: 0,
            file: t.path.clone(),
            row: 0,
            weight_offset: 0,
            weight_stride: 512,
            scales_offset: 1024,
            scales_stride: 32,
            biases_offset: 1088,
            biases_stride: 32,
            scope: Scope::Weight,
            turn_id: "crashed".into(),
            blend: 0.5,
            created_at: crate::now_utc(),
            old_weight: hex(&vec![0x11u8; 512]),
            new_weight: hex(&vec![0x22u8; 512]),
            old_scales: None,
            new_scales: None,
            old_biases: None,
            new_biases: None,
        };
        j.begin(&rec).unwrap();
        // нет finish() — запись висит Pending, байты не тронуты
        let loaded = j.load().unwrap();
        assert_eq!(loaded.records[&0].1, Status::Pending);
        let problems = audit(Path::new(&t.path), &j).unwrap();
        assert_eq!(problems.len(), 1);
        // revert не трогает pending
        assert!(revert(&t, &j, Some("crashed")).unwrap().is_empty());
        // файл не изменён (pending без записи байтов)
        assert_eq!(std::fs::read(&t.path).unwrap(), before);
    }

    #[test]
    fn max_selected_enforced() {
        let (dir, t) = synth(40);
        let jpath = dir.path().join("j.jsonl");
        let j = Journal::open(&jpath).unwrap();
        let ops: Vec<Op> = (0..17)
            .map(|r| Op {
                row: r,
                donor_row: Some(39),
                blend: 0.02,
                mode: Mode::Blend,
                values: None,
            })
            .collect();
        assert!(run_turn(&t, &j, &ops, "t", false, &nudge::lfo_spec()).is_err());
    }
}