//! Crash-safety fuzz (E3 acceptance): 1000 случайных точек kill посреди turn'а.
//!
//! In-process симуляция kill -9: каждый record turn'а обрабатывается до
//! одной из четырёх точек обрыва — до journal.begin / после begin (байты
//! старые) / после записи байтов (байты новые, finish неwritten) / полностью.
//! После «краша» проверяются инварианты спеки:
//!   * журнал консистентен (0 битых строк, валидные переходы статусов);
//!   * каждая Applied-запись: на диске ровно new-байты;
//!   * Pending-запись: на диске old или new ( краш между шагами);
//!   * revert восстанавливает все Applied побайтово и НЕ трогает Pending;
//!   * audit после revert сообщает ровно про pending-краши.

use fwsp_core::apply::{audit, revert, Mode, Op};
use fwsp_core::journal::{Journal, Record, Scope};
use fwsp_core::{inter, nudge};
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

/// splitmix64 — детерминированный seeded RNG без зависимостей.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn synth_rows(n: usize) -> Vec<Vec<u8>> {
    let f2b = |x: f32| ((x.to_bits() >> 16) as u16).to_le_bytes().to_vec();
    (0..n)
        .map(|r| {
            let codes: Vec<u8> = (0..128u8).map(|i| ((r as u8) + i) % 16).collect();
            let mut row = vec![0u8; 80];
            for (i, &q) in codes.iter().enumerate() {
                if i % 2 == 0 {
                    row[i / 2] |= q;
                } else {
                    row[i / 2] |= q << 4;
                }
            }
            for g in 0..4 {
                row[64 + g * 2..66 + g * 2].copy_from_slice(&f2b(0.5 + g as f32 * 0.25));
                row[72 + g * 2..74 + g * 2].copy_from_slice(&f2b(0.1 * r as f32));
            }
            row
        })
        .collect()
}

fn read_row(path: &PathBuf, row: u64) -> Vec<u8> {
    let mut f = OpenOptions::new().read(true).open(path).unwrap();
    let mut buf = vec![0u8; 80];
    f.seek(SeekFrom::Start(4096 + row * 80)).unwrap();
    f.read_exact(&mut buf).unwrap();
    buf
}

fn write_row(path: &PathBuf, row: u64, bytes: &[u8]) {
    let mut f = OpenOptions::new().write(true).open(path).unwrap();
    f.seek(SeekFrom::Start(4096 + row * 80)).unwrap();
    f.write_all(bytes).unwrap();
    f.sync_all().unwrap();
}

#[test]
fn fuzz_1000_kill_points() {
    let rows = synth_rows(8);
    let mut rng = Rng(0x5EED);

    for iter in 0..1000u64 {
        let dir = std::env::temp_dir().join(format!("fwsp-fuzz-{iter}"));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.plegg");
        let h = plegg::Header {
            version: 1,
            row_bytes: 80,
            row_count: rows.len() as u64,
            src_row_offset: 0,
            src_region_bytes: (rows.len() * 80) as u64,
            source: "fuzz".into(),
        };
        let mut buf = h.to_bytes().unwrap();
        for r in &rows {
            buf.extend_from_slice(r);
        }
        std::fs::write(&path, &buf).unwrap();
        let pristine = buf.clone();

        let t = inter::plegg_target(&path).unwrap();
        let jpath = dir.join("j.jsonl");
        let j = Journal::open(&jpath).unwrap();

        // случайный набор ops (1..=4), все гарантированно changed
        let n_ops = 1 + rng.below(4);
        let mut ops = Vec::new();
        let mut used = std::collections::BTreeSet::new();
        for _ in 0..n_ops {
            let row = rng.below(rows.len() as u64);
            if !used.insert(row) {
                continue;
            }
            let donor = (row + 1 + rng.below(rows.len() as u64 - 1)) % rows.len() as u64;
            ops.push(Op {
                row,
                donor_row: Some(donor),
                blend: 0.5,
                mode: Mode::Blend,
                values: None,
            });
        }

        // симулируем turn с одной случайной точкой kill
        let sc = plegg::Sidecar::open(&path).unwrap();
        let mut next_id = 0u64;
        let kill_at = rng.below(4); // 0..3; op index = rng.below(ops)
        let kill_op = rng.below(ops.len() as u64) as usize;
        let mut crashed = false;
        for (oi, op) in ops.iter().enumerate() {
            let new = inter::nudge_ple_row(
                sc.row(op.row).unwrap(),
                Some(sc.row(op.donor_row.unwrap()).unwrap()),
                op.blend,
                op.mode,
                None,
            )
            .unwrap();
            let old = read_row(&path, op.row);
            if new == old {
                continue; // unchanged: не запись, точку kill не тратим
            }
            let rec = Record {
                id: next_id,
                file: path.to_string_lossy().into(),
                row: op.row,
                weight_offset: 4096,
                weight_stride: 80,
                scales_offset: 4096,
                scales_stride: 0,
                biases_offset: 4096,
                biases_stride: 0,
                scope: Scope::Weight,
                turn_id: format!("fuzz-{iter}"),
                blend: op.blend,
                created_at: fwsp_core::now_utc(),
                old_weight: hex(&old),
                new_weight: hex(&new),
                old_scales: None,
                new_scales: None,
                old_biases: None,
                new_biases: None,
            };
            let here_kill = oi == kill_op;
            if here_kill && kill_at == 0 {
                crashed = true;
                break; // до begin — записи в журнале нет вообще
            }
            j.begin(&rec).unwrap();
            if here_kill && kill_at == 1 {
                crashed = true;
                break; // pending, байты старые
            }
            write_row(&path, op.row, &new);
            if here_kill && kill_at == 2 {
                crashed = true;
                break; // pending, байты новые, finish неwritten
            }
            j.finish(rec.id).unwrap();
            next_id += 1;
        }

        // ---- инварианты после «краша» ----
        let loaded = j.load().unwrap();
        assert_eq!(loaded.bad_lines, 0, "iter {iter}: журнал битый");
        let mut pending = 0;
        for (id, (rec, st)) in &loaded.records {
            let disk = read_row(&path, rec.row);
            match st {
                fwsp_core::journal::Status::Applied => {
                    assert_eq!(disk, unhex(&rec.new_weight), "iter {iter}: applied #{id} != new");
                }
                fwsp_core::journal::Status::Pending => {
                    pending += 1;
                    assert!(
                        disk == unhex(&rec.old_weight) || disk == unhex(&rec.new_weight),
                        "iter {iter}: pending #{id} в неизвестном состоянии"
                    );
                }
                fwsp_core::journal::Status::Reverted => unreachable!(),
            }
        }
        assert_eq!(pending as u64, killed_pending(kill_at, crashed, kill_op) , "iter {iter}: pending count");

        // revert: все Applied восстанавливаются побайтово, Pending не тронуты
        let ids = revert(&t, &j, None).unwrap();
        assert_eq!(ids.len() + pending, loaded.records.len(), "iter {iter}: revert покрыл не все");
        for (rec, st) in loaded.records.values() {
            let disk = read_row(&path, rec.row);
            if *st == fwsp_core::journal::Status::Applied {
                assert_eq!(disk, unhex(&rec.old_weight), "iter {iter}: revert не восстановил");
            }
        }
        // audit после revert: ровно pending-краши
        let problems = audit(&path, &j).unwrap();
        assert_eq!(problems.len(), pending, "iter {iter}: audit");

        std::fs::remove_dir_all(&dir).unwrap();
    }
}

fn killed_pending(kill_at: u64, crashed: bool, _kill_op: usize) -> u64 {
    // pending появляется, только если краш после begin (kill_at 1 или 2)
    match kill_at {
        1 | 2 if crashed => 1,
        _ => 0,
    }
}