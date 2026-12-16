//! E4a — AuxModel safetensors-адаптер: embedding-строки чекпоинтов
//! `Qwen3-Embedding-0.6B-4bit-DWQ` (head=100) и `Qwen3.5-0.8B-4bit` (head=101).
//!
//! Спецификация — `refs/littlefluffyowl-58B/ATOMICTUNING.md` §aux_nudge_turn:
//! нудж — это байтовая хирургия над safetensors-чекпоинтом **на диске**
//! (disk-only streaming; модель запускать не нужно). Геометрия embed-таблицы:
//!   * `weight` U32 `[vocab, 128]`  — 512 B/строка, 1024 значения, 16 групп;
//!   * `scales` BF16 `[vocab, 16]`  — 32 B/строка;
//!   * `biases` BF16 `[vocab, 16]`  — 32 B/строка;
//!   * `group_size=64`, `value = scale * q + bias`, low-nibble-first;
//!   * `Run_Turn` (scope=weight): scales/biases СОХРАНЯЮТСЯ;
//!     строгий pre-check `Encode(Decode(W)) = W`; `Max_Selected=16`.
//!
//! Математика и journal-first apply/revert/audit — общие с E3:
//! `apply::run_turn` + `nudge::lfo_spec()` (bits=4, gs=64 — ровно
//! геометрия AuxModel). Этот модуль — только парсер safetensors-заголовка,
//! который превращает чекпоинт в трёхсекционный `apply::Target`
//! (weight/scales/biases — три отдельных региона файла).

use anyhow::{bail, Context, Result};
use std::path::Path;

use crate::apply;
use oqe_conv::{read_header, StHeader};

/// Кандидаты префикса embed-тензора в двух AuxModel (проверяются по порядку).
pub const EMBED_PREFIXES: [&str; 2] = [
    "model.embed_tokens", // Qwen3-Embedding-0.6B-4bit-DWQ
    "language_model.model.embed_tokens", // Qwen3.5-0.8B-4bit (мультимодальный)
];

/// Выбрать префикс embed-тензора: явный, либо первый найденный в
/// `EMBED_PREFIXES` (все три тензора должны присутствовать).
pub fn pick_prefix(header: &StHeader, prefix: Option<&str>) -> Result<String> {
    let candidates: Vec<&str> = match prefix {
        Some(p) => vec![p],
        None => EMBED_PREFIXES.to_vec(),
    };
    for p in candidates.iter().copied() {
        let ok = header.contains_key(&format!("{p}.weight"))
            && header.contains_key(&format!("{p}.scales"))
            && header.contains_key(&format!("{p}.biases"));
        if ok {
            return Ok(p.to_string());
        }
    }
    let tried = candidates.join(", ");
    bail!("embed-тензор не найден (искали {tried}); явный префикс через --prefix")
}

fn expect(entry: Option<&oqe_conv::StEntry>, key: &str, dtype: &str, cols: usize) -> Result<(usize, usize)> {
    let e = entry.with_context(|| format!("{key} нет в заголовке"))?;
    if e.dtype != dtype {
        bail!("{key}: dtype {} (ожидается {dtype})", e.dtype);
    }
    if e.shape.len() != 2 || e.shape[1] != cols {
        bail!("{key}: shape {:?} (ожидается [vocab, {cols}])", e.shape);
    }
    Ok((e.shape[0], e.data_offsets.0))
}

/// safetensors-чекпоинт → трёхсекционный `apply::Target` для embed-таблицы.
///
/// Возвращает (target, выбранный префикс). Смещения абсолютные
/// (data_base + data_offsets), построчные stride'ы 512/32/32.
pub fn aux_target(path: &Path, prefix: Option<&str>) -> Result<(apply::Target, String)> {
    let (header, data_base) = read_header(path)?;
    let prefix = pick_prefix(&header, prefix)?;
    let wk = format!("{prefix}.weight");
    let sk = format!("{prefix}.scales");
    let bk = format!("{prefix}.biases");

    let (rows, w_off) = expect(header.get(&wk), &wk, "U32", 128)?;
    let (rows2, s_off) = expect(header.get(&sk), &sk, "BF16", 16)?;
    let (rows3, b_off) = expect(header.get(&bk), &bk, "BF16", 16)?;
    if rows != rows2 || rows != rows3 {
        bail!("размерность: weight {rows}, scales {rows2}, biases {rows3}");
    }

    let t = apply::Target {
        path: path.to_string_lossy().into(),
        weight_offset: (data_base + w_off) as u64,
        weight_stride: 512,
        scales_offset: (data_base + s_off) as u64,
        scales_stride: 32,
        biases_offset: (data_base + b_off) as u64,
        biases_stride: 32,
        row_count: rows as u64,
    };
    Ok((t, prefix))
}

/// Read-only проба: геометрия + pre-check выбранных строк (без записи).
pub struct ProbeReport {
    pub prefix: String,
    pub row_count: usize,
    pub checked: usize,
    pub ok: usize,
    /// Пропуски (строка, причина) — не более первых 16.
    pub skips: Vec<(usize, String)>,
}

/// Проба чекпоинта: equally-spaced сэмпл строк через `nudge::precheck`.
/// Ничего не пишет. Скачит весь файл через mmap (335–625 MB, RSS не растёт).
pub fn probe(path: &Path, prefix: Option<&str>, sample: usize) -> Result<ProbeReport> {
    let (t, prefix) = aux_target(path, prefix)?;
    let shard = oqe_conv::Shard::open(path)?;
    let wk = format!("{prefix}.weight");
    let sk = format!("{prefix}.scales");
    let bk = format!("{prefix}.biases");
    let spec = crate::nudge::lfo_spec();

    let rows = t.row_count as usize;
    let sample = sample.clamp(1, rows);
    let mut rep = ProbeReport {
        prefix,
        row_count: rows,
        checked: 0,
        ok: 0,
        skips: Vec::new(),
    };
    for i in 0..sample {
        // equally spaced, детерминированно
        let row = if sample == 1 {
            0
        } else {
            (i * (rows - 1)) / (sample - 1)
        };
        rep.checked += 1;
        let words = oqe_conv::words_from_bytes(shard.tensor_row_bytes(&wk, row)?);
        let scales = oqe_conv::u16s_from_bytes(shard.tensor_row_bytes(&sk, row)?);
        let biases = oqe_conv::u16s_from_bytes(shard.tensor_row_bytes(&bk, row)?);
        match crate::nudge::precheck(&words, &scales, &biases, &spec) {
            Ok(_) => rep.ok += 1,
            Err(s) => {
                if rep.skips.len() < 16 {
                    rep.skips.push((row, format!("{s:?}")));
                }
            }
        }
    }
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::journal::Journal;
    use crate::{apply::Op, apply::Mode};
    use std::io::Read;

    /// Синтетический safetensors: 8 строк embed-таблицы, имя как у embedder'а.
    /// Строка r: код (r & 0xF) повторяется, scale=1.0, bias=1.0+0.25r —
    /// строки различаются, blend гарантированно меняет коды.
    fn synth_safetensors(dir: &Path) -> std::path::PathBuf {
        let rows = 8usize;
        let mut header = serde_json::Map::new();
        let mut wdata = Vec::new();
        for r in 0..rows {
            let code = (r as u32) & 0xF;
            let w = code
                | code << 4
                | code << 8
                | code << 12
                | code << 16
                | code << 20
                | code << 24
                | code << 28;
            for _ in 0..128 {
                wdata.extend_from_slice(&w.to_le_bytes());
            }
        }
        let mut sdata = Vec::new();
        let mut bdata = Vec::new();
        for r in 0..rows {
            for _ in 0..16 {
                sdata.extend_from_slice(&0x3F80u16.to_le_bytes()); // bf16 1.0
                let b = oqe_conv::f32_to_bf16(1.0 + 0.25 * r as f32);
                bdata.extend_from_slice(&b.to_le_bytes());
            }
        }
        let w_off = 0usize;
        let s_off = wdata.len();
        let b_off = s_off + sdata.len();
        let ent = |dt: &str, rows: usize, cols: usize, s: usize, e: usize| {
            serde_json::json!({"dtype": dt, "shape": [rows, cols], "data_offsets": [s, e]})
        };
        header.insert(
            "model.embed_tokens.weight".into(),
            ent("U32", rows, 128, w_off, w_off + wdata.len()),
        );
        header.insert(
            "model.embed_tokens.scales".into(),
            ent("BF16", rows, 16, s_off, s_off + sdata.len()),
        );
        header.insert(
            "model.embed_tokens.biases".into(),
            ent("BF16", rows, 16, b_off, b_off + bdata.len()),
        );
        // «другие» тензоры — proof что pick_prefix ищет именно embed
        header.insert(
            "model.norm.weight".into(),
            serde_json::json!({"dtype": "F32", "shape": [1024], "data_offsets": [0, 0]}),
        );

        let hj = serde_json::to_string(&serde_json::Value::Object(header)).unwrap();
        let mut file = Vec::new();
        file.extend_from_slice(&(hj.len() as u64).to_le_bytes());
        file.extend_from_slice(hj.as_bytes());
        file.extend_from_slice(&wdata);
        file.extend_from_slice(&sdata);
        file.extend_from_slice(&bdata);
        let path = dir.join("model.safetensors");
        std::fs::write(&path, &file).unwrap();
        path
    }

    fn tempdir(tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "fwsp-aux-test-{}-{}-{tag}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn target_parse_autodetect() {
        let dir = tempdir("parse");
        let path = synth_safetensors(&dir);
        let (t, prefix) = aux_target(&path, None).unwrap();
        assert_eq!(prefix, "model.embed_tokens");
        assert_eq!(t.row_count, 8);
        assert_eq!(t.weight_stride, 512);
        assert_eq!(t.scales_stride, 32);
        assert_eq!(t.biases_stride, 32);
        // смещения: data_base + 0 / + wdata / + sdata
        let hj_len = {
            let mut b = [0u8; 8];
            std::fs::File::open(&path).unwrap().read_exact(&mut b).unwrap();
            u64::from_le_bytes(b) as usize
        };
        assert_eq!(t.weight_offset, (8 + hj_len) as u64);
        assert_eq!(t.scales_offset, (8 + hj_len + 8 * 512) as u64);
        assert_eq!(t.biases_offset, (8 + hj_len + 8 * 512 + 8 * 32) as u64);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn prefix_reject_without_embed() {
        let dir = tempdir("reject");
        let path = dir.join("empty.safetensors");
        let hj = r#"{"other.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}"#;
        let mut file = Vec::new();
        file.extend_from_slice(&(hj.len() as u64).to_le_bytes());
        file.extend_from_slice(hj.as_bytes());
        file.extend_from_slice(&[0u8; 16]);
        std::fs::write(&path, &file).unwrap();
        assert!(aux_target(&path, None).is_err());
        assert!(aux_target(&path, Some("other")).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn dry_apply_revert_cycle() {
        let dir = tempdir("cycle");
        let path = synth_safetensors(&dir);
        let original = std::fs::read(&path).unwrap();
        let (t, _) = aux_target(&path, None).unwrap();
        let j = Journal::open(dir.join("journal.jsonl")).unwrap();
        let spec = crate::nudge::lfo_spec();
        let ops = vec![
            Op { row: 3, donor_row: Some(5), blend: 0.5, mode: Mode::Blend, values: None },
            Op { row: 6, donor_row: Some(1), blend: 0.02, mode: Mode::Repel, values: None },
        ];

        // dry-run: ни Applied, файл не меняется (Skipped unchanged допустим)
        let rep = apply::run_turn(&t, &j, &ops, "aux-t1", false, &spec).unwrap();
        assert_eq!(rep.outcomes.len(), 2);
        assert!(
            !rep.outcomes.iter().any(|o| matches!(o, apply::Outcome::Applied(_))),
            "dry-run не должен применять: {:?}",
            rep.outcomes
        );
        assert_eq!(std::fs::read(&path).unwrap(), original);

        // apply: строки меняются (или Skipped unchanged — допустимо по спеке,
        // но при blend 0.5/0.02 и различающихся строках row 3 обязан Applied)
        let rep = apply::run_turn(&t, &j, &ops, "aux-t2", true, &spec).unwrap();
        assert!(
            matches!(rep.outcomes[0], apply::Outcome::Applied(_)),
            "row 3 blend 0.5: {:?}",
            rep.outcomes[0]
        );
        assert_ne!(std::fs::read(&path).unwrap(), original);

        // revert по turn: файл байт-в-байт как оригинал
        let ids = apply::revert(&t, &j, Some("aux-t2")).unwrap();
        assert!(!ids.is_empty());
        assert_eq!(std::fs::read(&path).unwrap(), original);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn probe_synth_all_ok() {
        let dir = tempdir("probe");
        let path = synth_safetensors(&dir);
        let rep = probe(&path, None, 8).unwrap();
        assert_eq!(rep.row_count, 8);
        assert_eq!(rep.checked, 8);
        assert_eq!(rep.ok, 8, "skips: {:?}", rep.skips);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Реальные чекпоинты (read-only). Пропускаются, если файлов нет.
    #[test]
    fn probe_real_checkpoints() {
        let base = std::env::var("LFO_AUX_DIR").unwrap_or_else(|_| {
            format!("{}/ai-models/LFO-58B-MAD/AuxModel/AuxModel", std::env::var("HOME").unwrap())
        });
        for (m, expect_rows) in [
            ("Qwen3-Embedding-0.6B-4bit-DWQ", 151_669usize),
            ("Qwen3.5-0.8B-4bit", 248_320usize),
        ] {
            let path = std::path::Path::new(&base).join(m).join("model.safetensors");
            if !path.exists() {
                eprintln!("skip {m}: {} нет", path.display());
                continue;
            }
            let rep = probe(&path, None, 64).unwrap();
            assert_eq!(rep.row_count, expect_rows, "{m}: vocab");
            assert!(rep.ok > 0, "{m}: ни одна строка не прошла precheck");
            eprintln!(
                "{m}: prefix={} rows={} precheck {}/{} ok",
                rep.prefix, rep.row_count, rep.ok, rep.checked
            );
        }
    }
}