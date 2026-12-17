//! aux_nudge_turn — Rust-порт построчного контракта Ada
//! `LittleFluffyOwl_Aux_Nudge` (ATOMICTUNING.md §aux_nudge_turn):
//!
//! закончившийся ход → сэмпл **≤ Max_Selected=16** позиций из последовательности
//! **≤ Max_Sequence=65536**(mapped aux token ids) → dedup (первое вхождение,
//! порядок сохраняется — донор = среднее ДРУГИХ строк, дубль считал бы себя
//! дважды) → decode латентных строк (1024 значения) → донор = среднее others →
//! `loop_detected` ? **Repel_Row** `(1+β)·v − β·d` : **Blend_Row**
//! `(1−β)·v + β·d` (blend=0.02 на автоматическом пути) → ops для
//! [`apply::run_turn`] (dry-run по умолчанию, journal-first, kill-switch).
//!
//! `Valid < 2` → ход без ops (донору нужны ДРУГИЕ строки).
//! Round-trip precheck и skipunchanged — забота [`apply::run_turn`].

use anyhow::{Context, Result};

use crate::{apply, nudge};

/// Хвост хода обрезается до этого числа id (Ada `Max_Sequence`).
pub const MAX_SEQUENCE: usize = 65_536;
/// Автоматический blend (ATOMICTUNING: blend=0.02).
pub const BLEND_AUTO: f64 = 0.02;
/// Строк на модель на ход (Ada `Max_Selected` = apply::MAX_SELECTED).
pub const MAX_SELECTED: usize = apply::MAX_SELECTED;

/// Равномерно разложенные min(count, MAX_SELECTED) позиций (0-based) по
/// 0..count. Первая всегда 0, последняя ≤ count−1, строго возрастающие
/// (при count ≥ n это гарантировано). Порт `Select_Positions`.
pub fn select_positions(count: usize) -> Vec<usize> {
    if count == 0 {
        return Vec::new();
    }
    let n = count.min(MAX_SELECTED);
    if n == 1 {
        return vec![0];
    }
    (0..n).map(|k| (k * (count - 1)) / (n - 1)).collect()
}

/// Дедуп с сохранением порядка (первое вхождение) — порт `Dedup`.
pub fn dedup(values: &[u32]) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::with_capacity(values.len());
    for &v in values {
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

/// Донор для строки `row`: среднее латент ДРУГИХ валидных строк
/// (`table.len() >= 2`). Порт `Donor_Target` (mean + convex hull).
pub fn donor_target(table: &[Vec<f64>], row: usize) -> Option<Vec<f64>> {
    if table.len() < 2 || row >= table.len() {
        return None;
    }
    let width = table[0].len();
    if width == 0 || !table.iter().all(|t| t.len() == width) {
        return None;
    }
    let k = (table.len() - 1) as f64;
    let mut mean = vec![0f64; width];
    for (i, t) in table.iter().enumerate() {
        if i == row {
            continue;
        }
        for (m, &x) in mean.iter_mut().zip(t.iter()) {
            *m += x;
        }
    }
    for m in mean.iter_mut() {
        *m /= k;
    }
    Some(mean)
}

/// Результат планирования хода.
#[derive(Debug, Default)]
pub struct AuxTurn {
    /// Готовые ops для apply::run_turn (Mode::Values — абсолютные цели).
    pub ops: Vec<apply::Op>,
    /// Пропущенные id (вне vocab) — первые 16 для отчёта.
    pub skipped: Vec<(u32, String)>,
    pub loop_detected: bool,
    pub blend: f64,
    pub selected: usize,
}

/// Ядро плана по id-последовательности. `decode(row) -> латент(1024)`.
/// Чистая функция — тестируется без файловой системы.
pub fn plan_from_ids(
    decode: &dyn Fn(u32) -> Result<Vec<f64>>,
    row_count: usize,
    token_ids: &[u32],
    loop_detected: bool,
    blend: f64,
) -> Result<AuxTurn> {
    let ids: Vec<u32> = token_ids.iter().copied().take(MAX_SEQUENCE).collect();
    let positions = select_positions(ids.len());
    // id → строки: фильтруем вне vocab, дедуп
    let mut rows: Vec<u32> = Vec::new();
    let mut skipped: Vec<(u32, String)> = Vec::new();
    for &p in &positions {
        let id = ids[p];
        if (id as usize) < row_count {
            if !rows.contains(&id) {
                rows.push(id);
            }
        } else if skipped.len() < 16 {
            skipped.push((id, format!("id >= row_count {row_count}")));
        }
    }
    let mut turn = plan_from_rows(decode, &rows, loop_detected, blend)?;
    turn.skipped = skipped;
    Ok(turn)
}

/// Ход из готового списка строк: donor = mean остальных валидных латентов,
/// values = repel (loop_detected) или blend. Ход без nudge, если строк < 2
/// (донору нужны ДРУГИЕ строки, Valid >= 2).
pub fn plan_from_rows(
    decode: &dyn Fn(u32) -> Result<Vec<f64>>,
    rows: &[u32],
    loop_detected: bool,
    blend: f64,
) -> Result<AuxTurn> {
    let mut turn = AuxTurn {
        ops: Vec::new(),
        skipped: Vec::new(),
        loop_detected,
        blend,
        selected: rows.len(),
    };
    if rows.len() < 2 {
        return Ok(turn);
    }
    let mut table: Vec<Vec<f64>> = Vec::with_capacity(rows.len());
    for &id in rows {
        let lat = decode(id).with_context(|| format!("decode строки {id}"))?;
        table.push(lat);
    }
    for (i, &id) in rows.iter().enumerate() {
        let donor = donor_target(&table, i)
            .context("donor_target: валидные latents")?;
        let values = if loop_detected {
            nudge::repel_values(&table[i], &donor, blend)
        } else {
            nudge::blend_values(&table[i], &donor, blend)
        };
        turn.ops.push(apply::Op {
            row: id as u64,
            donor_row: None,
            blend,
            mode: apply::Mode::Values,
            values: Some(values),
        });
    }
    Ok(turn)
}

/// Полный путь: чекпоинт AuxModel → shard → decode строк → план хода.
pub fn plan_aux_turn(
    path: &std::path::Path,
    prefix: Option<&str>,
    token_ids: &[u32],
    loop_detected: bool,
    blend: f64,
) -> Result<AuxTurn> {
    let (t, prefix) = crate::aux::aux_target(path, prefix)?;
    let shard = oqe_conv::Shard::open(path)?;
    let wk = format!("{prefix}.weight");
    let sk = format!("{prefix}.scales");
    let bk = format!("{prefix}.biases");
    let spec = nudge::lfo_spec();
    let row_count = t.row_count as usize;
    let decode = |row: u32| -> Result<Vec<f64>> {
        let words = oqe_conv::words_from_bytes(shard.tensor_row_bytes(&wk, row as usize)?);
        let scales = oqe_conv::u16s_from_bytes(shard.tensor_row_bytes(&sk, row as usize)?);
        let biases = oqe_conv::u16s_from_bytes(shard.tensor_row_bytes(&bk, row as usize)?);
        Ok(oqe_conv::dequant_row(&words, &scales, &biases, &spec))
    };
    plan_from_ids(&decode, row_count, token_ids, loop_detected, blend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_even_spread() {
        // n < 16: все позиции, ровно count
        let p = select_positions(5);
        assert_eq!(p, vec![0, 1, 2, 3, 4]);
        // n = 16: все
        assert_eq!(select_positions(16).len(), 16);
        // n > 16: cap 16, первая 0, последняя count-1, строго возрастают
        let p = select_positions(1000);
        assert_eq!(p.len(), 16);
        assert_eq!(p[0], 0);
        assert_eq!(p[15], 999);
        for w in p.windows(2) {
            assert!(w[0] < w[1], "{p:?}");
        }
        // краевые: 0 → пусто; 1 → [0]
        assert!(select_positions(0).is_empty());
        assert_eq!(select_positions(1), vec![0]);
        // 17 позиций → 16, последняя = 16
        let p = select_positions(17);
        assert_eq!(p.len(), 16);
        assert_eq!(p[15], 16);
    }

    #[test]
    fn dedup_first_wins_order() {
        assert_eq!(dedup(&[7, 3, 7, 5, 3, 9]), vec![7, 3, 5, 9]);
        assert!(dedup(&[]).is_empty());
    }

    #[test]
    fn donor_is_mean_of_others() {
        let table = vec![vec![1.0, 3.0], vec![3.0, 1.0], vec![5.0, 5.0]];
        let d = donor_target(&table, 0).unwrap();
        assert!((d[0] - 4.0).abs() < 1e-12); // (3+5)/2
        assert!((d[1] - 3.0).abs() < 1e-12); // (1+5)/2
        assert!(donor_target(&table, 5).is_none());
        assert!(donor_target(&[vec![1.0]], 0).is_none()); // Valid < 2
    }

    #[test]
    fn plan_synthetic_blend_and_repel() {
        // 3 строки, latents различимы; decode = id → [id as f64, 2*id as f64]
        let decode = |id: u32| Ok(vec![id as f64, 2.0 * id as f64]);
        let ids = [10u32, 20, 30, 20, 40, 99999]; // 40 дубль-фильтр, 99999 вне vocab
        let turn = plan_from_ids(&decode, 100, &ids, false, 0.02).unwrap();
        assert!(turn.skipped.iter().any(|(id, _)| *id == 99999));
        assert_eq!(turn.ops.len(), 4); // {10,20,30,40} — 20 после дедупа один раз
        // проверим формулу на строке 10: donor = mean([20,30,40]) latents
        let donor = vec![30.0, 60.0];
        let expect = nudge::blend_values(&[10.0, 20.0], &donor, 0.02);
        let op = turn.ops.iter().find(|o| o.row == 10).unwrap();
        assert!(matches!(op.mode, apply::Mode::Values));
        let got = op.values.as_ref().unwrap();
        for (g, e) in got.iter().zip(expect.iter()) {
            assert!((g - e).abs() < 1e-12, "{got:?} vs {expect:?}");
        }
        // repel-режим: другая формула
        let turn_r = plan_from_ids(&decode, 100, &ids, true, 0.02).unwrap();
        let op_r = turn_r.ops.iter().find(|o| o.row == 10).unwrap();
        let expect_r = nudge::repel_values(&[10.0, 20.0], &donor, 0.02);
        let got_r = op_r.values.as_ref().unwrap();
        for (g, e) in got_r.iter().zip(expect_r.iter()) {
            assert!((g - e).abs() < 1e-12);
        }
    }

    #[test]
    fn plan_truncates_to_max_sequence() {
        // 70000 id → обрезка до MAX_SEQUENCE, ops всё равно ≤16
        let decode = |id: u32| Ok(vec![id as f64, 1.0]);
        let ids: Vec<u32> = (0..70_000u32).map(|i| i % 50_000).collect();
        let turn = plan_from_ids(&decode, 60_000, &ids, false, 0.02).unwrap();
        assert_eq!(turn.ops.len(), 16);
        assert!(turn.ops.iter().all(|o| o.row < 60_000));
    }

    #[test]
    fn plan_fewer_than_two_rows_is_empty() {
        let decode = |id: u32| Ok(vec![id as f64]);
        // все id дублируются в одну строку + одна вне vocab → Valid=1
        let turn = plan_from_ids(&decode, 5, &[3, 3, 3, 9], false, 0.02).unwrap();
        assert!(turn.ops.is_empty());
        assert_eq!(turn.selected, 1);
    }
}