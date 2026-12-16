//! Parity с независимой реализацией спеки + golden-файлы (E3 acceptance).
//!
//! Оракул — наивная реализация прямо из текста ATOMICTUNING.md (отдельный
//! код, другой стиль округления), сравнение на рандомных строках.
//! Golden: закреплённые (вход, параметры) → ожидаемые байты; регрессия
//! при любом рефакторинге. Файл `tests/golden/blend002.hex` — регенерить
//! только осознанно: `FWSP_REGEN=1 cargo test`.

use fwsp_core::nudge::*;
use oqe_conv::{dequant_row, f32_to_bf16};
use std::path::Path;

// ---------- независимый оракул (из спеки, не из кода fwsp-core) ----------

/// roundTiesToEven для (v - bias) / scale по спеке:
/// q' = clamp(round_even((value - bias) / scale), 0, 15).
fn oracle_code(value: f64, scale: f64, bias: f64) -> u32 {
    let x = (value - bias) / scale;
    if !x.is_finite() {
        return if x.is_nan() { 8 } else if x > 0.0 {
            15
        } else {
            0
        };
    }
    let floor = x.floor();
    let frac = x - floor;
    let mut q = if frac > 0.5 {
        floor + 1.0
    } else if frac < 0.5 {
        floor
    } else {
        // tie: к чётному
        if floor as i64 % 2 == 0 {
            floor
        } else {
            floor + 1.0
        }
    };
    q = q.clamp(0.0, 15.0);
    // при отрицательных scale направление (v-b)/s уже учтено знаком
    q as u32
}

/// Оракульный encode строки: поgroupно, по-элементно, свой pack.
fn oracle_encode(values: &[f64], scales: &[f64], biases: &[f64]) -> Vec<u32> {
    let mut words = vec![0u32; values.len() / 8];
    for (i, &v) in values.iter().enumerate() {
        let g = i / 64;
        let q = oracle_code(v, scales[g], biases[g]);
        words[i / 8] |= q << ((i % 8) * 4);
    }
    words
}

fn gen_row(seed: u64, words: &mut [u32], scales: &mut [f64], biases: &mut [f64]) {
    // простой LCG — детерминированный, без зависимостей
    let mut s = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut next = || {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1442695040888963407);
        ((s >> 33) as f64) / 9_223_372_036_854_775_808.0 // [0,1)
    };
    for w in words.iter_mut() {
        *w = (next() * u32::MAX as f64) as u32;
    }
    for i in 0..16 {
        let mag = 0.05 + next() * 2.0;
        scales[i] = if next() < 0.3 { -mag } else { mag };
        biases[i] = (next() - 0.5) * 10.0;
    }
}

#[test]
fn parity_with_independent_reference_10k() {
    // 10k строк: random codes/scales/biases -> decode -> nudge на blend-цель
    // -> сверить коды с оракулом поэлементно.
    let spec = lfo_spec();
    let mut words = vec![0u32; 128];
    let mut scales = [0f64; 16];
    let mut biases = [0f64; 16];
    let mut checked = 0usize;
    for seed in 0..10_000u64 {
        gen_row(seed + 1, &mut words, &mut scales, &mut biases);
        let sb: Vec<u16> = scales.iter().map(|&s| f32_to_bf16(s as f32)).collect();
        let bb: Vec<u16> = biases.iter().map(|&b| f32_to_bf16(b as f32)).collect();
        let decoded = dequant_row(&words, &sb, &bb, &spec);
        // цель = slight blend самой себя сдвинутой на +0.1 — ловит границы
        let target: Vec<f64> = decoded.iter().map(|&v| v + 0.1).collect();
        let out = nudge_row(&words, &sb, &bb, &target, &spec).unwrap();
        // оракул по BF16-окруженным scale/bias (те же, что видит код)
        let oscales: Vec<f64> = sb.iter().map(|&s| oqe_conv::bf16_to_f64(s)).collect();
        let obiases: Vec<f64> = bb.iter().map(|&b| oqe_conv::bf16_to_f64(b)).collect();
        let oracle = oracle_encode(&target, &oscales, &obiases);
        assert_eq!(
            out.words, oracle,
            "seed {seed}: расхождение с независимым оракулом"
        );
        checked += 1;
    }
    assert_eq!(checked, 10_000);
}

#[test]
fn golden_blend_002() {
    // Детерминированный вход: 1024-значений строки (16 групп по 64):
    // группа g — коды (g..16+g) mod 16, scale/bias чередуются по группам.
    // Донор — те же коды в обратном порядке, свои scale/bias. blend 0.02.
    let spec = lfo_spec();
    let codes0: Vec<u8> = (0..1024).map(|i| ((i % 64) + (i / 64)) as u8 % 16).collect();
    let codes1: Vec<u8> = (0..1024).map(|i| (15 - ((i % 64) + (i / 64)) % 16) as u8).collect();
    let pack = |codes: &[u8]| -> Vec<u32> {
        let mut w = vec![0u32; codes.len() / 8];
        for (i, &q) in codes.iter().enumerate() {
            w[i / 8] |= (q as u32) << ((i % 8) * 4);
        }
        w
    };
    let words0 = pack(&codes0);
    let words1 = pack(&codes1);
    let s0: Vec<u16> = (0..16).map(|g| f32_to_bf16(if g % 2 == 0 { 0.5 } else { 1.25 })).collect();
    let b0: Vec<u16> = (0..16).map(|g| f32_to_bf16(2.0 + g as f32 * 0.1)).collect();
    let s1: Vec<u16> = (0..16).map(|g| f32_to_bf16(if g % 2 == 0 { -0.25 } else { -0.75 })).collect();
    let b1: Vec<u16> = (0..16).map(|g| f32_to_bf16(1.0 - g as f32 * 0.05)).collect();

    let t = dequant_row(&words0, &s0, &b0, &spec);
    let d = dequant_row(&words1, &s1, &b1, &spec);
    let values = blend_values(&t, &d, 0.02);
    let out = nudge_row(&words0, &s0, &b0, &values, &spec).unwrap();

    let bytes: Vec<u8> = out
        .words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();

    let golden_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/blend002.hex");
    if std::env::var("FWSP_REGEN").is_ok() || !golden_path.exists() {
        std::fs::create_dir_all(golden_path.parent().unwrap()).unwrap();
        std::fs::write(&golden_path, &hex).unwrap();
    }
    let expected = std::fs::read_to_string(&golden_path).unwrap();
    assert_eq!(hex, expected.trim(), "golden drift: blend 0.02 output");
}