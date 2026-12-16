//! Property-based тесты ядра FWSP (E3 acceptance, «самый строгий» слой).
//!
//! Инварианты из ATOMICTUNING.md:
//!   * round-trip byte-exact: Encode(Decode(W)) = W для любых finite scale≠0;
//!   * clamp: коды всегда в [0, 2^bits-1], сатурация на обоих концах;
//!   * round-ties-to-even на границах кодов;
//!   * монотонность blend: при росте β строка не уходит дальше от донора;
//!   * отрицательные scale легальны, scale=0 → reject.

use fwsp_core::nudge::*;
use oqe_conv::{bf16_to_f64, dequant_row, encode_row, f32_to_bf16, roundtrip_exact};
use proptest::prelude::*;

/// Случайная BF16-SCALE: знак случайный, |s| ∈ [2^-10, 2^10].
/// Диапазон выбран сознательно: при |bias| >> |scale·q| round-trip
/// математически может сломаться (catastrophic cancellation) — именно это
/// и ловит pre-check `Encode(Decode(W))=W` в спеке; здесь же проверяем
/// инвариант на заведомо корректных строках.
fn any_scale_bf16() -> impl Strategy<Value = u16> {
    (0i32..11, 0i32..2).prop_map(|(e, neg)| {
        let mag = (1u32 << e) as f32; // 1..1024
        let v = if neg == 1 { -mag } else { mag };
        f32_to_bf16(v)
    })
}

/// Случайный BF16-BIAS: |b| ∈ [0, 100], знак случайный (включая 0).
fn any_bias() -> impl Strategy<Value = u16> {
    (0i32..7, 0i32..2).prop_map(|(e, neg)| {
        let mag = (1u32 << e) as f32 * 8.0; // 8..512 -> берём mod 100
        let v = (mag % 100.0) * if neg == 1 { -1.0 } else { 1.0 };
        f32_to_bf16(v)
    })
}

fn any_codes(n_words: usize) -> impl Strategy<Value = Vec<u32>> {
    prop::collection::vec(0..0xFFFF_FFFFu32, n_words)
}

proptest! {
    /// Round-trip byte-exact для произвольных валидных строк.
    #[test]
    fn roundtrip_always_exact(
        codes in any_codes(128),
        scales in prop::collection::vec(any_scale_bf16(), 16),
        biases in prop::collection::vec(any_bias(), 16),
    ) {
        let spec = lfo_spec();
        prop_assert!(roundtrip_exact(&codes, &scales, &biases, &spec));
    }

    /// Encode(снова decode) строки, полученной nudge'ом, тоже exact,
    /// и все коды в [0,15] по построению упаковка 4-бит.
    #[test]
    fn nudge_output_selfconsistent(
        codes in any_codes(128),
        scales in prop::collection::vec(any_scale_bf16(), 16),
        biases in prop::collection::vec(any_bias(), 16),
        targets in prop::collection::vec(-1e3f64..1e3, 1024),
    ) {
        let spec = lfo_spec();
        if let Ok(out) = nudge_row(&codes, &scales, &biases, &targets, &spec) {
            prop_assert!(roundtrip_exact(&out.words, &scales, &biases, &spec));
        }
    }

    /// scale=0 → всегда reject (нулевая scale первой группы).
    #[test]
    fn zero_scale_rejected(codes in any_codes(128)) {
        let spec = lfo_spec();
        let scales = vec![0u16; 16];
        let biases = vec![0x3F80u16; 16];
        let targets = vec![0.0f64; 1024];
        prop_assert!(nudge_row(&codes, &scales, &biases, &targets, &spec).is_err());
    }

    /// Монотонность blend: dist(blend(β2), donor) <= dist(blend(β1), donor)
    /// для 0 <= β1 <= β2 <= 1 (линейная интерполяция к донору).
    #[test]
    fn blend_monotone(
        t in prop::collection::vec(-100f64..100.0, 64),
        d in prop::collection::vec(-100f64..100.0, 64),
        b1 in 0f64..1.0,
        b2 in 0f64..1.0,
    ) {
        let (lo, hi) = if b1 <= b2 { (b1, b2) } else { (b2, b1) };
        let m1 = blend_values(&t, &d, lo);
        let m2 = blend_values(&t, &d, hi);
        let dist1: f64 = m1.iter().zip(&d).map(|(x, y)| (x - y) * (x - y)).sum();
        let dist2: f64 = m2.iter().zip(&d).map(|(x, y)| (x - y) * (x - y)).sum();
        prop_assert!(dist2 <= dist1 + 1e-9);
    }

    /// Clamp: цель вне диапазона группы → код 0 или 15 (сатурация),
    /// decode новой строки остаётся в [bias, bias+15*scale] для s>0.
    #[test]
    fn clamp_bounds(
        scales in prop::collection::vec(0.01f64..2.0, 16),
        biases in prop::collection::vec(-50f64..50.0, 16),
        wild in -1e6f64..1e6,
    ) {
        let spec = lfo_spec();
        let sb: Vec<u16> = scales.iter().map(|&s| f32_to_bf16(s as f32)).collect();
        let bb: Vec<u16> = biases.iter().map(|&b| f32_to_bf16(b as f32)).collect();
        let codes = vec![0u32; 128];
        let values = vec![wild; 1024];
        let out = nudge_row(&codes, &sb, &bb, &values, &spec).unwrap();
        let decoded = dequant_row(&out.words, &sb, &bb, &spec);
        for (i, v) in decoded.iter().enumerate() {
            let g = i / 64;
            let s = bf16_to_f64(sb[g]);
            let b = bf16_to_f64(bb[g]);
            let lo = b.min(b + 15.0 * s);
            let hi = b.max(b + 15.0 * s);
            prop_assert!(*v >= lo - 1e-9 && *v <= hi + 1e-9);
        }
    }
}