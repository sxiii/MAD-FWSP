//! FWSP nudge-математика поверх oQe affine-quant строк.
//!
//! Спецификация — `refs/littlefluffyowl-58B/ATOMICTUNING.md`:
//!   * строка: `weight` U32 (4-бит коды, low-nibble-first), `scales`/`biases`
//!     BF16, `group_size=64`, `value = scale * q + bias`;
//!   * `q' = clamp(round_even((value - bias) / scale), 0, 15)`;
//!   * `Run_Turn` (scope=weight): scales/biases СОХРАНЯЮТСЯ, переписываются
//!     только упакованные коды; строгий pre-check `Encode(Decode(W)) = W`;
//!   * `Run_Turn_Fit` (scope=weight+scales+biases): на каждую группу
//!     re-fit `bias=min`, `scale=(max-min)/15`; плоская группа → `scale=1,
//!     bias=min`; non-finite / scale→0 в BF16 → строка пропускается;
//!   * отрицательные scale легальны; `scale=0` в оригинале — reject.

use oqe_conv::{dequant_row, encode_row, roundtrip_exact, QuantMode, QuantSpec};

/// Стандартный спек LFO/PLE-строки: 4 бита, группа 64, affine.
pub fn lfo_spec() -> QuantSpec {
    QuantSpec {
        bits: 4,
        group_size: 64,
        mode: QuantMode::Affine,
    }
}

/// Почему строку нельзя нюхнуть (причина пропуска/reject).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Skip {
    /// scale=0 (или BF16-round-to-zero) —decode/encode делит на ноль.
    ZeroScale(usize),
    /// non-finite scale или bias в BF16.
    NonFinite(usize),
    /// Encode(Decode(W)) != W — исходная строка не самосогласована.
    RoundTrip,
    /// re-fit: группа с non-finite значениями.
    FitNonFinite,
}

/// Причина отказа re-fit для всей строки.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FitSkip {
    Group(Skip),
    /// После re-fit новая строка не round-trip-ится сама в себя.
    NewRoundTrip,
}

/// Blend в пространстве значений: `v' = (1-β)·target + β·donor`.
/// β зажимается в [0, 1]. При β=0 — точная копия target.
pub fn blend_values(target: &[f64], donor: &[f64], blend: f64) -> Vec<f64> {
    assert_eq!(target.len(), donor.len(), "blend: длина строк");
    let b = blend.clamp(0.0, 1.0);
    target
        .iter()
        .zip(donor)
        .map(|(&t, &d)| (1.0 - b) * t + b * d)
        .collect()
}

/// Repel в пространстве значений: `v' = target + β·(target − donor)`.
/// Отодвигает строку от донора; β зажимается в [0, 1].
pub fn repel_values(target: &[f64], donor: &[f64], blend: f64) -> Vec<f64> {
    assert_eq!(target.len(), donor.len(), "repel: длина строк");
    let b = blend.clamp(0.0, 1.0);
    target
        .iter()
        .zip(donor)
        .map(|(&t, &d)| t + b * (t - d))
        .collect()
}

/// Строгий pre-check строки перед nudge (контракт ATOMICTUNING.md):
/// finite scales/biases, scale≠0, `Encode(Decode(W)) = W`.
/// Ok(decoded) — годна; Err(Skip) — причина.
pub fn precheck(
    words: &[u32],
    scales: &[u16],
    biases: &[u16],
    spec: &QuantSpec,
) -> std::result::Result<Vec<f64>, Skip> {
    let vpw = spec.values_per_word();
    if words.len() * vpw % spec.group_size != 0 {
        return Err(Skip::RoundTrip);
    }
    let groups = words.len() * vpw / spec.group_size;
    if scales.len() != groups || biases.len() != groups {
        return Err(Skip::RoundTrip);
    }
    for g in 0..groups {
        let s = oqe_conv::bf16_to_f64(scales[g]);
        let b = oqe_conv::bf16_to_f64(biases[g]);
        if !s.is_finite() || !b.is_finite() {
            return Err(Skip::NonFinite(g));
        }
        if s == 0.0 {
            return Err(Skip::ZeroScale(g));
        }
    }
    if !roundtrip_exact(words, scales, biases, spec) {
        return Err(Skip::RoundTrip);
    }
    Ok(dequant_row(words, scales, biases, spec))
}

/// Результат `Run_Turn`-нюджа одной строки: новые коды, scales/biases
/// НЕ меняются (scope=weight).
#[derive(Debug)]
pub struct NudgeOut {
    pub words: Vec<u32>,
    pub changed: bool,
}

/// Nudge строки с сохранением scale/bias (основной путь FWSP).
///
/// `values` — целевые значения (уже blend/repel или absolute target).
/// Возвращает Err(Skip), если строка не проходит pre-check; если новые коды
/// совпали со стартыми — `changed=false` (skip unchanged).
pub fn nudge_row(
    words: &[u32],
    scales: &[u16],
    biases: &[u16],
    values: &[f64],
    spec: &QuantSpec,
) -> std::result::Result<NudgeOut, Skip> {
    let _ = precheck(words, scales, biases, spec)?;
    let new_words = encode_row(values, scales, biases, spec);
    let changed = new_words != words;
    Ok(NudgeOut {
        words: new_words,
        changed,
    })
}

/// Результат `Run_Turn_Fit` (явный opt-in, НЕ autopilot-путь).
#[derive(Debug)]
pub struct FitOut {
    pub words: Vec<u32>,
    pub scales: Vec<u16>,
    pub biases: Vec<u16>,
    pub changed: bool,
}

/// Re-fit одной строки: на каждую 64-группу `bias=min`,
/// `scale=(max-min)/15` (BF16). Плоская группа → scale=1, bias=min.
/// Любая non-finite-группа или провал round-trip новой строки → Err.
/// Revert восстанавливает все три секции (scope=weight+scales+biases).
pub fn run_turn_fit(
    words: &[u32],
    scales: &[u16],
    biases: &[u16],
    spec: &QuantSpec,
) -> std::result::Result<FitOut, FitSkip> {
    let decoded = precheck(words, scales, biases, spec).map_err(FitSkip::Group)?;
    let groups = decoded.len() / spec.group_size;
    let max_q = ((1u32 << spec.bits) - 1) as f64;

    let mut new_scales = Vec::with_capacity(groups);
    let mut new_biases = Vec::with_capacity(groups);
    for g in 0..groups {
        let grp = &decoded[g * spec.group_size..(g + 1) * spec.group_size];
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for &v in grp {
            if !v.is_finite() {
                return Err(FitSkip::Group(Skip::FitNonFinite));
            }
            min = min.min(v);
            max = max.max(v);
        }
        let (s, b) = if max == min {
            // плоская группа: scale=1 + min bias (коды=0, round-trip точен)
            (1.0, min)
        } else {
            ((max - min) / max_q, min)
        };
        let sb = oqe_conv::f32_to_bf16(s as f32);
        if sb == 0 || !sb.is_finite_bit() {
            // scale rounded-to-zero в BF16 — группу нельзя re-fit
            return Err(FitSkip::Group(Skip::ZeroScale(g)));
        }
        new_scales.push(sb);
        new_biases.push(oqe_conv::f32_to_bf16(b as f32));
    }

    let new_words = encode_row(&decoded, &new_scales, &new_biases, spec);
    if !roundtrip_exact(&new_words, &new_scales, &new_biases, spec) {
        return Err(FitSkip::NewRoundTrip);
    }
    let changed = new_words != words || new_scales != scales || new_biases != biases;
    Ok(FitOut {
        words: new_words,
        scales: new_scales,
        biases: new_biases,
        changed,
    })
}

trait FiniteBit {
    fn is_finite_bit(self) -> bool;
}
impl FiniteBit for u16 {
    fn is_finite_bit(self) -> bool {
        // BF16: exponent все единицы = NaN/Inf
        (self & 0x7F80) != 0x7F80
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(scales: &[f32], biases: &[f32], codes: &[u8]) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
        let sb: Vec<u16> = scales.iter().map(|&s| oqe_conv::f32_to_bf16(s)).collect();
        let bb: Vec<u16> = biases.iter().map(|&b| oqe_conv::f32_to_bf16(b)).collect();
        let mut words = vec![0u32; codes.len() / 8];
        for (i, &q) in codes.iter().enumerate() {
            words[i / 8] |= (q as u32) << ((i % 8) * 4);
        }
        (words, sb, bb)
    }

    #[test]
    fn round_even_ties() {
        // v-b = s*q с q ровно на середине → к чётному
        let spec = lfo_spec();
        let (words, scales, biases) = row(&[1.0], &[0.0], &[0; 64]);
        // target = 2.5 → round_even(2.5) = 2
        let values = vec![2.5; 64];
        let out = nudge_row(&words, &scales, &biases, &values, &spec).unwrap();
        assert_eq!(out.words[0] & 0xF, 2);
        // target = 3.5 → 4
        let values = vec![3.5; 64];
        let out = nudge_row(&words, &scales, &biases, &values, &spec).unwrap();
        assert_eq!(out.words[0] & 0xF, 4);
    }

    #[test]
    fn clamp_saturation() {
        let spec = lfo_spec();
        let (words, scales, biases) = row(&[1.0], &[0.0], &[0; 64]);
        let out = nudge_row(&words, &scales, &biases, &vec![-99.0; 64], &spec).unwrap();
        assert_eq!(out.words[0] & 0xF, 0);
        let out = nudge_row(&words, &scales, &biases, &vec![99.0; 64], &spec).unwrap();
        assert_eq!(out.words[0] & 0xF, 15);
    }

    #[test]
    fn negative_scale_legal() {
        let spec = lfo_spec();
        let (words, scales, biases) = row(&[-0.5], &[1.0], &[7; 64]);
        // decode: -0.5*7+1 = -2.5; target -3.0 → q = round(4)=4... (-3-1)/-0.5 = 8
        let out = nudge_row(&words, &scales, &biases, &vec![-3.0; 64], &spec).unwrap();
        assert_eq!(out.words[0] & 0xF, 8);
        assert!(out.changed);
    }

    #[test]
    fn zero_scale_rejected() {
        let spec = lfo_spec();
        let (words, scales, biases) = row(&[0.0], &[0.0], &[0; 64]);
        assert_eq!(
            nudge_row(&words, &scales, &biases, &vec![1.0; 64], &spec).err(),
            Some(Skip::ZeroScale(0))
        );
    }

    #[test]
    fn nonfinite_rejected() {
        let spec = lfo_spec();
        let s = oqe_conv::f32_to_bf16(f32::NAN);
        let (words, _scales, biases) = row(&[1.0], &[0.0], &[0; 64]);
        let scales = vec![s];
        assert_eq!(
            nudge_row(&words, &scales, &biases, &vec![1.0; 64], &spec).err(),
            Some(Skip::NonFinite(0))
        );
    }

    #[test]
    fn unchanged_detected() {
        let spec = lfo_spec();
        let codes = [3u8; 64];
        let (words, scales, biases) = row(&[0.25], &[0.1], &codes);
        let decoded = oqe_conv::dequant_row(&words, &scales, &biases, &spec);
        let out = nudge_row(&words, &scales, &biases, &decoded, &spec).unwrap();
        assert!(!out.changed);
    }

    #[test]
    fn fit_refits_groups() {
        let spec = lfo_spec();
        // группа с кодами 0..=15, scale 0.5, bias 2 → значения [2, 9.5]:
        // re-fit (bias=min=2, scale=(9.5-2)/15=0.5) — уже оптимум
        let codes: Vec<u8> = (0..16u8).cycle().take(64).collect();
        let (words, scales, biases) = row(&[0.5], &[2.0], &codes);
        let out = run_turn_fit(&words, &scales, &biases, &spec).unwrap();
        assert!(!out.changed);
        // коды 0..=7: значения [2, 5.5] — исходный scale 0.5 НЕ оптимален,
        // re-fit должен ужать scale до (5.5-2)/15 и пометить changed
        let codes: Vec<u8> = (0..8u8).cycle().take(64).collect();
        let (words, scales, biases) = row(&[0.5], &[2.0], &codes);
        let out = run_turn_fit(&words, &scales, &biases, &spec).unwrap();
        assert!(out.changed);
        let expect_scale = (5.5 - 2.0) / 15.0;
        assert!((oqe_conv::bf16_to_f64(out.scales[0]) - expect_scale).abs() < 1e-3);
        assert_eq!(oqe_conv::bf16_to_f64(out.biases[0]), 2.0);
        assert!(oqe_conv::roundtrip_exact(&out.words, &out.scales, &out.biases, &spec));
    }

    #[test]
    fn fit_flat_group_scale_one() {
        let spec = lfo_spec();
        // значения 0.5*5+3=5.5 константа → flat: scale=1, bias=min=5.5, коды=0
        let (words, scales, biases) = row(&[0.5], &[3.0], &[5; 64]);
        let out = run_turn_fit(&words, &scales, &biases, &spec).unwrap();
        assert_eq!(oqe_conv::bf16_to_f64(out.scales[0]), 1.0);
        assert_eq!(oqe_conv::bf16_to_f64(out.biases[0]), 5.5);
        assert_eq!(out.words.iter().filter(|&&w| w != 0).count(), 0);
    }

    #[test]
    fn blend_endpoints_and_monotone() {
        let t = [0.0, 10.0];
        let d = [10.0, 0.0];
        let b0 = blend_values(&t, &d, 0.0);
        assert_eq!(b0, t);
        let b1 = blend_values(&t, &d, 1.0);
        assert_eq!(b1, d);
        let bm = blend_values(&t, &d, 0.5);
        assert_eq!(bm, [5.0, 5.0]);
    }

    #[test]
    fn repel_moves_away() {
        let t = [0.0];
        let d = [10.0];
        let r = repel_values(&t, &d, 0.2);
        assert_eq!(r, [-2.0]);
    }
}